"use client";

/**
 * GPT-Realtime-2 test rig — isolated from the production voice pipeline.
 *
 * Flow:
 *   1. POST /api/realtime/token → ephemeral OpenAI client_secret
 *   2. getUserMedia (mic) + new RTCPeerConnection
 *   3. Add mic track + create data channel "oai-events"
 *   4. POST SDP offer to https://api.openai.com/v1/realtime?model=...
 *      with Authorization: Bearer <client_secret>
 *   5. Apply SDP answer
 *   6. On data channel events: handle function calls →
 *      POST /api/realtime/kb-search → send result back via data channel
 *   7. Remote audio track is auto-attached to <audio> element
 *
 * No production code is touched. Delete this folder + the realtime_test.py
 * router and everything reverts.
 */

import { useCallback, useEffect, useRef, useState } from "react";

const BACKEND_URL = "http://localhost:8000";
// GA SDP exchange endpoint. The legacy `/v1/realtime?model=...` path is the
// beta and only accepts older preview models.
const OPENAI_REALTIME_URL = "https://api.openai.com/v1/realtime/calls";

type Status =
  | "idle"
  | "connecting"
  | "connected"
  | "error";

interface LogEntry {
  ts: number;
  kind: "system" | "user" | "agent" | "tool" | "error";
  text: string;
}

export default function RealtimeTestPage() {
  const [status, setStatus] = useState<Status>("idle");
  const [errMsg, setErrMsg] = useState<string>("");
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [voice, setVoice] = useState<string>("alloy");
  // Mini is OpenAI's Indic-strong tier — good default for Aarav.
  const [model, setModel] = useState<string>("gpt-realtime-mini");

  const pcRef = useRef<RTCPeerConnection | null>(null);
  const dcRef = useRef<RTCDataChannel | null>(null);
  const micStreamRef = useRef<MediaStream | null>(null);
  const audioElRef = useRef<HTMLAudioElement | null>(null);

  const log = useCallback((kind: LogEntry["kind"], text: string) => {
    setLogs((prev) => [...prev.slice(-200), { ts: Date.now(), kind, text }]);
    // also mirror to browser console for dev
    // eslint-disable-next-line no-console
    console.log(`[${kind}]`, text);
  }, []);

  // ── Tool call handler ──────────────────────────────────────────────────────
  // The realtime model emits `response.function_call_arguments.done` when it
  // wants to call our `search_knowledge_base` tool. We POST to backend, then
  // send `conversation.item.create` (function_call_output) followed by
  // `response.create` to let the model continue speaking.
  const handleFunctionCall = useCallback(
    async (callId: string, name: string, argsJson: string) => {
      const dc = dcRef.current;
      if (!dc || dc.readyState !== "open") return;

      let parsed: { query?: string } = {};
      try {
        parsed = JSON.parse(argsJson);
      } catch {
        log("error", `Bad JSON in tool args: ${argsJson}`);
      }

      log("tool", `→ ${name}(query="${parsed.query ?? ""}")`);

      let context = "";
      try {
        const r = await fetch(`${BACKEND_URL}/api/realtime/kb-search`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query: parsed.query ?? "" }),
        });
        if (!r.ok) throw new Error(`kb-search HTTP ${r.status}`);
        const data = (await r.json()) as { context: string };
        context = data.context;
        log("tool", `← ${context.length} chars returned`);
      } catch (e) {
        context =
          "Knowledge base unavailable. Tell the user to contact support@treefe.com or call 98330 00753.";
        log("error", `kb-search failed: ${(e as Error).message}`);
      }

      // Hand result back to the model
      dc.send(
        JSON.stringify({
          type: "conversation.item.create",
          item: {
            type: "function_call_output",
            call_id: callId,
            output: context,
          },
        }),
      );
      // Tell the model to continue the response now that it has the data
      dc.send(JSON.stringify({ type: "response.create" }));
    },
    [log],
  );

  // ── Connect ────────────────────────────────────────────────────────────────
  const connect = useCallback(async () => {
    if (status === "connecting" || status === "connected") return;
    setStatus("connecting");
    setErrMsg("");
    setLogs([]);
    log("system", "Requesting ephemeral token from backend...");

    let clientSecret: string;
    try {
      const tokenResp = await fetch(`${BACKEND_URL}/api/realtime/token`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ voice, model }),
      });
      if (!tokenResp.ok) {
        const txt = await tokenResp.text();
        throw new Error(`token HTTP ${tokenResp.status} — ${txt}`);
      }
      const data = await tokenResp.json();
      clientSecret = data.client_secret;
      log("system", `Token minted (model=${data.model}, voice=${data.voice})`);
    } catch (e) {
      const msg = (e as Error).message;
      setErrMsg(msg);
      setStatus("error");
      log("error", msg);
      return;
    }

    let mic: MediaStream;
    try {
      mic = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      micStreamRef.current = mic;
      log("system", "Mic access granted");
    } catch (e) {
      const msg = `Mic denied: ${(e as Error).message}`;
      setErrMsg(msg);
      setStatus("error");
      log("error", msg);
      return;
    }

    const pc = new RTCPeerConnection();
    pcRef.current = pc;

    // Remote audio (model speech) → <audio> element
    pc.ontrack = (event) => {
      if (audioElRef.current) {
        audioElRef.current.srcObject = event.streams[0];
      }
    };

    // Outbound mic
    mic.getAudioTracks().forEach((track) => pc.addTrack(track, mic));

    // Data channel for events (tool calls, transcripts, etc.)
    const dc = pc.createDataChannel("oai-events");
    dcRef.current = dc;

    dc.addEventListener("open", () => {
      log("system", "Data channel open");
    });

    dc.addEventListener("message", (e) => {
      try {
        const evt = JSON.parse(e.data);
        const t: string = evt.type ?? "unknown";

        if (t === "response.function_call_arguments.done") {
          // Tool call complete — execute it
          handleFunctionCall(evt.call_id, evt.name, evt.arguments);
        } else if (t === "conversation.item.input_audio_transcription.completed") {
          log("user", evt.transcript ?? "");
        } else if (t === "response.audio_transcript.done") {
          log("agent", evt.transcript ?? "");
        } else if (t === "error") {
          log("error", JSON.stringify(evt.error ?? evt));
        }
        // Other events (audio deltas, response.created, etc.) we ignore for the
        // test rig — WebRTC handles audio directly.
      } catch {
        // Non-JSON message — ignore
      }
    });

    // Create SDP offer, exchange with OpenAI
    try {
      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);

      // In the GA API, the model is bound to the ephemeral token, so no
      // `?model=` query param is needed on /v1/realtime/calls.
      const sdpResp = await fetch(OPENAI_REALTIME_URL, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${clientSecret}`,
          "Content-Type": "application/sdp",
        },
        body: offer.sdp,
      });
      if (!sdpResp.ok) {
        const txt = await sdpResp.text();
        throw new Error(`SDP exchange HTTP ${sdpResp.status} — ${txt.slice(0, 300)}`);
      }
      const answerSdp = await sdpResp.text();
      await pc.setRemoteDescription({ type: "answer", sdp: answerSdp });
      log("system", "WebRTC connected — start speaking");
      setStatus("connected");
    } catch (e) {
      const msg = (e as Error).message;
      setErrMsg(msg);
      setStatus("error");
      log("error", msg);
      cleanup();
    }
  }, [voice, model, status, log, handleFunctionCall]);

  // ── Disconnect / cleanup ───────────────────────────────────────────────────
  const cleanup = useCallback(() => {
    if (dcRef.current) {
      try {
        dcRef.current.close();
      } catch {}
      dcRef.current = null;
    }
    if (pcRef.current) {
      try {
        pcRef.current.close();
      } catch {}
      pcRef.current = null;
    }
    if (micStreamRef.current) {
      micStreamRef.current.getTracks().forEach((t) => t.stop());
      micStreamRef.current = null;
    }
    if (audioElRef.current) {
      audioElRef.current.srcObject = null;
    }
  }, []);

  const disconnect = useCallback(() => {
    cleanup();
    setStatus("idle");
    log("system", "Disconnected");
  }, [cleanup, log]);

  useEffect(() => {
    // Tear down on unmount
    return () => cleanup();
  }, [cleanup]);

  // ── UI ─────────────────────────────────────────────────────────────────────
  return (
    <main className="mx-auto max-w-3xl p-6 font-mono text-sm">
      <header className="mb-6">
        <h1 className="text-2xl font-bold mb-1">gpt-realtime-2 test rig</h1>
        <p className="text-gray-500">
          Aarav persona + KB tool-calling against OpenAI Realtime API. Production
          pipeline untouched.
        </p>
      </header>

      <section className="mb-4 flex items-center gap-3 flex-wrap">
        <label className="flex items-center gap-2">
          <span>Model:</span>
          <select
            value={model}
            onChange={(e) => setModel(e.target.value)}
            disabled={status === "connecting" || status === "connected"}
            className="border px-2 py-1 rounded"
          >
            {/* mini = Indic-strong, cheaper. 2 = flagship reasoning. */}
            {["gpt-realtime-mini", "gpt-realtime-2", "gpt-realtime"].map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>
        </label>

        <label className="flex items-center gap-2">
          <span>Voice:</span>
          <select
            value={voice}
            onChange={(e) => setVoice(e.target.value)}
            disabled={status === "connecting" || status === "connected"}
            className="border px-2 py-1 rounded"
          >
            {[
              "alloy",
              "echo",
              "shimmer",
              "coral",
              "verse",
              "ballad",
              "ash",
              "sage",
              "marin",
              "cedar",
            ].map((v) => (
              <option key={v} value={v}>
                {v}
              </option>
            ))}
          </select>
        </label>

        {status !== "connected" ? (
          <button
            onClick={connect}
            disabled={status === "connecting"}
            className="bg-black text-white px-4 py-2 rounded disabled:opacity-50"
          >
            {status === "connecting" ? "Connecting..." : "Start"}
          </button>
        ) : (
          <button
            onClick={disconnect}
            className="bg-red-600 text-white px-4 py-2 rounded"
          >
            Stop
          </button>
        )}

        <span
          className={`px-2 py-1 rounded text-xs ${
            status === "connected"
              ? "bg-green-100 text-green-800"
              : status === "error"
                ? "bg-red-100 text-red-800"
                : "bg-gray-100 text-gray-700"
          }`}
        >
          {status}
        </span>
      </section>

      {errMsg && (
        <div className="mb-4 p-3 bg-red-50 border border-red-200 rounded text-red-800 whitespace-pre-wrap">
          {errMsg}
        </div>
      )}

      <audio ref={audioElRef} autoPlay />

      <section className="border rounded h-96 overflow-y-auto p-3 bg-gray-50">
        {logs.length === 0 ? (
          <div className="text-gray-400">
            Logs will appear here. Click Start, then speak. Try: &quot;Tum kaun
            ho?&quot;, &quot;What is Identityy?&quot;, &quot;Family Tree kaise
            use karein?&quot;
          </div>
        ) : (
          logs.map((l, i) => (
            <div key={i} className={kindClass(l.kind)}>
              <span className="text-gray-400 mr-2">
                {new Date(l.ts).toLocaleTimeString()}
              </span>
              <span className="font-bold mr-2">[{l.kind}]</span>
              <span className="whitespace-pre-wrap">{l.text}</span>
            </div>
          ))
        )}
      </section>
    </main>
  );
}

function kindClass(kind: LogEntry["kind"]): string {
  switch (kind) {
    case "user":
      return "text-blue-700";
    case "agent":
      return "text-green-700";
    case "tool":
      return "text-purple-700";
    case "error":
      return "text-red-700";
    default:
      return "text-gray-600";
  }
}
