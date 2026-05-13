"use client";

/**
 * Aarav voice agent — OpenAI Realtime production UI.
 *
 * Flow:
 *   1. Auto-register a guest user → JWT
 *   2. POST /api/realtime/token  → ephemeral OpenAI client_secret + session_id
 *   3. getUserMedia (mic) + RTCPeerConnection + data channel
 *   4. POST SDP offer to OpenAI Realtime → apply answer
 *   5. Remote audio auto-attaches to a hidden <audio> element
 *   6. Data channel events drive orb state + transcripts
 *   7. Tool calls → POST /api/realtime/kb-search → feed result back
 *   8. On disconnect, POST /api/realtime/session-end with duration_ms
 *
 * Audio never touches our backend. We only handle auth, token mint,
 * KB tool bridge, and usage accounting.
 */

import { useCallback, useEffect, useRef, useState } from "react";
import { Mic, X, Settings as SettingsIcon } from "lucide-react";

import { ParticleOrb } from "@/components/ParticleOrb";
import { playWop, playClose } from "@/lib/sounds";
import type { OrbState } from "@/lib/types";

const BACKEND_URL =
  process.env.NEXT_PUBLIC_BACKEND_URL ?? "http://localhost:8000";
const OPENAI_REALTIME_SDP_URL = "https://api.openai.com/v1/realtime/calls";

const SUPPORTED_VOICES = [
  "alloy", "echo", "shimmer", "coral", "verse",
  "ballad", "ash", "sage", "marin", "cedar",
] as const;

type Voice = (typeof SUPPORTED_VOICES)[number];

const STATUS_TEXT: Record<OrbState, string> = {
  idle: "Tap the orb to talk",
  connecting: "Connecting...",
  listening: "Listening...",
  thinking: "Thinking...",
  speaking: "Speaking...",
};

export default function Home() {
  const [token, setToken] = useState<string | null>(null);
  const [isInitializing, setIsInitializing] = useState(true);
  const [orbState, setOrbState] = useState<OrbState>("idle");
  const [voice, setVoice] = useState<Voice>("alloy");
  const [userText, setUserText] = useState<string>("");
  const [agentText, setAgentText] = useState<string>("");
  const [error, setError] = useState<string | null>(null);
  const [minutesRemaining, setMinutesRemaining] = useState<number | null>(null);
  const [amplitude, setAmplitude] = useState<number>(0);

  const pcRef = useRef<RTCPeerConnection | null>(null);
  const dcRef = useRef<RTCDataChannel | null>(null);
  const micStreamRef = useRef<MediaStream | null>(null);
  const audioElRef = useRef<HTMLAudioElement | null>(null);
  const sessionIdRef = useRef<string | null>(null);
  const sessionStartedAtRef = useRef<number>(0);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const rafRef = useRef<number>(0);
  const orbStateRef = useRef<OrbState>(orbState);

  useEffect(() => {
    orbStateRef.current = orbState;
  }, [orbState]);

  // ── Auth: auto-create guest user ────────────────────────────────────────
  useEffect(() => {
    let cancelled = false;
    async function bootstrap() {
      try {
        const email = `guest_${Math.random().toString(36).substring(2, 10)}@example.com`;
        const password = "Guest123!";
        let resp = await fetch(`${BACKEND_URL}/auth/register`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ email, password }),
        });
        if (!resp.ok && resp.status === 401) {
          resp = await fetch(`${BACKEND_URL}/auth/login`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ email, password }),
          });
        }
        if (!resp.ok) throw new Error(`auth ${resp.status}`);
        const data = await resp.json();
        if (!cancelled) setToken(data.access_token);
      } catch (err) {
        if (!cancelled) setError("Could not authenticate. Refresh to retry.");
        // eslint-disable-next-line no-console
        console.error("auth bootstrap failed", err);
      } finally {
        if (!cancelled) setIsInitializing(false);
      }
    }
    bootstrap();
    return () => {
      cancelled = true;
    };
  }, []);

  // ── Tool bridge: KB search ──────────────────────────────────────────────
  const handleFunctionCall = useCallback(
    async (callId: string, name: string, argsJson: string) => {
      const dc = dcRef.current;
      if (!dc || dc.readyState !== "open") return;

      let parsed: { query?: string } = {};
      try {
        parsed = JSON.parse(argsJson);
      } catch {
        // ignore — we'll send a fallback context
      }

      let context = "";
      try {
        const r = await fetch(`${BACKEND_URL}/api/realtime/kb-search`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: `Bearer ${token ?? ""}`,
          },
          body: JSON.stringify({
            query: parsed.query ?? "",
            session_id: sessionIdRef.current ?? "",
          }),
        });
        if (!r.ok) throw new Error(`kb-search ${r.status}`);
        const data = (await r.json()) as { context: string };
        context = data.context;
      } catch {
        context =
          "Knowledge base unavailable. Tell the user to contact support@treefe.com or call 98330 00753.";
      }

      try {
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
        dc.send(JSON.stringify({ type: "response.create" }));
      } catch (err) {
        // eslint-disable-next-line no-console
        console.error("data channel send failed", err);
      }
    },
    [token],
  );

  // ── Data channel event router ───────────────────────────────────────────
  const handleDataChannelMessage = useCallback(
    (raw: string) => {
      let evt: { type?: string; [key: string]: unknown };
      try {
        evt = JSON.parse(raw);
      } catch {
        return;
      }
      const t = evt.type ?? "";

      if (t === "input_audio_buffer.speech_started") {
        setOrbState("listening");
      } else if (t === "input_audio_buffer.speech_stopped") {
        setOrbState("thinking");
      } else if (t === "response.created") {
        setOrbState("thinking");
        setAgentText("");
      } else if (
        t === "response.audio.delta" ||
        t === "response.output_audio.delta"
      ) {
        if (orbStateRef.current !== "speaking") setOrbState("speaking");
      } else if (
        t === "response.audio_transcript.delta" ||
        t === "response.output_audio_transcript.delta"
      ) {
        const delta = (evt as { delta?: string }).delta;
        if (delta) setAgentText((prev) => prev + delta);
      } else if (
        t === "response.audio_transcript.done" ||
        t === "response.output_audio_transcript.done"
      ) {
        const transcript = (evt as { transcript?: string }).transcript;
        if (transcript) setAgentText(transcript);
      } else if (
        t === "conversation.item.input_audio_transcription.completed"
      ) {
        const transcript = (evt as { transcript?: string }).transcript;
        if (transcript) setUserText(transcript);
      } else if (t === "response.done") {
        // Back to passive listening; OpenAI's server VAD keeps the channel open
        setOrbState("listening");
      } else if (t === "response.function_call_arguments.done") {
        const callId = (evt as { call_id?: string }).call_id ?? "";
        const name = (evt as { name?: string }).name ?? "";
        const args = (evt as { arguments?: string }).arguments ?? "{}";
        handleFunctionCall(callId, name, args);
      } else if (t === "error") {
        const msg =
          (evt as { error?: { message?: string } }).error?.message ??
          "Unknown error from OpenAI Realtime.";
        setError(msg);
      }
    },
    [handleFunctionCall],
  );

  // ── Cleanup helpers ─────────────────────────────────────────────────────
  const teardownAudioMeter = useCallback(() => {
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = 0;
    }
    analyserRef.current = null;
    if (audioCtxRef.current && audioCtxRef.current.state !== "closed") {
      void audioCtxRef.current.close().catch(() => {});
    }
    audioCtxRef.current = null;
    setAmplitude(0);
  }, []);

  const teardownConnection = useCallback(() => {
    teardownAudioMeter();
    try {
      dcRef.current?.close();
    } catch {}
    dcRef.current = null;
    try {
      pcRef.current?.close();
    } catch {}
    pcRef.current = null;
    micStreamRef.current?.getTracks().forEach((t) => t.stop());
    micStreamRef.current = null;
    if (audioElRef.current) audioElRef.current.srcObject = null;
  }, [teardownAudioMeter]);

  const reportSessionEnd = useCallback(async () => {
    const sid = sessionIdRef.current;
    const startedAt = sessionStartedAtRef.current;
    sessionIdRef.current = null;
    sessionStartedAtRef.current = 0;
    if (!sid || !token || !startedAt) return;
    const duration_ms = Math.max(0, Math.round(performance.now() - startedAt));
    try {
      await fetch(`${BACKEND_URL}/api/realtime/session-end`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({ session_id: sid, duration_ms }),
        keepalive: true,
      });
    } catch {
      // best-effort — server-side TTL will still clean up eventually
    }
  }, [token]);

  // ── Connect: mint token, setup WebRTC, exchange SDP ─────────────────────
  const connect = useCallback(async () => {
    if (!token || orbState !== "idle") return;
    setError(null);
    setUserText("");
    setAgentText("");
    setOrbState("connecting");
    playWop();

    // 1. Mint ephemeral OpenAI token via our backend
    let mint: {
      client_secret: string;
      session_id: string;
      daily_minutes_remaining: number;
    };
    try {
      const resp = await fetch(`${BACKEND_URL}/api/realtime/token`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({ voice }),
      });
      if (!resp.ok) {
        const body = await resp.text();
        throw new Error(body || `token ${resp.status}`);
      }
      mint = await resp.json();
      sessionIdRef.current = mint.session_id;
      setMinutesRemaining(mint.daily_minutes_remaining);
    } catch (err) {
      setError((err as Error).message);
      setOrbState("idle");
      return;
    }

    // 2. Mic
    let mic: MediaStream;
    try {
      mic = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      micStreamRef.current = mic;
    } catch (err) {
      setError(`Microphone access denied: ${(err as Error).message}`);
      setOrbState("idle");
      return;
    }

    // 3. WebRTC peer connection
    const pc = new RTCPeerConnection();
    pcRef.current = pc;

    pc.ontrack = (ev) => {
      if (audioElRef.current) {
        audioElRef.current.srcObject = ev.streams[0];
        attachAmplitudeMeter(ev.streams[0]);
      }
    };
    pc.oniceconnectionstatechange = () => {
      const s = pc.iceConnectionState;
      if (s === "failed" || s === "disconnected" || s === "closed") {
        // Best-effort recovery: tear down and return to idle. User can retry.
        if (orbStateRef.current !== "idle") {
          setError("Voice connection dropped. Tap to reconnect.");
          void disconnect();
        }
      }
    };

    mic.getAudioTracks().forEach((track) => pc.addTrack(track, mic));

    const dc = pc.createDataChannel("oai-events");
    dcRef.current = dc;
    dc.addEventListener("message", (e) => handleDataChannelMessage(e.data));

    // 4. SDP exchange with OpenAI Realtime
    try {
      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);
      const sdpResp = await fetch(OPENAI_REALTIME_SDP_URL, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${mint.client_secret}`,
          "Content-Type": "application/sdp",
        },
        body: offer.sdp,
      });
      if (!sdpResp.ok) {
        const body = await sdpResp.text();
        throw new Error(`OpenAI SDP ${sdpResp.status}: ${body.slice(0, 200)}`);
      }
      const answerSdp = await sdpResp.text();
      await pc.setRemoteDescription({ type: "answer", sdp: answerSdp });
      sessionStartedAtRef.current = performance.now();
      setOrbState("listening");
    } catch (err) {
      setError(`Failed to connect: ${(err as Error).message}`);
      teardownConnection();
      await reportSessionEnd();
      setOrbState("idle");
    }
    // attachAmplitudeMeter is hoisted (function declaration) — defined below
  }, [
    token,
    voice,
    orbState,
    handleDataChannelMessage,
    teardownConnection,
    reportSessionEnd,
  ]);

  const disconnect = useCallback(async () => {
    if (orbState === "idle") return;
    playClose();
    teardownConnection();
    await reportSessionEnd();
    setOrbState("idle");
  }, [orbState, teardownConnection, reportSessionEnd]);

  // ── Amplitude meter for the orb (samples whichever stream is active) ────
  // Defined as a function declaration so it's hoisted and usable inside connect()
  // without a circular useCallback dependency.
  function attachAmplitudeMeter(stream: MediaStream) {
    teardownAudioMeter();
    try {
      const ctx = new (window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext })
          .webkitAudioContext)();
      audioCtxRef.current = ctx;
      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      source.connect(analyser);
      analyserRef.current = analyser;

      const data = new Uint8Array(analyser.frequencyBinCount);
      const tick = () => {
        if (!analyserRef.current) return;
        analyserRef.current.getByteTimeDomainData(data);
        let sum = 0;
        for (let i = 0; i < data.length; i++) {
          const v = (data[i] - 128) / 128;
          sum += v * v;
        }
        setAmplitude(Math.min(1, Math.sqrt(sum / data.length) * 5));
        rafRef.current = requestAnimationFrame(tick);
      };
      tick();
    } catch (err) {
      // eslint-disable-next-line no-console
      console.error("amplitude meter failed", err);
    }
  }

  // ── beforeunload: best-effort session end ──────────────────────────────
  useEffect(() => {
    const onUnload = () => {
      // Synchronous best effort — keepalive flag lets the request survive
      // the navigation. We can't await here.
      void reportSessionEnd();
    };
    window.addEventListener("beforeunload", onUnload);
    return () => window.removeEventListener("beforeunload", onUnload);
  }, [reportSessionEnd]);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      teardownConnection();
      void reportSessionEnd();
    };
  }, [teardownConnection, reportSessionEnd]);

  // Spacebar / Esc shortcuts (matches the prior UX)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tgt = (e.target as HTMLElement | null)?.tagName;
      if (tgt === "INPUT" || tgt === "SELECT" || tgt === "TEXTAREA") return;
      if (e.code === "Space") {
        e.preventDefault();
        if (orbState === "idle") void connect();
      } else if (e.key === "Escape") {
        if (orbState !== "idle") void disconnect();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [orbState, connect, disconnect]);

  const handleOrbClick = () => {
    if (orbState === "idle") void connect();
    else void disconnect();
  };

  // ── Render ──────────────────────────────────────────────────────────────
  return (
    <main
      className="relative h-screen w-screen overflow-hidden text-white"
      style={{
        background:
          "radial-gradient(ellipse at center, #1a0e05 0%, #050505 65%, #000 100%)",
      }}
    >
      {/* Top-right settings (placeholder — kept for visual continuity) */}
      <div className="absolute top-4 right-4 z-20">
        <button
          aria-label="Settings"
          className="p-2 rounded-full text-neutral-400 hover:text-white hover:bg-white/5 transition"
        >
          <SettingsIcon size={20} />
        </button>
      </div>

      {/* Daily minutes remaining (top-left, only when known) */}
      {minutesRemaining !== null && (
        <div className="absolute top-4 left-4 z-20 text-xs text-neutral-500">
          {minutesRemaining.toFixed(1)} min remaining today
        </div>
      )}

      {/* Center column: orb + transcript + voice picker */}
      <div className="absolute inset-0 flex flex-col items-center justify-center pb-40">
        {isInitializing ? (
          <div className="text-neutral-500 animate-pulse">Initializing...</div>
        ) : (
          <>
            <ParticleOrb
              state={orbState}
              audioAmplitude={amplitude}
              size={420}
              onClick={handleOrbClick}
            />

            {/* Status / dynamic transcripts under the orb */}
            <div className="mt-10 text-center max-w-md mx-auto px-4">
              <div className="text-sm tracking-wide text-neutral-400">
                {error ? (
                  <span className="text-red-400">{error}</span>
                ) : (
                  STATUS_TEXT[orbState] ?? "Ready"
                )}
              </div>
              {userText && (
                <div className="mt-3 text-base text-neutral-200 line-clamp-2">
                  {userText}
                </div>
              )}
              {agentText && orbState !== "listening" && (
                <div className="mt-2 text-sm text-neutral-500 line-clamp-3 italic">
                  {agentText}
                </div>
              )}
            </div>

            {/* Voice selector — only visible when idle, so we don't flip
                voices mid-session (would require a fresh token mint) */}
            <div className="mt-8 flex items-center gap-3">
              <span className="text-xs uppercase tracking-widest text-neutral-500">
                Voice
              </span>
              <select
                value={voice}
                onChange={(e) => setVoice(e.target.value as Voice)}
                disabled={orbState !== "idle"}
                aria-label="Voice selection"
                className="bg-white/5 border border-white/10 rounded-full px-4 py-1.5 text-sm
                  text-neutral-200 hover:bg-white/10 transition
                  disabled:opacity-40 disabled:cursor-not-allowed
                  focus:outline-none focus:ring-2 focus:ring-amber-500/40"
              >
                {SUPPORTED_VOICES.map((v) => (
                  <option key={v} value={v} className="bg-neutral-900 text-white">
                    {v}
                  </option>
                ))}
              </select>
            </div>
          </>
        )}
      </div>

      {/* Hidden audio element — remote stream attaches here */}
      <audio ref={audioElRef} autoPlay playsInline />

      {/* Bottom action bar: end · mic */}
      <div className="absolute bottom-10 left-0 right-0 flex items-center justify-center gap-12 z-10">
        <button
          onClick={() => void disconnect()}
          disabled={orbState === "idle"}
          aria-label="End session"
          className="
            w-14 h-14 rounded-full flex items-center justify-center
            bg-white/5 hover:bg-white/10 border border-white/10 backdrop-blur transition
            disabled:opacity-30 disabled:cursor-not-allowed
          "
        >
          <X size={22} className="text-neutral-300" />
        </button>

        <button
          onClick={() => void connect()}
          disabled={!token || orbState !== "idle"}
          aria-label="Start"
          className="
            w-16 h-16 rounded-full flex items-center justify-center
            bg-white/5 hover:bg-white/10 border border-white/10 backdrop-blur transition
            disabled:opacity-50
          "
        >
          <Mic
            size={26}
            className={
              orbState === "listening"
                ? "text-amber-300"
                : "text-neutral-200"
            }
          />
        </button>
      </div>

      {/* Bottom hint */}
      {orbState === "idle" && !isInitializing && !error && (
        <div className="absolute bottom-2 left-0 right-0 text-center text-xs text-neutral-700">
          Press <span className="text-neutral-500">Space</span> to talk ·{" "}
          <span className="text-neutral-500">Esc</span> to end
        </div>
      )}
    </main>
  );
}
