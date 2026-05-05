"use client";

import { useEffect, useState, useCallback, useRef } from "react";
import { Mic, X, Settings } from "lucide-react";

import { ParticleOrb } from "@/components/ParticleOrb";
import { useVoiceWebSocket } from "@/hooks/useVoiceWebSocket";
import { useAudioCapture } from "@/hooks/useAudioCapture";
import { useAudioPlayer } from "@/hooks/useAudioPlayer";
import { playWop, playClose } from "@/lib/sounds";

const STATUS_TEXT: Record<string, string> = {
  idle: "Tap the orb to talk",
  listening: "Listening...",
  thinking: "Thinking...",
  speaking: "Speaking...",
};

export default function Home() {
  const [token, setToken] = useState<string | null>(null);
  const [isInitializing, setIsInitializing] = useState(true);

  const {
    connect, disconnect, sendAudio, sendInterrupt, setCallbacks,
    orbState, turns, error,
    setOrbState, setTurns,
  } = useVoiceWebSocket(token);

  const {
    queueAudioChunk, stop: stopPlayer, amplitude: speakerAmplitude,
  } = useAudioPlayer();

  // ── Client-side barge-in (with echo-feedback guards) ────────────────────
  // PROBLEM: when the agent's voice plays through speakers, the mic picks it
  // up. Without protection, our local VAD interprets that as the USER talking
  // and triggers self-interrupt — agent talks itself into silence.
  //
  // THREE-LAYER GUARD (matches Vapi / Pipecat / Cartesia patterns):
  //   1. Cooldown: ignore barge-in for SPEAKING_COOLDOWN_MS after agent starts
  //      speaking — gives browser echo cancellation time to lock onto the
  //      output signal.
  //   2. Adaptive threshold: only barge in if mic amplitude is significantly
  //      LOUDER than current speaker amplitude (speaker output bleeding into
  //      mic ≈ speaker amplitude, after partial echo cancellation).
  //   3. Throttle: 800ms cooldown between consecutive barge-ins.
  const SPEAKING_COOLDOWN_MS = 600;
  const BARGE_AMP_MARGIN = 0.18;     // mic must exceed speaker by this much

  const lastBargeRef = useRef<number>(0);
  const speakingStartedAtRef = useRef<number>(0);
  const orbStateRef = useRef(orbState);
  const speakerAmpRef = useRef(0);
  const micAmpRef = useRef(0);
  useEffect(() => { orbStateRef.current = orbState; }, [orbState]);
  // When transitioning into 'speaking', mark the start time for cooldown.
  useEffect(() => {
    if (orbState === 'speaking') {
      speakingStartedAtRef.current = performance.now();
    }
  }, [orbState]);

  const handleLocalSpeechActivity = useCallback(() => {
    if (orbStateRef.current !== 'speaking') return;
    const now = performance.now();

    // Layer 1: cooldown after agent starts speaking
    if (now - speakingStartedAtRef.current < SPEAKING_COOLDOWN_MS) return;

    // Layer 2: mic must be clearly louder than agent's own audio bleed
    const micAmp = micAmpRef.current;
    const spkAmp = speakerAmpRef.current;
    if (micAmp < spkAmp + BARGE_AMP_MARGIN) return;

    // Layer 3: throttle
    if (now - lastBargeRef.current < 800) return;
    lastBargeRef.current = now;

    stopPlayer();
    sendInterrupt();
  }, [stopPlayer, sendInterrupt]);

  const {
    startCapture, stopCapture, amplitude: micAmplitude, error: micError,
  } = useAudioCapture(sendAudio, { onSpeechActivity: handleLocalSpeechActivity });

  // Mirror amplitudes into refs so handleLocalSpeechActivity reads fresh values
  useEffect(() => { micAmpRef.current = micAmplitude; }, [micAmplitude]);
  useEffect(() => { speakerAmpRef.current = speakerAmplitude; }, [speakerAmplitude]);

  // Auto-create a guest user on load.
  useEffect(() => {
    async function fetchToken() {
      try {
        const email = `guest_${Math.random().toString(36).substring(7)}@example.com`;
        const pw = "Guest123!";
        let res = await fetch("http://localhost:8000/auth/register", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ email, password: pw }),
        });
        if (!res.ok && res.status !== 401) throw new Error("Auth failed");
        if (res.status === 401) {
          res = await fetch("http://localhost:8000/auth/login", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ email, password: pw }),
          });
        }
        const data = await res.json();
        setToken(data.access_token);
      } catch (e) {
        console.error("Auth error:", e);
      } finally {
        setIsInitializing(false);
      }
    }
    fetchToken();
  }, []);

  // Wire WebSocket → audio playback callbacks.
  useEffect(() => {
    setCallbacks(
      (b64) => queueAudioChunk(b64),
      () => stopPlayer(),
    );
  }, [setCallbacks, queueAudioChunk, stopPlayer]);

  // ── User actions ─────────────────────────────────────────────────────────
  const handleStart = useCallback(async () => {
    if (!token || orbState !== "idle") return;
    playWop();
    connect();
    await startCapture();
  }, [orbState, token, connect, startCapture]);

  const handleEnd = useCallback(() => {
    if (orbState === "idle") return;
    playClose();
    disconnect();
    stopCapture();
    stopPlayer();
    setOrbState("idle");
    setTurns([]);
  }, [orbState, disconnect, stopCapture, stopPlayer, setOrbState, setTurns]);

  const handleOrbClick = useCallback(() => {
    if (orbState === "idle") {
      handleStart();
    } else if (orbState === "speaking") {
      // Mid-sentence tap = interrupt
      sendInterrupt();
      stopPlayer();
    }
  }, [orbState, handleStart, sendInterrupt, stopPlayer]);

  // Spacebar to toggle session, Esc to interrupt
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.code === "Space" && (e.target as HTMLElement)?.tagName !== "INPUT") {
        e.preventDefault();
        if (orbState === "idle") handleStart();
        else if (orbState === "speaking") {
          sendInterrupt();
          stopPlayer();
        }
      } else if (e.key === "Escape") {
        if (orbState !== "idle") handleEnd();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [orbState, handleStart, handleEnd, sendInterrupt, stopPlayer]);

  // Choose which amplitude drives the orb's pulse.
  const orbAmplitude =
    orbState === "listening" ? micAmplitude :
    orbState === "speaking"  ? speakerAmplitude :
    0;

  const lastUserTurn = [...turns].reverse().find((t) => t.role === "user");
  const lastAssistantTurn = [...turns].reverse().find((t) => t.role === "assistant");
  const displayError = error || micError;

  return (
    <main className="relative h-screen w-screen overflow-hidden text-white"
          style={{
            background: "radial-gradient(ellipse at center, #1a0e05 0%, #050505 65%, #000 100%)",
          }}>

      {/* Top-right settings (placeholder for future) */}
      <div className="absolute top-4 right-4 z-20">
        <button
          aria-label="Settings"
          className="p-2 rounded-full text-neutral-400 hover:text-white hover:bg-white/5 transition"
        >
          <Settings size={20} />
        </button>
      </div>

      {/* Center column: orb + status text */}
      <div className="absolute inset-0 flex flex-col items-center justify-center pb-40">
        {isInitializing ? (
          <div className="text-neutral-500 animate-pulse">Initializing...</div>
        ) : (
          <>
            <ParticleOrb
              state={orbState}
              audioAmplitude={orbAmplitude}
              size={420}
              onClick={handleOrbClick}
            />

            <div className="mt-10 text-center">
              <div className="text-sm tracking-wide text-neutral-400">
                {displayError ? (
                  <span className="text-red-400">{displayError}</span>
                ) : (
                  STATUS_TEXT[orbState] ?? "Ready"
                )}
              </div>
              {lastUserTurn && (
                <div className="mt-3 text-base text-neutral-200 max-w-md mx-auto px-4 line-clamp-2">
                  {lastUserTurn.content}
                </div>
              )}
              {lastAssistantTurn && orbState !== "listening" && (
                <div className="mt-2 text-sm text-neutral-500 max-w-md mx-auto px-4 line-clamp-3 italic">
                  {lastAssistantTurn.content}
                </div>
              )}
            </div>
          </>
        )}
      </div>

      {/* Bottom action bar: close • status • mic */}
      <div className="absolute bottom-10 left-0 right-0 flex items-center justify-center gap-12 z-10">
        {/* Close / End session */}
        <button
          onClick={handleEnd}
          disabled={orbState === "idle"}
          aria-label="End session"
          className="
            w-14 h-14 rounded-full flex items-center justify-center
            bg-white/5 hover:bg-white/10
            border border-white/10
            backdrop-blur transition
            disabled:opacity-30 disabled:cursor-not-allowed
          "
        >
          <X size={22} className="text-neutral-300" />
        </button>

        {/* Mic / start */}
        <button
          onClick={handleStart}
          disabled={orbState !== "idle"}
          aria-label="Start"
          className="
            w-16 h-16 rounded-full flex items-center justify-center
            bg-white/5 hover:bg-white/10
            border border-white/10
            backdrop-blur transition
            disabled:opacity-50
          "
        >
          <Mic size={26} className={orbState === "listening" ? "text-amber-300" : "text-neutral-200"} />
        </button>
      </div>

      {/* Bottom hint */}
      {orbState === "idle" && !isInitializing && !displayError && (
        <div className="absolute bottom-2 left-0 right-0 text-center text-xs text-neutral-700">
          Press <span className="text-neutral-500">Space</span> to talk · <span className="text-neutral-500">Esc</span> to end
        </div>
      )}
    </main>
  );
}
