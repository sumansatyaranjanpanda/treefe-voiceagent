import { useState, useRef, useCallback, useEffect } from 'react';

const SAMPLE_RATE = 16000;
const CHUNK_MS = 100;
const CHUNK_SIZE = (SAMPLE_RATE * CHUNK_MS) / 1000;

// Client-side VAD: how loud (RMS, 0..1) before we say "user is speaking".
// Tuned for typical laptop mics with echo cancellation enabled.
// Lower = more sensitive (false-positive risk). Higher = misses quiet speech.
const LOCAL_VAD_THRESHOLD = 0.04;
// How many consecutive loud chunks before firing onSpeechActivity.
// Filters single-spike noise (clicks, pops).
const LOCAL_VAD_CONFIRM_CHUNKS = 2;

// Stricter thresholds applied while the agent is speaking. Browser EC
// removes most speaker bleed but residual echo can still clear the idle
// threshold; this gate ensures only genuine human speech (louder, longer)
// triggers a barge-in during agent playback.
const LOCAL_VAD_THRESHOLD_GATED = 0.10;
const LOCAL_VAD_CONFIRM_CHUNKS_GATED = 5;  // ~125ms sustained vs ~50ms idle

interface UseAudioCaptureOptions {
  /** Fires when local VAD detects sustained user speech. Used for barge-in. */
  onSpeechActivity?: () => void;
  /**
   * Returns true if the agent is currently speaking. When true, the hook
   * applies stricter VAD thresholds to reject residual echo from the speaker.
   * Pass a function (not a boolean) so the audio-processor closure always
   * sees the latest value without re-creating the processor.
   */
  getAgentSpeaking?: () => boolean;
}

export function useAudioCapture(
  onAudioData: (data: ArrayBuffer) => void,
  options: UseAudioCaptureOptions = {},
) {
  const [isCapturing, setIsCapturing] = useState(false);
  const [amplitude, setAmplitude] = useState(0);
  const [error, setError] = useState<string | null>(null);

  const contextRef = useRef<AudioContext | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const sourceRef = useRef<MediaStreamAudioSourceNode | null>(null);

  // Mirror callback into a ref so we don't have to recreate the processor
  // every time the parent re-renders.
  const onSpeechActivityRef = useRef(options.onSpeechActivity);
  useEffect(() => { onSpeechActivityRef.current = options.onSpeechActivity; },
            [options.onSpeechActivity]);

  // Same ref-mirror pattern for the agent-speaking getter — keeps the audio
  // processor closure reading the latest value without being re-created.
  const getAgentSpeakingRef = useRef(options.getAgentSpeaking);
  useEffect(() => { getAgentSpeakingRef.current = options.getAgentSpeaking; },
            [options.getAgentSpeaking]);

  const startCapture = useCallback(async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          sampleRate: SAMPLE_RATE,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });

      const AudioContext = window.AudioContext || (window as any).webkitAudioContext;
      const ctx = new AudioContext({ sampleRate: SAMPLE_RATE });
      
      const source = ctx.createMediaStreamSource(stream);
      // Using ScriptProcessor for simplicity/compatibility since we just need PCM bytes.
      // AudioWorklet is better but requires external files/blob URLs which can be tricky in Next.js
      const processor = ctx.createScriptProcessor(4096, 1, 1);

      let buffer: number[] = [];
      // Local VAD state: how many recent chunks were "loud enough" to be speech
      let consecutiveLoudChunks = 0;

      processor.onaudioprocess = (e) => {
        const inputData = e.inputBuffer.getChannelData(0);

        // RMS amplitude calculation
        let sum = 0;
        for (let i = 0; i < inputData.length; i++) {
          sum += inputData[i] * inputData[i];
          buffer.push(inputData[i]);
        }
        const rms = Math.sqrt(sum / inputData.length);
        setAmplitude(Math.min(1, rms * 5));

        // ── Local VAD: instant barge-in detection ─────────────────────────
        // Used by parent to stop TTS the moment user starts talking.
        // Two-mode thresholds: while agent is speaking, demand louder and
        // longer signal so residual speaker echo doesn't trigger a false barge-in.
        const agentSpeaking = getAgentSpeakingRef.current?.() ?? false;
        const threshold = agentSpeaking
          ? LOCAL_VAD_THRESHOLD_GATED
          : LOCAL_VAD_THRESHOLD;
        const confirmTarget = agentSpeaking
          ? LOCAL_VAD_CONFIRM_CHUNKS_GATED
          : LOCAL_VAD_CONFIRM_CHUNKS;

        if (rms >= threshold) {
          consecutiveLoudChunks++;
          if (consecutiveLoudChunks === confirmTarget) {
            onSpeechActivityRef.current?.();
          }
        } else {
          consecutiveLoudChunks = 0;
        }

        // Process chunks
        while (buffer.length >= CHUNK_SIZE) {
          const chunk = buffer.splice(0, CHUNK_SIZE);

          // Convert Float32 to Int16
          const pcm16 = new Int16Array(chunk.length);
          for (let i = 0; i < chunk.length; i++) {
            const s = Math.max(-1, Math.min(1, chunk[i]));
            pcm16[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
          }

          onAudioData(pcm16.buffer);
        }
      };

      source.connect(processor);
      processor.connect(ctx.destination);

      contextRef.current = ctx;
      streamRef.current = stream;
      processorRef.current = processor;
      sourceRef.current = source;
      
      setIsCapturing(true);
      setError(null);
    } catch (err: any) {
      setError(err.message || "Failed to access microphone");
      console.error("Capture error:", err);
    }
  }, [onAudioData]);

  const stopCapture = useCallback(() => {
    if (processorRef.current) {
      processorRef.current.disconnect();
      processorRef.current = null;
    }
    if (sourceRef.current) {
      sourceRef.current.disconnect();
      sourceRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (contextRef.current && contextRef.current.state !== 'closed') {
      contextRef.current.close();
      contextRef.current = null;
    }
    setIsCapturing(false);
    setAmplitude(0);
  }, []);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      stopCapture();
    };
  }, [stopCapture]);

  return { startCapture, stopCapture, isCapturing, amplitude, error };
}
