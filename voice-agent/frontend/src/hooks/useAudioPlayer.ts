import { useRef, useCallback, useEffect, useState } from 'react';

type AudioContextConstructor = typeof AudioContext;

export function useAudioPlayer() {
  const contextRef = useRef<AudioContext | null>(null);
  const nextStartTimeRef = useRef<number>(0);
  const sourceNodesRef = useRef<AudioBufferSourceNode[]>([]);
  const analyzerRef = useRef<AnalyserNode | null>(null);
  const [amplitude, setAmplitude] = useState(0);
  const reqFrameRef = useRef<number>(0);
  // Generation counter — bumped on every stop().
  // Chunks whose decode promise is still in flight when stop() runs
  // will see a stale generation and silently drop themselves.
  // This fixes a classic race: chunk arrives → starts decodeAudioData
  // (async, ~5-50ms) → user interrupts → stop() clears queue → decode finishes
  // → would re-queue and play on top of silence. Generation check kills it.
  const generationRef = useRef<number>(0);

  // Initialize context on first use to comply with browser autoplay policies
  const initContext = useCallback(() => {
    if (!contextRef.current) {
      const AudioContextCtor = (
        window.AudioContext ||
        (window as Window & { webkitAudioContext?: AudioContextConstructor }).webkitAudioContext
      );
      if (!AudioContextCtor) return;
      const ctx = new AudioContextCtor();
      contextRef.current = ctx;
      
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      analyser.connect(ctx.destination);
      analyzerRef.current = analyser;

      const updateAmplitude = () => {
        if (!analyzerRef.current) return;
        const dataArray = new Uint8Array(analyzerRef.current.frequencyBinCount);
        analyzerRef.current.getByteTimeDomainData(dataArray);
        
        let sum = 0;
        for (let i = 0; i < dataArray.length; i++) {
          const val = (dataArray[i] - 128) / 128;
          sum += val * val;
        }
        const rms = Math.sqrt(sum / dataArray.length);
        setAmplitude(Math.min(1, rms * 5));
        
        reqFrameRef.current = requestAnimationFrame(updateAmplitude);
      };
      
      updateAmplitude();
    }
    
    if (contextRef.current.state === 'suspended') {
      contextRef.current.resume();
    }
  }, []);

  const queueAudioChunk = useCallback(async (base64Wav: string) => {
    initContext();
    const ctx = contextRef.current!;
    const analyser = analyzerRef.current!;

    // Snapshot generation at the START — if stop() is called during decode,
    // generationRef.current will have moved past this and we'll bail out.
    const myGeneration = generationRef.current;

    try {
      const binaryString = window.atob(base64Wav);
      const len = binaryString.length;
      const bytes = new Uint8Array(len);
      for (let i = 0; i < len; i++) {
        bytes[i] = binaryString.charCodeAt(i);
      }

      const audioBuffer = await ctx.decodeAudioData(bytes.buffer);

      // RACE GUARD: if user interrupted while we were decoding, drop this chunk.
      if (myGeneration !== generationRef.current) {
        return;
      }

      const source = ctx.createBufferSource();
      source.buffer = audioBuffer;
      source.connect(analyser);

      const currentTime = ctx.currentTime;
      if (nextStartTimeRef.current < currentTime) {
        nextStartTimeRef.current = currentTime;
      }

      source.start(nextStartTimeRef.current);
      sourceNodesRef.current.push(source);
      nextStartTimeRef.current += audioBuffer.duration;

      source.onended = () => {
        sourceNodesRef.current = sourceNodesRef.current.filter((n) => n !== source);
      };
    } catch (err) {
      console.error("Error queueing audio chunk:", err);
    }
  }, [initContext]);

  const stop = useCallback(() => {
    // Bump generation FIRST so any in-flight decodes see the change.
    generationRef.current += 1;

    sourceNodesRef.current.forEach((source) => {
      try {
        source.stop();
        source.disconnect();
      } catch {
        // already stopped
      }
    });
    sourceNodesRef.current = [];
    nextStartTimeRef.current = 0;
    analyzerRef.current = null;
    setAmplitude(0);

    // Hard-kill all already scheduled browser audio. Source nodes can miss
    // edge cases when several chunks are queued ahead; closing the context
    // immediately silences everything and the next chunk will create a fresh one.
    const ctx = contextRef.current;
    contextRef.current = null;
    if (ctx && ctx.state !== 'closed') {
      void ctx.close().catch(() => {
        // ignore close races
      });
    }
  }, []);

  useEffect(() => {
    return () => {
      stop();
      if (reqFrameRef.current) cancelAnimationFrame(reqFrameRef.current);
      if (contextRef.current && contextRef.current.state !== 'closed') {
        contextRef.current.close();
      }
    };
  }, [stop]);

  return { queueAudioChunk, stop, amplitude };
}
