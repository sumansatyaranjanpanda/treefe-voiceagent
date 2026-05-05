/**
 * UI sound effects, generated on the fly with Web Audio API.
 *
 * No audio files needed — we synthesise short tones with envelopes.
 * Cheap, instant, and they ship with the JS bundle.
 */

let audioCtx: AudioContext | null = null;

function getCtx(): AudioContext {
  if (!audioCtx) {
    // Lazy-init: AudioContext can only be created in a user gesture.
    audioCtx = new (window.AudioContext || (window as any).webkitAudioContext)();
  }
  // Resume on each call in case browser auto-suspended
  if (audioCtx.state === "suspended") audioCtx.resume();
  return audioCtx;
}

/**
 * Activation "wop" — short rising blip.
 * Like the sound you hear opening a voice assistant.
 */
export function playWop(): void {
  try {
    const ctx = getCtx();
    const now = ctx.currentTime;

    const osc = ctx.createOscillator();
    const gain = ctx.createGain();

    osc.type = "sine";
    osc.frequency.setValueAtTime(280, now);
    osc.frequency.exponentialRampToValueAtTime(680, now + 0.10);

    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(0.20, now + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.16);

    osc.connect(gain).connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.18);
  } catch {
    /* audio unavailable — silently ignore */
  }
}

/**
 * Close "boop" — short descending tone.
 * Played when the session is ended.
 */
export function playClose(): void {
  try {
    const ctx = getCtx();
    const now = ctx.currentTime;

    const osc = ctx.createOscillator();
    const gain = ctx.createGain();

    osc.type = "sine";
    osc.frequency.setValueAtTime(520, now);
    osc.frequency.exponentialRampToValueAtTime(180, now + 0.18);

    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(0.18, now + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.22);

    osc.connect(gain).connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.24);
  } catch {
    /* ignore */
  }
}
