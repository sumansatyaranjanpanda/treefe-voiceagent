/**
 * Shared types used by orb components and the realtime page.
 * Kept in /lib so components don't depend on any hook implementation —
 * makes it cheap to swap WebSocket → WebRTC → whatever next.
 */

export type OrbState = "idle" | "connecting" | "listening" | "thinking" | "speaking";

export interface Turn {
  role: "user" | "assistant";
  content: string;
  language?: string;
  timestamp?: number;
}
