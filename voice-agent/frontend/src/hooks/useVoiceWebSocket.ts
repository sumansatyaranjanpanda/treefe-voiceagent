import { useState, useRef, useCallback } from 'react';

// Must match ServerMessageType in backend
export type ServerMessage =
  | { type: 'session_ready'; session_id: string }
  | { type: 'stt_chunk'; text: string; is_final: boolean; language: string }
  | { type: 'llm_chunk'; text: string; turn_id?: string }
  | { type: 'tts_chunk'; audio_b64: string; turn_id?: string }
  | { type: 'audio_done'; turn_id?: string; cancelled?: boolean }
  | { type: 'thinking' }
  | { type: 'language_detected'; language: string }
  | { type: 'interrupted'; turn_id?: string; reason?: string }
  | { type: 'error'; code: string; error: string; details?: unknown; turn_id?: string };

export type OrbState = 'idle' | 'listening' | 'thinking' | 'speaking';

export interface Turn {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  isStreaming: boolean;
}

export function useVoiceWebSocket(token: string | null) {
  const [orbState, setOrbState] = useState<OrbState>('idle');
  const [isConnected, setIsConnected] = useState(false);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [detectedLanguage, setDetectedLanguage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const activeAssistantTurnIdRef = useRef<string | null>(null);
  
  // Handlers from the parent component
  const onAudioRef = useRef<((audioB64: string) => void) | null>(null);
  const onInterruptAckRef = useRef<(() => void) | null>(null);

  const connect = useCallback(() => {
    if (!token) return;
    if (wsRef.current?.readyState === WebSocket.OPEN) return;

    // Determine WS URL based on current host (assuming backend is on same domain or specific port)
    // For development, assuming backend is on port 8000
    const wsUrl = `ws://localhost:8000/ws/voice?token=${token}`;
    
    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;

    ws.onopen = () => {
      setIsConnected(true);
      setError(null);
    };

    ws.onclose = (event) => {
      setIsConnected(false);
      setOrbState('idle');
      activeAssistantTurnIdRef.current = null;
      if (event.code === 4001 || event.code === 403) {
        setError("Authentication failed or token expired.");
      } else if (event.code === 4029) {
        setError("Rate limit exceeded. Please try again later.");
      } else {
        setError("Connection disconnected.");
      }
      wsRef.current = null;
    };

    ws.onerror = (e) => {
      console.error("WebSocket error:", e);
    };

    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data) as ServerMessage;
        
        switch (msg.type) {
          case 'session_ready':
            setOrbState('listening');
            break;
            
          case 'stt_chunk':
            if (msg.language) setDetectedLanguage(msg.language);

            // Immutable update: produce new objects rather than mutating.
            // (Mutating breaks React 18+ StrictMode which runs reducers twice
            //  → token text was being doubled in dev.)
            setTurns(prev => {
              const lastTurn = prev[prev.length - 1];
              if (lastTurn && lastTurn.role === 'user' && lastTurn.isStreaming) {
                return prev.map((t, i) =>
                  i === prev.length - 1
                    ? { ...t, content: msg.text, isStreaming: !msg.is_final }
                    : t
                );
              }
              return [...prev, {
                id: Date.now().toString() + Math.random(),
                role: 'user',
                content: msg.text,
                isStreaming: !msg.is_final,
              }];
            });

            if (msg.is_final) {
              setOrbState('thinking');
            } else {
              setOrbState('listening');
            }
            break;

          case 'llm_chunk':
            setOrbState('speaking');
            if (msg.turn_id) {
              activeAssistantTurnIdRef.current = msg.turn_id;
            }
            setTurns(prev => {
              const lastTurn = prev[prev.length - 1];
              if (lastTurn && lastTurn.role === 'assistant' && lastTurn.isStreaming) {
                return prev.map((t, i) =>
                  i === prev.length - 1
                    ? { ...t, content: t.content + msg.text }
                    : t
                );
              }
              return [...prev, {
                id: Date.now().toString() + Math.random(),
                role: 'assistant',
                content: msg.text,
                isStreaming: true,
              }];
            });
            break;
            
          case 'tts_chunk':
            if (
              msg.turn_id &&
              msg.turn_id !== activeAssistantTurnIdRef.current
            ) {
              break;
            }
            if (onAudioRef.current) {
              onAudioRef.current(msg.audio_b64);
            }
            break;

          case 'audio_done':
            if (
              msg.turn_id &&
              msg.turn_id !== activeAssistantTurnIdRef.current
            ) {
              break;
            }
            activeAssistantTurnIdRef.current = null;
            // Agent finished speaking — return orb to "listening" so the
            // user can take their next turn. Mark assistant turn complete.
            setOrbState('listening');
            setTurns(prev => {
              const lastTurn = prev[prev.length - 1];
              if (lastTurn && lastTurn.role === 'assistant' && lastTurn.isStreaming) {
                return prev.map((t, i) =>
                  i === prev.length - 1 ? { ...t, isStreaming: false } : t
                );
              }
              return prev;
            });
            break;

          case 'thinking':
            // Backend signals it's processing the LLM call.
            // (Used as a heartbeat — main "thinking" trigger is stt_chunk is_final.)
            setOrbState(prev => (prev === 'speaking' ? prev : 'thinking'));
            break;

          case 'language_detected':
            setDetectedLanguage(msg.language);
            break;

          case 'interrupted':
            activeAssistantTurnIdRef.current = null;
            setOrbState('listening');
            if (onInterruptAckRef.current) {
              onInterruptAckRef.current();
            }
            // Mark last assistant turn as complete (immutable update)
            setTurns(prev => {
              const lastTurn = prev[prev.length - 1];
              if (lastTurn && lastTurn.role === 'assistant') {
                return prev.map((t, i) =>
                  i === prev.length - 1 ? { ...t, isStreaming: false } : t
                );
              }
              return prev;
            });
            break;
            
          case 'error':
            setError(`Error: ${msg.error}`);
            setOrbState('idle');
            break;
        }
      } catch (e) {
        console.error("Failed to parse message", e);
      }
    };
  }, [token]);

  const disconnect = useCallback(() => {
    if (wsRef.current) {
      activeAssistantTurnIdRef.current = null;
      // Try clean close first
      if (wsRef.current.readyState === WebSocket.OPEN) {
        wsRef.current.send(JSON.stringify({ type: 'end_session' }));
      }
      wsRef.current.close();
      wsRef.current = null;
    }
  }, []);

  const sendAudio = useCallback((buffer: ArrayBuffer) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(buffer);
    }
  }, []);

  const sendInterrupt = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      activeAssistantTurnIdRef.current = null;
      if (onInterruptAckRef.current) {
        onInterruptAckRef.current();
      }
      wsRef.current.send(JSON.stringify({ type: 'interrupt' }));
      setOrbState('listening');
    }
  }, []);

  // Set callbacks
  const setCallbacks = useCallback((onAudio: (b64: string) => void, onInterruptAck: () => void) => {
    onAudioRef.current = onAudio;
    onInterruptAckRef.current = onInterruptAck;
  }, []);

  return {
    connect,
    disconnect,
    sendAudio,
    sendInterrupt,
    setCallbacks,
    isConnected,
    orbState,
    turns,
    detectedLanguage,
    error,
    setOrbState, // allow override for finishing streaming manually
    setTurns,
  };
}
