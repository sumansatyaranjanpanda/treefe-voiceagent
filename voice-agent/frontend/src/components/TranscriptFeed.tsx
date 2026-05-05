"use client";

import { useRef, useEffect } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { Turn } from '@/hooks/useVoiceWebSocket';

interface TranscriptFeedProps {
  turns: Turn[];
  isThinking: boolean;
}

export function TranscriptFeed({ turns, isThinking }: TranscriptFeedProps) {
  const containerRef = useRef<HTMLDivElement>(null);

  // Auto-scroll to bottom
  useEffect(() => {
    if (containerRef.current) {
      containerRef.current.scrollTop = containerRef.current.scrollHeight;
    }
  }, [turns, isThinking]);

  return (
    <div 
      ref={containerRef}
      className="flex-1 w-full max-w-2xl mx-auto overflow-y-auto p-4 space-y-6 scroll-smooth"
    >
      <AnimatePresence initial={false}>
        {turns.map((turn) => (
          <motion.div
            key={turn.id}
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            className={`flex flex-col ${turn.role === 'user' ? 'items-end' : 'items-start'}`}
          >
            <span className="text-xs text-neutral-500 mb-1 uppercase tracking-wider">
              {turn.role}
            </span>
            <div 
              className={`max-w-[80%] rounded-2xl px-4 py-3 text-sm md:text-base ${
                turn.role === 'user' 
                  ? 'bg-neutral-800 text-neutral-100' 
                  : 'bg-transparent border border-neutral-800 text-neutral-200'
              }`}
            >
              {turn.content}
              {turn.isStreaming && (
                <span className="inline-block w-1 h-4 ml-1 bg-neutral-400 animate-pulse align-middle" />
              )}
            </div>
          </motion.div>
        ))}

        {isThinking && (
          <motion.div
            key="thinking"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.9 }}
            className="flex flex-col items-start"
          >
            <span className="text-xs text-neutral-500 mb-1 uppercase tracking-wider">
              assistant
            </span>
            <div className="bg-transparent border border-neutral-800 rounded-2xl px-6 py-4 flex gap-1">
              <motion.div className="w-2 h-2 rounded-full bg-neutral-500" animate={{ scale: [1, 1.5, 1], opacity: [0.5, 1, 0.5] }} transition={{ duration: 1, repeat: Infinity, delay: 0 }} />
              <motion.div className="w-2 h-2 rounded-full bg-neutral-500" animate={{ scale: [1, 1.5, 1], opacity: [0.5, 1, 0.5] }} transition={{ duration: 1, repeat: Infinity, delay: 0.2 }} />
              <motion.div className="w-2 h-2 rounded-full bg-neutral-500" animate={{ scale: [1, 1.5, 1], opacity: [0.5, 1, 0.5] }} transition={{ duration: 1, repeat: Infinity, delay: 0.4 }} />
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
