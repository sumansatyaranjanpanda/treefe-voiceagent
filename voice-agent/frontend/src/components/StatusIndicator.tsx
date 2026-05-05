"use client";

import { motion, AnimatePresence } from 'framer-motion';
import { OrbState } from '@/hooks/useVoiceWebSocket';

interface StatusIndicatorProps {
  state: OrbState;
  error: string | null;
}

export function StatusIndicator({ state, error }: StatusIndicatorProps) {
  const getStatusText = () => {
    if (error) return error;
    switch (state) {
      case 'idle': return 'Tap orb to start';
      case 'listening': return 'Listening...';
      case 'thinking': return 'Thinking...';
      case 'speaking': return 'Speaking (Tap to interrupt)';
    }
  };

  const isError = !!error;

  return (
    <div className="h-8 flex items-center justify-center mt-4">
      <AnimatePresence mode="wait">
        <motion.p
          key={getStatusText()}
          initial={{ opacity: 0, y: 5 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -5 }}
          className={`text-sm tracking-wide font-medium ${
            isError ? 'text-red-400' : 'text-neutral-500'
          }`}
        >
          {getStatusText()}
        </motion.p>
      </AnimatePresence>
    </div>
  );
}
