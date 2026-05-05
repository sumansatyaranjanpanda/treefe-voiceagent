"use client";

import { motion, Variants } from 'framer-motion';
import { OrbState } from '@/hooks/useVoiceWebSocket';

interface VoiceOrbProps {
  state: OrbState;
  audioAmplitude: number;
  onClick: () => void;
  onLongPress: () => void;
}

export function VoiceOrb({ state, audioAmplitude, onClick, onLongPress }: VoiceOrbProps) {
  // Normalize amplitude for scale effects
  const scaleFromAmp = 1 + (audioAmplitude * 0.4); // max scale 1.4

  const getOrbColor = () => {
    switch (state) {
      case 'idle': return 'rgba(255, 255, 255, 0.2)';
      case 'listening': return 'rgba(14, 165, 233, 0.8)'; // teal/blue
      case 'thinking': return 'rgba(139, 92, 246, 0.8)'; // purple
      case 'speaking': return 'rgba(245, 158, 11, 0.8)'; // amber
    }
  };

  const getGlowColor = () => {
    switch (state) {
      case 'idle': return 'rgba(255, 255, 255, 0.1)';
      case 'listening': return 'rgba(14, 165, 233, 0.4)';
      case 'thinking': return 'rgba(139, 92, 246, 0.4)';
      case 'speaking': return 'rgba(245, 158, 11, 0.4)';
    }
  };

  // Base animation variants for the main orb
  const orbVariants: Variants = {
    idle: {
      scale: [1, 1.05, 1],
      rotate: 0,
      transition: { duration: 4, repeat: Infinity, ease: "easeInOut" }
    },
    listening: {
      scale: scaleFromAmp,
      transition: { type: "spring", bounce: 0.5, damping: 10 }
    },
    thinking: {
      scale: [1, 1.1, 0.9, 1],
      rotate: [0, 90, 180, 360],
      borderRadius: ["50%", "45%", "55%", "50%"],
      transition: { duration: 2, repeat: Infinity, ease: "linear" }
    },
    speaking: {
      scale: scaleFromAmp,
      transition: { type: "spring", bounce: 0.3, damping: 15 }
    }
  };

  return (
    <div className="relative flex items-center justify-center w-64 h-64">
      {/* Outer Glow / Ripples */}
      {state === 'listening' || state === 'speaking' ? (
        <motion.div
          className="absolute rounded-full"
          style={{ backgroundColor: getGlowColor() }}
          animate={{
            width: ['100%', '150%'],
            height: ['100%', '150%'],
            opacity: [0.5, 0]
          }}
          transition={{
            duration: state === 'listening' ? 1.5 : 2,
            repeat: Infinity,
            ease: "easeOut"
          }}
        />
      ) : null}

      {/* Main Orb */}
      <motion.button
        className="relative z-10 rounded-full cursor-pointer focus:outline-none"
        style={{
          width: '120px',
          height: '120px',
          backgroundColor: getOrbColor(),
          boxShadow: `0 0 40px 10px ${getGlowColor()}`
        }}
        variants={orbVariants}
        animate={state}
        initial="idle"
        onClick={onClick}
        onContextMenu={(e) => {
          e.preventDefault();
          onLongPress();
        }}
      >
        {/* Inner gradient/texture depending on state */}
        {state === 'thinking' && (
          <motion.div 
            className="w-full h-full rounded-full"
            style={{
              background: 'radial-gradient(circle at 30% 30%, rgba(255,255,255,0.8), transparent)'
            }}
            animate={{ rotate: 360 }}
            transition={{ duration: 1.5, repeat: Infinity, ease: "linear" }}
          />
        )}
      </motion.button>
    </div>
  );
}
