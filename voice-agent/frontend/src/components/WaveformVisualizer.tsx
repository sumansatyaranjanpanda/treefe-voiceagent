"use client";

import { motion } from 'framer-motion';
import { OrbState } from '@/hooks/useVoiceWebSocket';
import { useEffect, useState } from 'react';

interface WaveformVisualizerProps {
  state: OrbState;
  amplitude: number; // 0 to 1
}

export function WaveformVisualizer({ state, amplitude }: WaveformVisualizerProps) {
  const [bars, setBars] = useState<number[]>(Array(32).fill(0));

  useEffect(() => {
    if (state !== 'listening' && state !== 'speaking') {
      setBars(Array(32).fill(0.05)); // resting state
      return;
    }

    // Simulate 32 frequency bands using the scalar amplitude + some noise
    const updateBars = () => {
      setBars(prev => prev.map((_, i) => {
        // Create a bell curve shape so center bars are taller
        const distance = Math.abs(16 - i) / 16; 
        const envelope = 1 - distance;
        
        // Add some random noise that scales with amplitude
        const noise = Math.random() * 0.5 * amplitude;
        
        // Target height
        const target = (amplitude * envelope) + noise + 0.05;
        
        return Math.min(1, Math.max(0.05, target));
      }));
    };

    // Update at 20fps
    const interval = setInterval(updateBars, 50);
    return () => clearInterval(interval);
  }, [state, amplitude]);

  const getColor = () => {
    if (state === 'listening') return 'bg-sky-400';
    if (state === 'speaking') return 'bg-amber-400';
    return 'bg-neutral-700';
  };

  return (
    <div className="flex items-center justify-center gap-1 h-16 w-full px-8">
      {bars.map((h, i) => (
        <motion.div
          key={i}
          className={`w-1 rounded-full ${getColor()}`}
          animate={{ height: `${h * 100}%` }}
          transition={{ type: 'spring', bounce: 0, damping: 20, stiffness: 200 }}
        />
      ))}
    </div>
  );
}
