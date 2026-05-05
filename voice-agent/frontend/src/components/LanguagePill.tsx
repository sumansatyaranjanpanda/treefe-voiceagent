"use client";

import { motion, AnimatePresence } from 'framer-motion';
import { Globe2 } from 'lucide-react';

interface LanguagePillProps {
  languageCode: string | null;
}

const LANGUAGE_MAP: Record<string, string> = {
  'hi-IN': 'हिंदी',
  'ta-IN': 'தமிழ்',
  'bn-IN': 'বাংলা',
  'te-IN': 'తెలుగు',
  'ml-IN': 'മലയാളം',
  'mr-IN': 'मराठी',
  'gu-IN': 'ગુજરાતી',
  'kn-IN': 'ಕನ್ನಡ',
  'or-IN': 'ଓଡ଼ିଆ',
  'pa-IN': 'ਪੰਜਾਬੀ',
  'en-IN': 'English',
};

export function LanguagePill({ languageCode }: LanguagePillProps) {
  if (!languageCode) return null;
  
  const displayLabel = LANGUAGE_MAP[languageCode] || languageCode;

  return (
    <div className="absolute top-6 right-6 z-50">
      <AnimatePresence mode="wait">
        <motion.div
          key={languageCode}
          initial={{ opacity: 0, y: -10 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: 10 }}
          className="flex items-center gap-2 bg-neutral-900/80 backdrop-blur-md border border-neutral-800 px-4 py-2 rounded-full shadow-lg"
        >
          <Globe2 className="w-4 h-4 text-neutral-400" />
          <span className="text-sm font-medium text-neutral-200">{displayLabel}</span>
        </motion.div>
      </AnimatePresence>
    </div>
  );
}
