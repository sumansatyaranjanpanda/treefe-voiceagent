"use client";

/**
 * ParticleOrb — Perplexity-style animated particle sphere.
 *
 * Renders ~3000 glowing particles distributed on a sphere surface using Three.js
 * Points geometry. Reacts to voice agent state (idle / listening / thinking /
 * speaking) by changing colour, rotation speed, and pulse amplitude.
 *
 * Why three.js (not canvas 2D): GPU-accelerated points scale smoothly to large
 * sizes and look like real points of light. Canvas 2D struggles past ~500 points.
 */

import { useEffect, useRef } from "react";
import * as THREE from "three";

import { OrbState } from "@/lib/types";

interface ParticleOrbProps {
  state: OrbState;
  audioAmplitude: number;       // 0.0 — 1.0
  size?: number;                // pixel size (square). Default 360.
  onClick?: () => void;
}

// Per-state visual configuration.
// Tweak these constants to change the orb's look.
const STATE_CONFIG: Record<OrbState, {
  color: THREE.Color;
  rotationSpeed: number;
  pulseAmplitude: number;
  particleSize: number;
}> = {
  idle:       { color: new THREE.Color("#d97706"), rotationSpeed: 0.08, pulseAmplitude: 0.02, particleSize: 0.025 }, // amber resting
  connecting: { color: new THREE.Color("#facc15"), rotationSpeed: 0.55, pulseAmplitude: 0.03, particleSize: 0.025 }, // yellow spinning — handshake in progress
  listening:  { color: new THREE.Color("#38bdf8"), rotationSpeed: 0.30, pulseAmplitude: 0.08, particleSize: 0.030 }, // sky-blue active
  thinking:   { color: new THREE.Color("#a78bfa"), rotationSpeed: 0.45, pulseAmplitude: 0.04, particleSize: 0.028 }, // violet
  speaking:   { color: new THREE.Color("#fbbf24"), rotationSpeed: 0.20, pulseAmplitude: 0.15, particleSize: 0.032 }, // golden
};

const PARTICLE_COUNT = 3000;
const SPHERE_RADIUS = 1.0;

export function ParticleOrb({
  state,
  audioAmplitude,
  size = 360,
  onClick,
}: ParticleOrbProps) {
  const containerRef = useRef<HTMLDivElement>(null);

  // Refs keep mutable state across animation frames without re-rendering.
  const sceneRef = useRef<THREE.Scene | null>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const pointsRef = useRef<THREE.Points | null>(null);
  const materialRef = useRef<THREE.PointsMaterial | null>(null);
  const basePositionsRef = useRef<Float32Array | null>(null);

  // Mirror props into refs so animation loop reads current values.
  const stateRef = useRef<OrbState>(state);
  const amplitudeRef = useRef<number>(audioAmplitude);
  useEffect(() => { stateRef.current = state; }, [state]);
  useEffect(() => { amplitudeRef.current = audioAmplitude; }, [audioAmplitude]);

  // ── Setup scene once on mount ──────────────────────────────────────────
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    sceneRef.current = scene;

    const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 100);
    camera.position.z = 3;
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setSize(size, size);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    // ── Generate particles on a sphere surface (Fibonacci spiral = even distribution) ──
    const positions = new Float32Array(PARTICLE_COUNT * 3);
    const phi = Math.PI * (3 - Math.sqrt(5)); // golden angle in radians
    for (let i = 0; i < PARTICLE_COUNT; i++) {
      const y = 1 - (i / (PARTICLE_COUNT - 1)) * 2;          // y goes from 1 to -1
      const radiusAtY = Math.sqrt(1 - y * y);
      const theta = phi * i;
      const x = Math.cos(theta) * radiusAtY;
      const z = Math.sin(theta) * radiusAtY;
      // Add tiny random radial jitter so it doesn't look mathematically perfect.
      const jitter = 0.97 + Math.random() * 0.06;
      positions[i * 3]     = x * SPHERE_RADIUS * jitter;
      positions[i * 3 + 1] = y * SPHERE_RADIUS * jitter;
      positions[i * 3 + 2] = z * SPHERE_RADIUS * jitter;
    }
    basePositionsRef.current = positions.slice(); // immutable copy for pulse calc

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));

    const material = new THREE.PointsMaterial({
      color: STATE_CONFIG.idle.color,
      size: STATE_CONFIG.idle.particleSize,
      transparent: true,
      opacity: 0.9,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      sizeAttenuation: true,
    });
    materialRef.current = material;

    const points = new THREE.Points(geometry, material);
    scene.add(points);
    pointsRef.current = points;

    // ── Animation loop ───────────────────────────────────────────────────
    let frameId = 0;
    let lastTime = performance.now();

    const animate = (now: number) => {
      const dt = (now - lastTime) / 1000;
      lastTime = now;

      const cfg = STATE_CONFIG[stateRef.current];
      const amp = amplitudeRef.current;

      // Smoothly lerp colour toward target colour
      material.color.lerp(cfg.color, Math.min(1, dt * 3));
      // Smoothly lerp particle size
      material.size += (cfg.particleSize - material.size) * Math.min(1, dt * 4);

      // Rotate the whole sphere
      points.rotation.y += dt * cfg.rotationSpeed;
      points.rotation.x += dt * cfg.rotationSpeed * 0.3;

      // Breathing / pulse effect: scale particles outward slightly
      // Scale modulates with amplitude when active — speech-reactive.
      const pulse = 1
        + cfg.pulseAmplitude * Math.sin(now * 0.002)
        + amp * 0.10;
      points.scale.setScalar(pulse);

      renderer.render(scene, camera);
      frameId = requestAnimationFrame(animate);
    };
    frameId = requestAnimationFrame(animate);

    // ── Cleanup ──────────────────────────────────────────────────────────
    return () => {
      cancelAnimationFrame(frameId);
      geometry.dispose();
      material.dispose();
      renderer.dispose();
      if (renderer.domElement.parentElement) {
        renderer.domElement.parentElement.removeChild(renderer.domElement);
      }
    };
  }, [size]);

  return (
    <div
      ref={containerRef}
      onClick={onClick}
      className="cursor-pointer select-none"
      style={{ width: size, height: size, touchAction: "manipulation" }}
      role="button"
      aria-label="Voice orb"
    />
  );
}
