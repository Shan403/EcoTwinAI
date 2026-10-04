'use client';

import React, { useRef, useEffect } from 'react';

interface HeatmapCanvasProps {
  data: number[][];
  colormap?: 'jet' | 'viridis' | 'plasma' | 'binary' | 'uncertainty' | 'cam' | 'diff';
  width?: number;
  height?: number;
  title?: string;
  min?: number;
  max?: number;
  overlayText?: string;
}

// Colormap color interpolation helpers
function getColor(v: number, cmap: string): [number, number, number, number] {
  const t = Math.max(0, Math.min(1, v));

  if (cmap === 'binary') {
    // 0 -> transparent/dark, 1 -> bright cyan/red
    return t > 0.5 ? [239, 68, 68, 230] : [15, 23, 42, 220];
  }

  if (cmap === 'uncertainty') {
    // 0 -> deep dark, 1 -> bright amber/orange warning
    const r = Math.round(t * 245);
    const g = Math.round(t * 158);
    const b = Math.round(t * 11);
    return [r, g, b, Math.round(100 + t * 155)];
  }

  if (cmap === 'cam') {
    // Jet-like colormap for Grad-CAM
    let r = 0, g = 0, b = 0;
    if (t < 0.25) {
      b = Math.round(255 * (t / 0.25));
    } else if (t < 0.5) {
      b = 255;
      g = Math.round(255 * ((t - 0.25) / 0.25));
    } else if (t < 0.75) {
      g = 255;
      r = Math.round(255 * ((t - 0.5) / 0.25));
      b = Math.round(255 * (1 - (t - 0.5) / 0.25));
    } else {
      r = 255;
      g = Math.round(255 * (1 - (t - 0.75) / 0.25));
    }
    return [r, g, b, 240];
  }

  if (cmap === 'diff') {
    // -1 to 1 normalized to 0 to 1: <0.5 is green (decrease), >0.5 is red (increase)
    if (t > 0.52) {
      const redIntensity = (t - 0.5) * 2;
      return [Math.round(239 * redIntensity), 30, 60, Math.round(180 * redIntensity)];
    } else if (t < 0.48) {
      const greenIntensity = (0.5 - t) * 2;
      return [16, Math.round(185 * greenIntensity), 129, Math.round(180 * greenIntensity)];
    }
    return [30, 41, 59, 120];
  }

  if (cmap === 'viridis') {
    // Approximate viridis
    const r = Math.round(68 + t * (253 - 68));
    const g = Math.round(1 + t * (231 - 1));
    const b = Math.round(84 + t * (37 - 84));
    return [r, g, b, 240];
  }

  // Default: cyan to purple/magenta gradient
  const r = Math.round(t * 220);
  const g = Math.round((1 - Math.abs(t - 0.5) * 2) * 212);
  const b = Math.round((1 - t) * 255 + t * 100);
  return [r, g, b, 235];
}

export default function HeatmapCanvas({
  data,
  colormap = 'jet',
  width = 256,
  height = 256,
  title,
  min,
  max,
  overlayText,
}: HeatmapCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !data || data.length === 0) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const rows = data.length;
    const cols = data[0].length;

    // Determine min/max for normalization if not specified
    let dataMin = min !== undefined ? min : Infinity;
    let dataMax = max !== undefined ? max : -Infinity;

    if (min === undefined || max === undefined) {
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const val = data[r][c];
          if (val < dataMin) dataMin = val;
          if (val > dataMax) dataMax = val;
        }
      }
      if (dataMax === dataMin) dataMax = dataMin + 1e-6;
    }

    const range = dataMax - dataMin;

    // Create an offscreen buffer at data resolution
    const imgData = ctx.createImageData(cols, rows);
    const buf = imgData.data;

    let idx = 0;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const val = data[r][c];
        const norm = range > 0 ? (val - dataMin) / range : 0.5;
        const [red, green, blue, alpha] = getColor(norm, colormap);
        buf[idx] = red;
        buf[idx + 1] = green;
        buf[idx + 2] = blue;
        buf[idx + 3] = alpha;
        idx += 4;
      }
    }

    // Render scaled to canvas size
    const offscreen = document.createElement('canvas');
    offscreen.width = cols;
    offscreen.height = rows;
    const offCtx = offscreen.getContext('2d');
    if (offCtx) {
      offCtx.putImageData(imgData, 0, 0);
      ctx.imageSmoothingEnabled = false;
      ctx.clearRect(0, 0, width, height);
      ctx.drawImage(offscreen, 0, 0, width, height);
    }
  }, [data, colormap, width, height, min, max]);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 6 }}>
      {title && (
        <div style={{ fontSize: 12, fontWeight: 600, color: 'var(--text-secondary)', textAlign: 'center' }}>
          {title}
        </div>
      )}
      <div style={{
        position: 'relative',
        width,
        height,
        borderRadius: 8,
        overflow: 'hidden',
        border: '1px solid var(--border)',
        boxShadow: '0 4px 16px rgba(0,0,0,0.4)'
      }}>
        <canvas
          ref={canvasRef}
          width={width}
          height={height}
          style={{ width: '100%', height: '100%', display: 'block' }}
        />
        {overlayText && (
          <div style={{
            position: 'absolute',
            bottom: 6,
            left: 6,
            background: 'rgba(0,0,0,0.7)',
            padding: '2px 6px',
            borderRadius: 4,
            fontSize: 10,
            color: 'var(--text-primary)',
            backdropFilter: 'blur(4px)'
          }}>
            {overlayText}
          </div>
        )}
      </div>
    </div>
  );
}
