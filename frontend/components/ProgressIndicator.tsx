'use client';

import React from 'react';

export type ProgressStep =
  | 'uploading'
  | 'validating'
  | 'preprocessing'
  | 'inference'
  | 'uncertainty'
  | 'explanation'
  | 'hotspots'
  | 'preparing';

export type StepStatus = 'pending' | 'active' | 'done' | 'error';

interface Step {
  id: ProgressStep;
  label: string;
  description: string;
}

const STEPS: Step[] = [
  { id: 'uploading',     label: 'Uploading images',        description: 'Sending files to server' },
  { id: 'validating',   label: 'Validating imagery',       description: 'Checking format and bands' },
  { id: 'preprocessing',label: 'Preparing spectral bands', description: 'Extracting B02/B03/B04/B08 and normalizing' },
  { id: 'inference',    label: 'Running spatial model',    description: 'Siamese CNN change detection' },
  { id: 'uncertainty',  label: 'Estimating uncertainty',   description: `Monte Carlo Dropout inference` },
  { id: 'explanation',  label: 'Generating explanation',   description: 'Grad-CAM attribution map' },
  { id: 'hotspots',     label: 'Detecting hotspots',       description: 'Spatial change hotspot analysis' },
  { id: 'preparing',    label: 'Preparing results',        description: 'Building result dashboard' },
];

interface ProgressIndicatorProps {
  currentStep: ProgressStep | null;
  error?: string | null;
}

export default function ProgressIndicator({ currentStep, error }: ProgressIndicatorProps) {
  function getStatus(step: Step): StepStatus {
    if (!currentStep) return 'pending';
    if (error) {
      const idx = STEPS.findIndex(s => s.id === step.id);
      const currIdx = STEPS.findIndex(s => s.id === currentStep);
      if (idx === currIdx) return 'error';
      if (idx < currIdx) return 'done';
      return 'pending';
    }
    const idx = STEPS.findIndex(s => s.id === step.id);
    const currIdx = STEPS.findIndex(s => s.id === currentStep);
    if (idx < currIdx) return 'done';
    if (idx === currIdx) return 'active';
    return 'pending';
  }

  return (
    <div style={{
      background: 'rgba(13,22,48,0.8)',
      border: '1px solid rgba(0,212,255,0.2)',
      borderRadius: 16,
      padding: 28,
    }}>
      <div style={{ fontSize: 16, fontWeight: 700, color: '#f0f4ff', marginBottom: 20 }}>
        Running Change Analysis
      </div>

      <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
        {STEPS.map((step, i) => {
          const status = getStatus(step);
          return (
            <div key={step.id}>
              <div style={{
                display: 'flex',
                alignItems: 'center',
                gap: 12,
                padding: '10px 12px',
                borderRadius: 8,
                background: status === 'active' ? 'rgba(0,212,255,0.08)' : 'transparent',
                border: status === 'active' ? '1px solid rgba(0,212,255,0.2)' : '1px solid transparent',
                transition: 'all 0.3s ease',
              }}>
                {/* Icon */}
                <div style={{
                  width: 24,
                  height: 24,
                  borderRadius: '50%',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  flexShrink: 0,
                  fontSize: 13,
                  fontWeight: 700,
                  background: status === 'done' ? 'rgba(16,185,129,0.2)'
                    : status === 'active' ? 'rgba(0,212,255,0.15)'
                    : status === 'error' ? 'rgba(239,68,68,0.15)'
                    : 'rgba(255,255,255,0.05)',
                  border: `1px solid ${status === 'done' ? 'rgba(16,185,129,0.4)'
                    : status === 'active' ? 'rgba(0,212,255,0.4)'
                    : status === 'error' ? 'rgba(239,68,68,0.4)'
                    : 'rgba(255,255,255,0.1)'}`,
                  color: status === 'done' ? '#10b981'
                    : status === 'active' ? '#00d4ff'
                    : status === 'error' ? '#ef4444'
                    : '#64748b',
                  animation: status === 'active' ? 'pulse-glow 1.5s ease-in-out infinite' : 'none',
                }}>
                  {status === 'done' ? '✓' : status === 'error' ? '✗' : status === 'active' ? '●' : '○'}
                </div>

                {/* Label */}
                <div style={{ flex: 1 }}>
                  <div style={{
                    fontSize: 13,
                    fontWeight: status === 'active' ? 700 : 500,
                    color: status === 'done' ? '#10b981'
                      : status === 'active' ? '#f0f4ff'
                      : status === 'error' ? '#ef4444'
                      : '#64748b',
                  }}>
                    {step.label}
                  </div>
                  {status === 'active' && (
                    <div style={{ fontSize: 11, color: '#94a3b8', marginTop: 2 }}>
                      {step.description}…
                    </div>
                  )}
                </div>
              </div>

              {/* Connector line */}
              {i < STEPS.length - 1 && (
                <div style={{
                  marginLeft: 23,
                  width: 1,
                  height: 4,
                  background: status === 'done' ? 'rgba(16,185,129,0.4)' : 'rgba(255,255,255,0.08)',
                }} />
              )}
            </div>
          );
        })}
      </div>

      {error && (
        <div style={{
          marginTop: 16,
          padding: 12,
          background: 'rgba(239,68,68,0.08)',
          border: '1px solid rgba(239,68,68,0.3)',
          borderRadius: 8,
          fontSize: 13,
          color: '#ef4444',
          lineHeight: 1.5,
        }}>
          <strong>Error:</strong> {error}
        </div>
      )}

      {!error && (
        <div style={{ marginTop: 16, fontSize: 11, color: '#64748b', textAlign: 'center' }}>
          Using SiameseUNet with MC Dropout ({STEPS.find(s => s.id === 'uncertainty')?.description})
        </div>
      )}
    </div>
  );
}
