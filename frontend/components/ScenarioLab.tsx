'use client';

import React, { useState, useEffect } from 'react';
import type { ScenarioResult, UploadScenarioResult } from '@/lib/api';
import { api } from '@/lib/api';
import HeatmapCanvas from './HeatmapCanvas';

interface ScenarioLabProps {
  selectedSample: number;
  uploadedBefore?: File | null;
  uploadedAfter?: File | null;
  uploadedBeforeFiles?: File[];
  uploadedAfterFiles?: File[];
}

const SCENARIO_PRESETS = [
  {
    id: 'spectral_shift',
    title: 'Vegetation Loss Stress (NIR Depletion)',
    desc: 'Simulates acute canopy die-off / logging by suppressing Near-Infrared (Band 08) reflectance in post-event footprint.',
    color: '#10b981',
  },
  {
    id: 'urban_expansion',
    title: 'Urban Impervious Surface Shift',
    desc: 'Simulates concrete/asphalt paving by shifting visible bands (B02, B03, B04) toward higher albedo and reducing NDVI.',
    color: '#00d4ff',
  },
  {
    id: 'moisture_stress',
    title: 'Drought & Moisture Stress',
    desc: 'Applies systemic reflectance suppression across Green (B03) and NIR (B08) simulating severe aridification.',
    color: '#f59e0b',
  },
  {
    id: 'atmospheric_noise',
    title: 'Atmospheric / Cloud Haze Perturbation',
    desc: 'Stress tests model robustness against atmospheric attenuation and thin cirrus haze artifacting.',
    color: '#8b5cf6',
  },
];

export default function ScenarioLab({
  selectedSample,
  uploadedBefore,
  uploadedAfter,
  uploadedBeforeFiles = [],
  uploadedAfterFiles = [],
}: ScenarioLabProps) {
  const bFiles = uploadedBeforeFiles.length > 0 ? uploadedBeforeFiles : (uploadedBefore ? [uploadedBefore] : []);
  const aFiles = uploadedAfterFiles.length > 0 ? uploadedAfterFiles : (uploadedAfter ? [uploadedAfter] : []);
  const hasUploadedImages = bFiles.length > 0 && aFiles.length > 0;

  const [mode, setMode] = useState<'dataset' | 'upload'>(hasUploadedImages ? 'upload' : 'dataset');
  const [scenarioType, setScenarioType] = useState('spectral_shift');
  const [pressurePct, setPressurePct] = useState(100);
  const [result, setResult] = useState<ScenarioResult | null>(null);
  const [uploadResult, setUploadResult] = useState<UploadScenarioResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runScenario = async () => {
    setLoading(true);
    setError(null);
    try {
      if (mode === 'upload' && hasUploadedImages) {
        const res = await api.uploadScenario(bFiles, aFiles, scenarioType, pressurePct);
        setUploadResult(res);
        setResult(null);
      } else {
        const res = await api.scenario(selectedSample, 'test', pressurePct, scenarioType);
        setResult(res);
        setUploadResult(null);
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Scenario computation failed');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    runScenario();
  }, [selectedSample, scenarioType, mode]);

  const activeResult = mode === 'upload' ? uploadResult : result;
  const activeChangePct = mode === 'upload'
    ? (uploadResult ? { baseline: uploadResult.baseline_change_pct, scenario: uploadResult.scenario_change_pct, delta: uploadResult.delta_change_pct } : null)
    : (result ? { baseline: result.baseline_change_pct, scenario: result.scenario_change_pct, delta: result.delta_change_pct } : null);
  const activeDiffMap = mode === 'upload' ? uploadResult?.diff_map : result?.diff_map;
  const activeDisclaimer = mode === 'upload' ? uploadResult?.disclaimer : result?.disclaimer;


  const activePreset = SCENARIO_PRESETS.find((p) => p.id === scenarioType) || SCENARIO_PRESETS[0];

  return (
    <div style={{ padding: '32px 40px', maxWidth: 1400, margin: '0 auto' }}>
      {/* Header */}
      <div className="glass-card" style={{ padding: '28px 36px', marginBottom: 28 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 20 }}>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
              <span className="badge badge-orange">COUNTERFACTUAL LAB</span>
              <span className="badge badge-blue">IMAGE-SPACE SENSITIVITY</span>
            </div>
            <h1 style={{ fontSize: '2rem', fontWeight: 800, color: 'var(--text-primary)' }}>
              Model Sensitivity & Stress Testing Lab
            </h1>
            <p style={{ color: 'var(--text-secondary)', fontSize: 14, marginTop: 4, maxWidth: 780, lineHeight: 1.5 }}>
              Evaluate Siamese network sensitivity to synthetic spectral interventions. Test how canopy loss,
              urban impervious surface construction, and atmospheric perturbations shift detected change probabilities.
            </p>
          </div>

          <div style={{
            background: 'rgba(245, 158, 11, 0.1)',
            border: '1px solid rgba(245, 158, 11, 0.3)',
            borderRadius: 10,
            padding: '12px 18px',
            maxWidth: 340,
            fontSize: 11,
            color: 'var(--accent-orange)',
            lineHeight: 1.5,
          }}>
            <strong>Scenario Lab:</strong> Explore how controlled changes to model inputs affect model predictions.
            Scenario results are model-level sensitivity simulations and should not be interpreted as causal environmental forecasts.
          </div>

          {/* Mode toggle */}
          {hasUploadedImages && (
            <div style={{ display: 'flex', gap: 8, marginTop: 12 }}>
              <button
                onClick={() => setMode('upload')}
                style={{
                  padding: '6px 14px', borderRadius: 6, fontSize: 12, fontWeight: 700, cursor: 'pointer', border: 'none',
                  background: mode === 'upload' ? 'rgba(0,212,255,0.2)' : 'rgba(255,255,255,0.05)',
                  color: mode === 'upload' ? '#00d4ff' : '#64748b',
                }}
              >
                🛰 Your Uploaded Images
              </button>
              <button
                onClick={() => setMode('dataset')}
                style={{
                  padding: '6px 14px', borderRadius: 6, fontSize: 12, fontWeight: 700, cursor: 'pointer', border: 'none',
                  background: mode === 'dataset' ? 'rgba(0,212,255,0.2)' : 'rgba(255,255,255,0.05)',
                  color: mode === 'dataset' ? '#00d4ff' : '#64748b',
                }}
              >
                📦 Dataset Sample
              </button>
            </div>
          )}
        </div>
      </div>

      {/* Preset Selector Grid */}
      <div style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))',
        gap: 16,
        marginBottom: 28,
      }}>
        {SCENARIO_PRESETS.map((preset) => (
          <div
            key={preset.id}
            onClick={() => setScenarioType(preset.id)}
            style={{
              padding: 20,
              borderRadius: 12,
              background: scenarioType === preset.id ? 'rgba(13, 22, 48, 0.95)' : 'var(--bg-card)',
              border: `1px solid ${scenarioType === preset.id ? preset.color : 'var(--border)'}`,
              cursor: 'pointer',
              transition: 'all 0.2s ease',
              boxShadow: scenarioType === preset.id ? `0 0 20px ${preset.color}25` : 'none',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 8 }}>
              <div style={{ width: 10, height: 10, borderRadius: '50%', background: preset.color }} />
              <div style={{ fontWeight: 700, fontSize: 14, color: 'var(--text-primary)' }}>
                {preset.title}
              </div>
            </div>
            <div style={{ fontSize: 12, color: 'var(--text-muted)', lineHeight: 1.5 }}>
              {preset.desc}
            </div>
          </div>
        ))}
      </div>

      {/* Controls Bar */}
      <div className="glass-card" style={{ padding: '20px 28px', marginBottom: 28, display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 20 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 20, flex: 1, minWidth: 300 }}>
          <span style={{ fontSize: 13, fontWeight: 600, color: 'var(--text-primary)' }}>
            Stress Pressure Intensity:
          </span>
          <input
            type="range"
            min="25"
            max="200"
            step="25"
            value={pressurePct}
            onChange={(e) => setPressurePct(Number(e.target.value))}
            style={{ flex: 1, maxWidth: 280, accentColor: activePreset.color }}
          />
          <span style={{ fontSize: 14, fontWeight: 700, color: activePreset.color, minWidth: 50 }}>
            {pressurePct}%
          </span>
        </div>

        <button
          className="btn-primary"
          onClick={runScenario}
          disabled={loading}
          style={{ padding: '8px 24px' }}
        >
          {loading ? 'Evaluating Scenario…' : 'Simulate Counterfactual'}
        </button>
      </div>

      {/* Results View */}
      {error && (
        <div style={{ padding: 16, background: 'rgba(239, 68, 68, 0.1)', border: '1px solid var(--accent-red)', borderRadius: 10, color: 'var(--accent-red)', marginBottom: 24, fontSize: 13 }}>
          {error}
        </div>
      )}

      {loading ? (
        <div className="glass-card" style={{ padding: 80, textAlign: 'center', color: 'var(--text-muted)' }}>
          <div className="animate-spin" style={{ width: 36, height: 36, border: '3px solid var(--border)', borderTopColor: 'var(--accent-primary)', borderRadius: '50%', margin: '0 auto 16px' }} />
          <span>Synthesizing counterfactual tensor and evaluating Siamese sensitivity…</span>
        </div>
      ) : activeChangePct ? (
        <div>
          {/* Visual Heatmaps Row */}
          <div className="glass-card" style={{ padding: 28, marginBottom: 28 }}>
            <h3 style={{ fontSize: 16, fontWeight: 700, color: 'var(--text-primary)', marginBottom: 20, textAlign: 'center' }}>
              Spatial Sensitivity Response
            </h3>

            <div style={{ display: 'flex', justifyContent: 'center', gap: 32, flexWrap: 'wrap' }}>
              {activeDiffMap && (
                <HeatmapCanvas
                  data={activeDiffMap}
                  colormap="diff"
                  width={300}
                  height={300}
                  title="Probability Delta Map (ΔP = P_scenario − P_baseline)"
                  overlayText="Green: Decreased | Red: Increased"
                />
              )}
            </div>

            {/* Difference Colorbar */}
            <div style={{ marginTop: 24, maxWidth: 500, margin: '20px auto 0', padding: 12, background: 'var(--bg-card)', borderRadius: 8, border: '1px solid var(--border)', fontSize: 11 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', color: 'var(--text-muted)', marginBottom: 4 }}>
                <span>Decreased Probability (&lt; -0.1)</span>
                <span>Invariant</span>
                <span>Increased Probability (&gt; +0.1)</span>
              </div>
              <div style={{ height: 8, borderRadius: 4, background: 'linear-gradient(90deg, #10b981, #1e293b, #ef4444)' }} />
            </div>
          </div>

          {/* Quantitative Impact Stats */}
          <div style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
            gap: 20,
          }}>
            <div className="metric-card">
              <div className="metric-label">Baseline Change %</div>
              <div style={{ fontSize: 24, fontWeight: 700, color: 'var(--text-secondary)', marginTop: 6 }}>
                {activeChangePct.baseline.toFixed(2)}%
              </div>
            </div>

            <div className="metric-card">
              <div className="metric-label">Scenario Change %</div>
              <div style={{ fontSize: 24, fontWeight: 700, color: 'var(--accent-primary)', marginTop: 6 }}>
                {activeChangePct.scenario.toFixed(2)}%
              </div>
            </div>

            <div className="metric-card">
              <div className="metric-label">Net Sensitivity Delta</div>
              <div style={{
                fontSize: 24,
                fontWeight: 700,
                color: activeChangePct.delta >= 0 ? 'var(--accent-red)' : 'var(--accent-green)',
                marginTop: 6,
              }}>
                {activeChangePct.delta >= 0 ? `+${activeChangePct.delta.toFixed(2)}%` : `${activeChangePct.delta.toFixed(2)}%`}
              </div>
            </div>

            {result?.difference_stats && (
              <div className="metric-card">
                <div className="metric-label">Footprint Distribution</div>
                <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginTop: 8, display: 'flex', flexDirection: 'column', gap: 4 }}>
                  <div>Increased: <strong style={{ color: 'var(--accent-red)' }}>{result.difference_stats.pct_increased.toFixed(1)}%</strong></div>
                  <div>Decreased: <strong style={{ color: 'var(--accent-green)' }}>{result.difference_stats.pct_decreased.toFixed(1)}%</strong></div>
                  <div>Invariant: <strong style={{ color: 'var(--text-muted)' }}>{result.difference_stats.pct_minimal.toFixed(1)}%</strong></div>
                </div>
              </div>
            )}
          </div>

          {activeDisclaimer && (
            <div style={{ marginTop: 20, padding: 12, background: 'rgba(245,158,11,0.06)', border: '1px solid rgba(245,158,11,0.2)', borderRadius: 8, fontSize: 11, color: '#94a3b8', lineHeight: 1.5 }}>
              {activeDisclaimer}
            </div>
          )}
        </div>
      ) : null}
    </div>
  );
}
