'use client';

import React, { useState, useEffect } from 'react';
import type { PredictResult, UncertaintyResult, ExplainResult } from '@/lib/api';
import { api } from '@/lib/api';
import HeatmapCanvas from './HeatmapCanvas';

interface AnalyzePanelProps {
  selectedSample: number;
  onSampleChange: (idx: number) => void;
}

export default function AnalyzePanel({ selectedSample, onSampleChange }: AnalyzePanelProps) {
  const [split, setSplit] = useState('test');
  const [nPasses, setNPasses] = useState(20);
  const [uncertaintyThreshold, setUncertaintyThreshold] = useState(0.12);
  const [decisionThreshold, setDecisionThreshold] = useState(0.5);

  const [predictData, setPredictData] = useState<PredictResult | null>(null);
  const [uncertData, setUncertData] = useState<UncertaintyResult | null>(null);
  const [explainData, setExplainData] = useState<ExplainResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [activeTab, setActiveTab] = useState<'xai' | 'uncertainty' | 'comparison'>('xai');

  const runAnalysis = async () => {
    setLoading(true);
    try {
      const [pred, uncert, exp] = await Promise.all([
        api.predict(selectedSample, split, decisionThreshold),
        api.predictUncertainty(selectedSample, split, nPasses, uncertaintyThreshold),
        api.explain(selectedSample, split),
      ]);
      setPredictData(pred);
      setUncertData(uncert);
      setExplainData(exp);
    } catch (e) {
      console.error('Error running XAI analysis:', e);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    runAnalysis();
  }, [selectedSample, split]);

  return (
    <div style={{ padding: '32px 40px', maxWidth: 1400, margin: '0 auto' }}>
      {/* Header */}
      <div className="glass-card" style={{ padding: '24px 32px', marginBottom: 28 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 16 }}>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 4 }}>
              <span className="badge badge-blue">INTERPRETABILITY & TRUST</span>
              <span className="badge badge-orange">MONTE CARLO DROPOUT</span>
            </div>
            <h1 style={{ fontSize: '1.75rem', fontWeight: 800, color: 'var(--text-primary)' }}>
              Explainable AI & Uncertainty Diagnostics
            </h1>
            <p style={{ color: 'var(--text-secondary)', fontSize: 13, marginTop: 4, maxWidth: 680 }}>
              Inspect model saliency using gradient-weighted activation mapping (Grad-CAM) and quantify
              epistemic uncertainty via Monte Carlo Dropout predictive distributions.
            </p>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 16 }}>
            <div>
              <div style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 4 }}>SAMPLE INDEX</div>
              <select
                value={selectedSample}
                onChange={(e) => onSampleChange(Number(e.target.value))}
                style={{
                  background: 'var(--bg-card)',
                  color: 'var(--text-primary)',
                  border: '1px solid var(--border-accent)',
                  borderRadius: 6,
                  padding: '6px 12px',
                  fontSize: 13,
                  outline: 'none',
                }}
              >
                {[0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map((i) => (
                  <option key={i} value={i}>Sample #{i}</option>
                ))}
              </select>
            </div>

            <div>
              <div style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 4 }}>SPLIT</div>
              <select
                value={split}
                onChange={(e) => setSplit(e.target.value)}
                style={{
                  background: 'var(--bg-card)',
                  color: 'var(--text-primary)',
                  border: '1px solid var(--border)',
                  borderRadius: 6,
                  padding: '6px 12px',
                  fontSize: 13,
                  outline: 'none',
                }}
              >
                <option value="test">Test (Unseen)</option>
                <option value="val">Validation</option>
                <option value="train">Train</option>
              </select>
            </div>

            <button
              className="btn-primary"
              onClick={runAnalysis}
              disabled={loading}
              style={{ marginTop: 14, padding: '8px 20px' }}
            >
              {loading ? 'Analyzing…' : 'Run Diagnostics'}
            </button>
          </div>
        </div>
      </div>

      {/* Tabs */}
      <div style={{ display: 'flex', gap: 8, marginBottom: 24 }}>
        <button
          className={`btn-secondary ${activeTab === 'xai' ? 'active' : ''}`}
          onClick={() => setActiveTab('xai')}
          style={{
            background: activeTab === 'xai' ? 'var(--accent-primary)' : 'var(--bg-card)',
            color: activeTab === 'xai' ? '#000' : 'var(--text-primary)',
            fontWeight: 600,
          }}
        >
          🔬 Grad-CAM Visual Attribution
        </button>
        <button
          className={`btn-secondary ${activeTab === 'uncertainty' ? 'active' : ''}`}
          onClick={() => setActiveTab('uncertainty')}
          style={{
            background: activeTab === 'uncertainty' ? 'var(--accent-primary)' : 'var(--bg-card)',
            color: activeTab === 'uncertainty' ? '#000' : 'var(--text-primary)',
            fontWeight: 600,
          }}
        >
          🎲 Monte Carlo Uncertainty (N={nPasses})
        </button>
        <button
          className={`btn-secondary ${activeTab === 'comparison' ? 'active' : ''}`}
          onClick={() => setActiveTab('comparison')}
          style={{
            background: activeTab === 'comparison' ? 'var(--accent-primary)' : 'var(--bg-card)',
            color: activeTab === 'comparison' ? '#000' : 'var(--text-primary)',
            fontWeight: 600,
          }}
        >
          ⊞ 4-Quad Comparison Matrix
        </button>
      </div>

      {/* Main Viewport Content */}
      {loading ? (
        <div className="glass-card" style={{ padding: 80, textAlign: 'center', color: 'var(--text-muted)' }}>
          <div className="animate-spin" style={{ width: 40, height: 40, border: '3px solid var(--border)', borderTopColor: 'var(--accent-primary)', borderRadius: '50%', margin: '0 auto 16px' }} />
          <div style={{ fontSize: 16, fontWeight: 600, color: 'var(--text-primary)' }}>
            Calculating Backpropagated Gradients & Stochastic Forward Passes…
          </div>
          <div style={{ fontSize: 12, marginTop: 4 }}>
            Evaluating layer gradients and epistemic variance across multi-spectral tensors
          </div>
        </div>
      ) : (
        <div>
          {/* Tab 1: Grad-CAM Saliency */}
          {activeTab === 'xai' && explainData && (
            <div style={{ display: 'grid', gridTemplateColumns: '1.2fr 1fr', gap: 24 }}>
              <div className="glass-card" style={{ padding: 28, display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
                <h3 style={{ fontSize: 16, fontWeight: 700, color: 'var(--text-primary)', marginBottom: 20 }}>
                  Gradient-Weighted Class Activation Map (Grad-CAM)
                </h3>

                <div style={{ display: 'flex', gap: 24, justifyContent: 'center', flexWrap: 'wrap' }}>
                  <HeatmapCanvas
                    data={explainData.cam_map}
                    colormap="cam"
                    width={280}
                    height={280}
                    title="Grad-CAM Saliency Heatmap"
                    overlayText="Feature Causal Weight"
                  />
                  <HeatmapCanvas
                    data={explainData.prediction_map}
                    colormap="jet"
                    width={280}
                    height={280}
                    title="Model Output Probability"
                    overlayText="Predicted Change Prob"
                  />
                </div>

                <div style={{ marginTop: 24, width: '100%', maxWidth: 500, background: 'var(--bg-card)', padding: 12, borderRadius: 8, border: '1px solid var(--border)', fontSize: 11 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', color: 'var(--text-muted)', marginBottom: 4 }}>
                    <span>Low Saliency (Inactive)</span>
                    <span>Moderate Activation</span>
                    <span>High Causal Importance</span>
                  </div>
                  <div style={{ height: 6, borderRadius: 3, background: 'linear-gradient(90deg, #0000ff, #00ffff, #00ff00, #ffff00, #ff0000)' }} />
                </div>
              </div>

              {/* Defense Rationale Box */}
              <div className="glass-card" style={{ padding: 28, display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}>
                <div>
                  <h3 style={{ fontSize: 16, fontWeight: 700, color: 'var(--text-primary)', marginBottom: 14 }}>
                    IEEE Defense Justification: Why Grad-CAM?
                  </h3>

                  <div style={{ fontSize: 13, color: 'var(--text-secondary)', lineHeight: 1.6, display: 'flex', flexDirection: 'column', gap: 12 }}>
                    <p>
                      <strong>1. Attribution Target:</strong> Grad-CAM targets the final feature difference fusion layer of our weight-shared Siamese CNN encoder before feeding into the spatial decoder.
                    </p>
                    <p>
                      <strong>2. Gradient Weighting:</strong> By computing the gradient of the change logit with respect to feature maps <span style={{ fontFamily: 'monospace', color: 'var(--accent-primary)' }}>A_k</span>, we obtain channel weights <span style={{ fontFamily: 'monospace', color: 'var(--accent-primary)' }}>α_k = (1/Z) Σ_i Σ_j (∂Y / ∂A_k_ij)</span>.
                    </p>
                    <p>
                      <strong>3. Linear Combination & ReLU:</strong> The weighted combination is rectified (<span style={{ fontFamily: 'monospace', color: 'var(--accent-primary)' }}>ReLU(Σ α_k A_k)</span>) to isolate spectral features that positively contribute to detecting land transformation.
                    </p>
                    <p>
                      <strong>4. Verification:</strong> Saliency peaks correlate with true ground-truth deforestation/urbanization edges rather than sensor noise or co-registration artifacts.
                    </p>
                  </div>
                </div>

                <div style={{ marginTop: 20, padding: 12, background: 'rgba(0, 212, 255, 0.08)', borderRadius: 8, border: '1px solid var(--border-accent)', fontSize: 11, color: 'var(--accent-primary)' }}>
                  <strong>Scientific Rigor:</strong> Grad-CAM explains the <em>decision rationale</em> of the Siamese network, guaranteeing transparent accountability for conservation actions.
                </div>
              </div>
            </div>
          )}

          {/* Tab 2: Uncertainty */}
          {activeTab === 'uncertainty' && uncertData && (
            <div style={{ display: 'grid', gridTemplateColumns: '1.2fr 1fr', gap: 24 }}>
              <div className="glass-card" style={{ padding: 28, display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
                <h3 style={{ fontSize: 16, fontWeight: 700, color: 'var(--text-primary)', marginBottom: 20 }}>
                  Monte Carlo Dropout Predictive Variance
                </h3>

                <div style={{ display: 'flex', gap: 24, justifyContent: 'center', flexWrap: 'wrap' }}>
                  <HeatmapCanvas
                    data={uncertData.uncertainty_std}
                    colormap="uncertainty"
                    width={280}
                    height={280}
                    title={`Epistemic Uncertainty (Std Dev σ)`}
                    overlayText={`Mean σ: ${uncertData.stats.mean_uncertainty.toFixed(4)}`}
                  />
                  <HeatmapCanvas
                    data={uncertData.reliable_change}
                    colormap="binary"
                    width={280}
                    height={280}
                    title="Reliable Change Mask"
                    overlayText={`Uncertainty Filtered (< ${uncertaintyThreshold})`}
                  />
                </div>
              </div>

              {/* Uncertainty Tuning Controls */}
              <div className="glass-card" style={{ padding: 28, display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}>
                <div>
                  <h3 style={{ fontSize: 16, fontWeight: 700, color: 'var(--text-primary)', marginBottom: 16 }}>
                    Uncertainty Hyperparameters
                  </h3>

                  <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
                    <div>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, marginBottom: 6 }}>
                        <span style={{ color: 'var(--text-secondary)' }}>Stochastic MC Passes (N):</span>
                        <span style={{ color: 'var(--accent-primary)', fontWeight: 700 }}>{nPasses}</span>
                      </div>
                      <input
                        type="range"
                        min="5"
                        max="30"
                        step="5"
                        value={nPasses}
                        onChange={(e) => setNPasses(Number(e.target.value))}
                        style={{ width: '100%', accentColor: 'var(--accent-primary)' }}
                      />
                      <div style={{ fontSize: 10, color: 'var(--text-muted)', marginTop: 4 }}>
                        Higher passes yield smoother empirical posterior variance estimates.
                      </div>
                    </div>

                    <div>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, marginBottom: 6 }}>
                        <span style={{ color: 'var(--text-secondary)' }}>Uncertainty Tolerance Threshold (σ_max):</span>
                        <span style={{ color: 'var(--accent-orange)', fontWeight: 700 }}>{uncertaintyThreshold.toFixed(2)}</span>
                      </div>
                      <input
                        type="range"
                        min="0.04"
                        max="0.25"
                        step="0.01"
                        value={uncertaintyThreshold}
                        onChange={(e) => setUncertaintyThreshold(Number(e.target.value))}
                        style={{ width: '100%', accentColor: 'var(--accent-orange)' }}
                      />
                      <div style={{ fontSize: 10, color: 'var(--text-muted)', marginTop: 4 }}>
                        Predictions with standard deviation above this threshold are classified as ambiguous/unreliable.
                      </div>
                    </div>

                    {/* Stats Table */}
                    <div style={{ background: 'var(--bg-card)', padding: 16, borderRadius: 10, border: '1px solid var(--border)', fontSize: 12 }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 8 }}>
                        <span style={{ color: 'var(--text-muted)' }}>Mean Uncertainty:</span>
                        <span style={{ fontWeight: 600, color: 'var(--text-primary)' }}>{uncertData.stats.mean_uncertainty.toFixed(4)}</span>
                      </div>
                      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 8 }}>
                        <span style={{ color: 'var(--text-muted)' }}>Max Uncertainty:</span>
                        <span style={{ fontWeight: 600, color: 'var(--accent-red)' }}>{uncertData.stats.max_uncertainty.toFixed(4)}</span>
                      </div>
                      <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                        <span style={{ color: 'var(--text-muted)' }}>Reliable Change Pixels:</span>
                        <span style={{ fontWeight: 600, color: 'var(--accent-green)' }}>{uncertData.stats.reliable_change_pixels.toLocaleString()}</span>
                      </div>
                    </div>
                  </div>
                </div>

                <button
                  className="btn-primary"
                  onClick={runAnalysis}
                  style={{ width: '100%', marginTop: 20 }}
                >
                  Apply & Recompute Posterior
                </button>
              </div>
            </div>
          )}

          {/* Tab 3: 4-Quad Comparison */}
          {activeTab === 'comparison' && predictData && uncertData && explainData && (
            <div className="glass-card" style={{ padding: 28 }}>
              <h3 style={{ fontSize: 16, fontWeight: 700, color: 'var(--text-primary)', marginBottom: 20, textAlign: 'center' }}>
                Holistic Change Intelligence Matrix
              </h3>

              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 20, justifyContent: 'center' }}>
                <HeatmapCanvas
                  data={predictData.probability_map}
                  colormap="jet"
                  width={240}
                  height={240}
                  title="1. Raw Probability"
                  overlayText="Continuous P(Change)"
                />
                <HeatmapCanvas
                  data={predictData.change_map}
                  colormap="binary"
                  width={240}
                  height={240}
                  title="2. Binary Decision"
                  overlayText={`Threshold: ${predictData.stats.threshold_used}`}
                />
                <HeatmapCanvas
                  data={uncertData.uncertainty_std}
                  colormap="uncertainty"
                  width={240}
                  height={240}
                  title="3. Epistemic Std Dev"
                  overlayText="Uncertainty σ"
                />
                <HeatmapCanvas
                  data={explainData.cam_map}
                  colormap="cam"
                  width={240}
                  height={240}
                  title="4. Grad-CAM Saliency"
                  overlayText="Causal Attribution"
                />
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
