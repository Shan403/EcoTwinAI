'use client';

import React, { useState, useEffect } from 'react';
import type { PredictResult, UncertaintyResult, HotspotResult, Hotspot } from '@/lib/api';
import { api } from '@/lib/api';
import HeatmapCanvas from './HeatmapCanvas';

interface MapExplorerProps {
  selectedSample: number;
  onSampleChange: (idx: number) => void;
}

// OSCD representative metadata for geographical realism
const OSCD_REGIONS = [
  { name: 'Montpellier, France', lat: 43.6108, lon: 3.8767, biome: 'Mediterranean Urban/Forest' },
  { name: 'Rio de Janeiro, Brazil', lat: -22.9068, lon: -43.1729, biome: 'Coastal Atlantic Forest' },
  { name: 'Beirut, Lebanon', lat: 33.8938, lon: 35.5018, biome: 'Levantine Coastal Urban' },
  { name: 'Las Vegas, USA', lat: 36.1699, lon: -115.1398, biome: 'Arid Desert Fringe' },
  { name: 'Chongqing, China', lat: 29.4316, lon: 106.9123, biome: 'Subtropical Mountain Valley' },
  { name: 'Dubai, UAE', lat: 25.2048, lon: 55.2708, biome: 'Hyper-Arid Urban Expansion' },
  { name: 'Milan, Italy', lat: 45.4642, lon: 9.1900, biome: 'Po Valley Agricultural' },
  { name: 'Brasília, Brazil', lat: -15.7975, lon: -47.8919, biome: 'Cerrado Savanna' },
  { name: 'Paris, France', lat: 48.8566, lon: 2.3522, biome: 'Temperate Broadleaf' },
  { name: 'Reno, USA', lat: 39.5296, lon: -119.8138, biome: 'Great Basin Desert' },
];

export default function MapExplorer({ selectedSample, onSampleChange }: MapExplorerProps) {
  const [split, setSplit] = useState('test');
  const [threshold, setThreshold] = useState(0.5);
  const [predictData, setPredictData] = useState<PredictResult | null>(null);
  const [uncertaintyData, setUncertaintyData] = useState<UncertaintyResult | null>(null);
  const [hotspotsData, setHotspotsData] = useState<HotspotResult | null>(null);
  const [selectedHotspot, setSelectedHotspot] = useState<Hotspot | null>(null);
  const [activeLayer, setActiveLayer] = useState<'prob' | 'change' | 'uncertainty' | 'reliable'>('prob');
  const [loading, setLoading] = useState(false);

  const region = OSCD_REGIONS[selectedSample % OSCD_REGIONS.length];

  const fetchAllLayers = async () => {
    setLoading(true);
    try {
      const [pred, uncert, hs] = await Promise.all([
        api.predict(selectedSample, split, threshold),
        api.predictUncertainty(selectedSample, split, 15, 0.1),
        api.hotspots(selectedSample, split, 8),
      ]);
      setPredictData(pred);
      setUncertaintyData(uncert);
      setHotspotsData(hs);
      if (hs.hotspots && hs.hotspots.length > 0) {
        setSelectedHotspot(hs.hotspots[0]);
      } else {
        setSelectedHotspot(null);
      }
    } catch (e) {
      console.error('Failed to load spatial layers:', e);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchAllLayers();
  }, [selectedSample, split]);

  // Re-run threshold change with debounce or on button
  const handleThresholdUpdate = async () => {
    if (!predictData) return;
    try {
      const updated = await api.predict(selectedSample, split, threshold);
      setPredictData(updated);
    } catch (e) {
      console.error(e);
    }
  };

  return (
    <div style={{ padding: '32px 40px', maxWidth: 1400, margin: '0 auto' }}>
      {/* Top Controls Bar */}
      <div className="glass-card" style={{ padding: '20px 28px', marginBottom: 28 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 16 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 16 }}>
            <div>
              <div style={{ fontSize: 11, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: 0.5 }}>
                Location
              </div>
              <div style={{ fontSize: 16, fontWeight: 700, color: 'var(--text-primary)' }}>
                {region.name}
              </div>
              <div style={{ fontSize: 11, color: 'var(--accent-primary)' }}>
                {region.lat.toFixed(4)}°N, {region.lon.toFixed(4)}°E • {region.biome}
              </div>
            </div>

            <div style={{ width: 1, height: 36, background: 'var(--border)' }} />

            <div>
              <div style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 4 }}>DATASET SAMPLE</div>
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
                {OSCD_REGIONS.map((r, i) => (
                  <option key={i} value={i}>Sample #{i}: {r.name}</option>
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
                <option value="test">Test Set (Unseen)</option>
                <option value="val">Validation Set</option>
                <option value="train">Train Set</option>
              </select>
            </div>
          </div>

          {/* Interactive Threshold Slider */}
          <div style={{ display: 'flex', alignItems: 'center', gap: 16 }}>
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: 'var(--text-muted)', marginBottom: 4 }}>
                <span>DECISION THRESHOLD</span>
                <span style={{ color: 'var(--accent-primary)', fontWeight: 700 }}>{threshold.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min="0.1"
                max="0.9"
                step="0.05"
                value={threshold}
                onChange={(e) => setThreshold(parseFloat(e.target.value))}
                onMouseUp={handleThresholdUpdate}
                onTouchEnd={handleThresholdUpdate}
                style={{ width: 140, accentColor: 'var(--accent-primary)' }}
              />
            </div>

            <button
              className="btn-primary"
              onClick={fetchAllLayers}
              disabled={loading}
              style={{ padding: '8px 18px', fontSize: 13 }}
            >
              {loading ? 'Computing…' : '↻ Refresh Layers'}
            </button>
          </div>
        </div>
      </div>

      {/* Main Spatial Visualizer Section */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 340px', gap: 24, marginBottom: 28 }}>
        {/* Layer Viewport */}
        <div className="glass-card" style={{ padding: 24, display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
          {/* Layer Selector Tabs */}
          <div style={{
            display: 'flex',
            gap: 8,
            marginBottom: 20,
            background: 'var(--bg-card)',
            padding: 4,
            borderRadius: 8,
            border: '1px solid var(--border)',
            width: '100%',
            maxWidth: 620,
            justifyContent: 'center',
          }}>
            <button
              className={`btn-secondary ${activeLayer === 'prob' ? 'active' : ''}`}
              onClick={() => setActiveLayer('prob')}
              style={{
                background: activeLayer === 'prob' ? 'var(--accent-primary)' : 'transparent',
                color: activeLayer === 'prob' ? '#000' : 'var(--text-secondary)',
                border: 'none',
                padding: '6px 14px',
                fontSize: 12,
                fontWeight: 600,
              }}
            >
              Probability Heatmap
            </button>
            <button
              className={`btn-secondary ${activeLayer === 'change' ? 'active' : ''}`}
              onClick={() => setActiveLayer('change')}
              style={{
                background: activeLayer === 'change' ? 'var(--accent-primary)' : 'transparent',
                color: activeLayer === 'change' ? '#000' : 'var(--text-secondary)',
                border: 'none',
                padding: '6px 14px',
                fontSize: 12,
                fontWeight: 600,
              }}
            >
              Change Mask
            </button>
            <button
              className={`btn-secondary ${activeLayer === 'uncertainty' ? 'active' : ''}`}
              onClick={() => setActiveLayer('uncertainty')}
              style={{
                background: activeLayer === 'uncertainty' ? 'var(--accent-primary)' : 'transparent',
                color: activeLayer === 'uncertainty' ? '#000' : 'var(--text-secondary)',
                border: 'none',
                padding: '6px 14px',
                fontSize: 12,
                fontWeight: 600,
              }}
            >
              Epistemic Std Dev
            </button>
            <button
              className={`btn-secondary ${activeLayer === 'reliable' ? 'active' : ''}`}
              onClick={() => setActiveLayer('reliable')}
              style={{
                background: activeLayer === 'reliable' ? 'var(--accent-primary)' : 'transparent',
                color: activeLayer === 'reliable' ? '#000' : 'var(--text-secondary)',
                border: 'none',
                padding: '6px 14px',
                fontSize: 12,
                fontWeight: 600,
              }}
            >
              Reliable Change
            </button>
          </div>

          {/* Active Canvas Rendering */}
          <div style={{ position: 'relative', width: '100%', display: 'flex', justifyContent: 'center', minHeight: 380, alignItems: 'center' }}>
            {loading ? (
              <div style={{ textAlign: 'center', color: 'var(--text-muted)' }}>
                <div className="animate-spin" style={{ width: 36, height: 36, border: '3px solid var(--border)', borderTopColor: 'var(--accent-primary)', borderRadius: '50%', margin: '0 auto 12px' }} />
                <span>Running Siamese multi-spectral inference…</span>
              </div>
            ) : predictData && uncertaintyData ? (
              <div>
                {activeLayer === 'prob' && (
                  <HeatmapCanvas
                    data={predictData.probability_map}
                    colormap="jet"
                    width={380}
                    height={380}
                    title="Change Probability Map (P ∈ [0, 1])"
                    overlayText={`Mean P: ${(predictData.stats.mean_probability * 100).toFixed(1)}%`}
                  />
                )}
                {activeLayer === 'change' && (
                  <HeatmapCanvas
                    data={predictData.change_map}
                    colormap="binary"
                    width={380}
                    height={380}
                    title={`Binary Change Detection (τ = ${threshold.toFixed(2)})`}
                    overlayText={`${predictData.stats.change_pct.toFixed(2)}% of footprint`}
                  />
                )}
                {activeLayer === 'uncertainty' && (
                  <HeatmapCanvas
                    data={uncertaintyData.uncertainty_std}
                    colormap="uncertainty"
                    width={380}
                    height={380}
                    title="MC Dropout Epistemic Uncertainty (σ)"
                    overlayText={`N = ${uncertaintyData.n_passes} passes`}
                  />
                )}
                {activeLayer === 'reliable' && (
                  <HeatmapCanvas
                    data={uncertaintyData.reliable_change}
                    colormap="binary"
                    width={380}
                    height={380}
                    title="High-Confidence Reliable Change (P > τ ∧ σ < σ_thresh)"
                    overlayText="Screened for decision reliability"
                  />
                )}
              </div>
            ) : (
              <div style={{ color: 'var(--text-muted)' }}>No spatial data available. Click Refresh Layers.</div>
            )}
          </div>

          {/* Legend and Interpretation */}
          <div style={{ marginTop: 24, width: '100%', maxWidth: 500, padding: 12, background: 'var(--bg-card)', borderRadius: 8, border: '1px solid var(--border)', fontSize: 12 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', color: 'var(--text-muted)', marginBottom: 4 }}>
              <span>Low Probability / Low Uncertainty</span>
              <span>High Probability / Critical Change</span>
            </div>
            <div style={{ height: 8, borderRadius: 4, background: 'linear-gradient(90deg, #1e3a8a, #00d4ff, #eab308, #ef4444)' }} />
          </div>
        </div>

        {/* Spatial Hotspots & Conservation Priority Sidebar */}
        <div className="glass-card" style={{ padding: 24, display: 'flex', flexDirection: 'column' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
            <h3 style={{ fontSize: 16, fontWeight: 700, color: 'var(--text-primary)' }}>
              Hotspot Ranking
            </h3>
            <span className="badge badge-orange">
              {hotspotsData?.n_hotspots || 0} Clusters
            </span>
          </div>

          <p style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 16 }}>
            Ranked by model-derived priority score: Area × Mean Probability ÷ (1 + Uncertainty).
          </p>

          {/* Hotspot List */}
          <div style={{ flex: 1, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: 10, maxHeight: 360 }}>
            {hotspotsData?.hotspots && hotspotsData.hotspots.length > 0 ? (
              hotspotsData.hotspots.map((hs) => (
                <div
                  key={hs.id}
                  onClick={() => setSelectedHotspot(hs)}
                  style={{
                    padding: 12,
                    borderRadius: 8,
                    background: selectedHotspot?.id === hs.id ? 'rgba(0, 212, 255, 0.1)' : 'var(--bg-card)',
                    border: `1px solid ${selectedHotspot?.id === hs.id ? 'var(--accent-primary)' : 'var(--border)'}`,
                    cursor: 'pointer',
                    transition: 'all 0.2s ease',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <span style={{ fontWeight: 700, fontSize: 13, color: 'var(--text-primary)' }}>
                      #{hs.rank} Cluster ({hs.area_pixels} px)
                    </span>
                    <span style={{ fontSize: 12, fontWeight: 700, color: 'var(--accent-orange)' }}>
                      Score: {hs.priority_score.toFixed(1)}
                    </span>
                  </div>

                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: 'var(--text-muted)', marginTop: 4 }}>
                    <span>Area: {hs.area_ha.toFixed(2)} ha</span>
                    <span>Mean P: {(hs.mean_change_probability * 100).toFixed(1)}%</span>
                  </div>
                  <div style={{ fontSize: 10, color: 'var(--accent-green)', marginTop: 2 }}>
                    Uncertainty σ: {hs.mean_uncertainty.toFixed(3)}
                  </div>
                </div>
              ))
            ) : (
              <div style={{ textAlign: 'center', padding: '30px 10px', color: 'var(--text-muted)', fontSize: 12 }}>
                No connected change hotspots detected with area ≥ 8 pixels.
              </div>
            )}
          </div>

          {/* Selected Hotspot Detailed Breakdown */}
          {selectedHotspot && (
            <div style={{
              marginTop: 16,
              padding: 14,
              borderRadius: 8,
              background: 'rgba(10, 15, 30, 0.8)',
              border: '1px solid var(--border-accent)',
              fontSize: 11,
            }}>
              <div style={{ fontWeight: 700, color: 'var(--accent-primary)', marginBottom: 6 }}>
                Hotspot #{selectedHotspot.rank} Spatial Bounding Box
              </div>
              <div style={{ color: 'var(--text-secondary)', display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 4 }}>
                <div>Row: [{selectedHotspot.bbox.row_min}, {selectedHotspot.bbox.row_max}]</div>
                <div>Col: [{selectedHotspot.bbox.col_min}, {selectedHotspot.bbox.col_max}]</div>
                <div>Centroid: ({selectedHotspot.centroid.row.toFixed(1)}, {selectedHotspot.centroid.col.toFixed(1)})</div>
                <div>Max Prob: {(selectedHotspot.max_change_probability * 100).toFixed(1)}%</div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
