'use client';

import React, { useRef, useEffect, useState } from 'react';
import type { UploadPredictResult, Hotspot, UploadScenarioResult } from '@/lib/api';
import { api } from '@/lib/api';
import HeatmapCanvas from './HeatmapCanvas';
import GeoLeafletMap from './GeoLeafletMap';

interface ResultsPageProps {
  result: UploadPredictResult;
  beforeFiles: File[];
  afterFiles: File[];
  onNewAnalysis: () => void;
}

type LayerKey = 'change' | 'probability' | 'uncertainty' | 'reliable' | 'explanation';

const LAYER_LABELS: Record<LayerKey, string> = {
  change: 'Change Map',
  probability: 'Probability',
  uncertainty: 'Uncertainty',
  reliable: 'Reliable Change',
  explanation: 'Grad-CAM',
};

const LAYER_COLORMAPS: Record<LayerKey, 'jet' | 'viridis' | 'plasma' | 'binary' | 'uncertainty' | 'cam' | 'diff'> = {
  change: 'binary',
  probability: 'jet',
  uncertainty: 'uncertainty',
  reliable: 'binary',
  explanation: 'cam',
};

function StatCard({ value, label, color = '#00d4ff', unit = '' }: {
  value: string | number;
  label: string;
  color?: string;
  unit?: string;
}) {
  return (
    <div style={{
      background: 'rgba(13,22,48,0.7)',
      border: '1px solid rgba(255,255,255,0.08)',
      borderRadius: 12,
      padding: '16px 20px',
    }}>
      <div style={{ fontSize: '1.6rem', fontWeight: 800, color, lineHeight: 1 }}>
        {value}{unit}
      </div>
      <div style={{ fontSize: 11, color: '#64748b', marginTop: 6, fontWeight: 600, letterSpacing: 0.5, textTransform: 'uppercase' }}>
        {label}
      </div>
    </div>
  );
}

function RgbCanvas({ data, title, width = 140, height = 140 }: {
  data: number[][][];
  title: string;
  width?: number;
  height?: number;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    if (!canvasRef.current || !data || data.length === 0) return;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const h = data.length;
    const w = data[0]?.length ?? 0;
    if (h === 0 || w === 0) return;

    canvas.width = w;
    canvas.height = h;
    const imgData = ctx.createImageData(w, h);

    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) {
        const pixel = data[r][c];
        const idx = (r * w + c) * 4;
        imgData.data[idx] = pixel[0] ?? 0;
        imgData.data[idx + 1] = pixel[1] ?? 0;
        imgData.data[idx + 2] = pixel[2] ?? 0;
        imgData.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(imgData, 0, 0);
  }, [data]);

  return (
    <div style={{ textAlign: 'center' }}>
      <div style={{ fontSize: 11, color: '#94a3b8', fontWeight: 600, marginBottom: 6 }}>
        {title}
      </div>
      <canvas
        ref={canvasRef}
        style={{ width, height, borderRadius: 8, imageRendering: 'pixelated', display: 'block', margin: '0 auto', border: '1px solid rgba(255,255,255,0.1)' }}
      />
    </div>
  );
}

export default function ResultsPage({ result, beforeFiles, afterFiles, onNewAnalysis }: ResultsPageProps) {
  const [activeLayer, setActiveLayer] = useState<LayerKey>('change');
  const [viewMode, setViewMode] = useState<'geo' | 'pixel'>(result.leaflet_bounds ? 'geo' : 'pixel');
  const [previewColorMode, setPreviewColorMode] = useState<'tc' | 'fc'>('tc');
  const [selectedHotspot, setSelectedHotspot] = useState<Hotspot | null>(null);

  const [scenarioResult, setScenarioResult] = useState<UploadScenarioResult | null>(null);
  const [scenarioLoading, setScenarioLoading] = useState(false);
  const [scenarioPressure, setScenarioPressure] = useState(100);
  const [scenarioType, setScenarioType] = useState('spectral_shift');
  const [showScenario, setShowScenario] = useState(false);
  const [showSummary, setShowSummary] = useState(false);

  const stats = result.stats;

  const getLayerData = (layer: LayerKey): number[][] => {
    switch (layer) {
      case 'change': return result.change_map;
      case 'probability': return result.probability_map;
      case 'uncertainty': return result.uncertainty_std;
      case 'reliable': return result.reliable_change;
      case 'explanation': return result.cam_map;
    }
  };

  // Convert current layer data to a PNG data URL for Leaflet imageOverlay
  const [layerDataUrl, setLayerDataUrl] = useState<string | null>(null);

  useEffect(() => {
    const data = getLayerData(activeLayer);
    if (!data || data.length === 0) return;

    const canvas = document.createElement('canvas');
    const h = data.length;
    const w = data[0].length;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const imgData = ctx.createImageData(w, h);
    const colormap = LAYER_COLORMAPS[activeLayer];

    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) {
        const val = data[r][c];
        const idx = (r * w + c) * 4;

        if (colormap === 'binary') {
          if (val > 0.5) {
            imgData.data[idx] = 239;     // Red
            imgData.data[idx + 1] = 68;
            imgData.data[idx + 2] = 68;
            imgData.data[idx + 3] = 220; // Opacity
          } else {
            imgData.data[idx + 3] = 0;   // Transparent for no change
          }
        } else if (colormap === 'jet' || colormap === 'uncertainty' || colormap === 'cam') {
          // Heatmap RGBA
          const normVal = Math.max(0, Math.min(1, val));
          if (normVal > 0.08) {
            // Jet-like color
            const fourVal = 4 * normVal;
            const red = Math.max(0, Math.min(255, Math.floor(255 * (1.5 - Math.abs(fourVal - 3)))));
            const green = Math.max(0, Math.min(255, Math.floor(255 * (1.5 - Math.abs(fourVal - 2)))));
            const blue = Math.max(0, Math.min(255, Math.floor(255 * (1.5 - Math.abs(fourVal - 1)))));
            imgData.data[idx] = red;
            imgData.data[idx + 1] = green;
            imgData.data[idx + 2] = blue;
            imgData.data[idx + 3] = Math.floor(normVal * 220);
          } else {
            imgData.data[idx + 3] = 0;
          }
        }
      }
    }
    ctx.putImageData(imgData, 0, 0);
    setLayerDataUrl(canvas.toDataURL('image/png'));
  }, [activeLayer, result]);

  const runScenario = async () => {
    setScenarioLoading(true);
    try {
      const res = await api.uploadScenario(beforeFiles, afterFiles, scenarioType, scenarioPressure);
      setScenarioResult(res);
    } catch (e) {
      console.error('Scenario failed:', e);
    } finally {
      setScenarioLoading(false);
    }
  };

  const downloadExport = (type: string) => {
    const url = api.getExportUrl(result.session_id, type);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${type}.png`;
    a.click();
  };

  const downloadGeoTiff = (type: string) => {
    const url = api.getExportGeoTiffUrl(result.session_id, type);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${type}.tif`;
    a.click();
  };

  const beforePreview = previewColorMode === 'tc' ? result.before_rgb : (result.before_nir || result.before_rgb);
  const afterPreview = previewColorMode === 'tc' ? result.after_rgb : (result.after_nir || result.after_rgb);

  return (
    <div style={{ padding: '28px 36px', maxWidth: 1400, margin: '0 auto' }}>

      {/* Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 24, flexWrap: 'wrap', gap: 12 }}>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8 }}>
            <span style={{
              padding: '3px 10px', borderRadius: 20, fontSize: 10, fontWeight: 700,
              textTransform: 'uppercase', letterSpacing: 0.5,
              background: 'rgba(16,185,129,0.15)', color: '#10b981', border: '1px solid rgba(16,185,129,0.3)',
            }}>
              ANALYSIS COMPLETE
            </span>
            {result.spatial_alignment && (
              <span style={{
                padding: '3px 10px', borderRadius: 20, fontSize: 10, fontWeight: 700,
                textTransform: 'uppercase', letterSpacing: 0.5,
                background: result.spatial_alignment === 'verified' ? 'rgba(0,212,255,0.15)' : 'rgba(245,158,11,0.15)',
                color: result.spatial_alignment === 'verified' ? '#00d4ff' : '#f59e0b',
                border: `1px solid ${result.spatial_alignment === 'verified' ? 'rgba(0,212,255,0.3)' : 'rgba(245,158,11,0.3)'}`,
              }}>
                {result.spatial_alignment === 'verified' ? 'CRS ALIGNED' : 'SPATIAL CHECKED'}
              </span>
            )}
          </div>
          <h1 style={{ fontSize: '1.6rem', fontWeight: 800, color: '#f0f4ff', marginBottom: 4 }}>
            Change Detection Results
          </h1>
          <p style={{ fontSize: 13, color: '#64748b' }}>
            {beforeFiles.length} before bands → {afterFiles.length} after bands · {stats.image_height}×{stats.image_width} pixels
          </p>
        </div>

        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <button
            onClick={() => setShowSummary(!showSummary)}
            style={{
              padding: '8px 16px', background: 'rgba(255,255,255,0.05)', border: '1px solid rgba(255,255,255,0.1)',
              borderRadius: 8, color: '#94a3b8', fontSize: 12, fontWeight: 600, cursor: 'pointer',
            }}
          >
            {showSummary ? 'Hide' : 'Show'} Metadata Summary
          </button>
          <button
            onClick={onNewAnalysis}
            style={{
              padding: '8px 16px',
              background: 'linear-gradient(135deg, #00d4ff, #7c3aed)',
              border: 'none', borderRadius: 8, color: '#fff', fontSize: 12, fontWeight: 700, cursor: 'pointer',
            }}
          >
            ＋ New Analysis
          </button>
        </div>
      </div>

      {/* Stats strip */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))', gap: 12, marginBottom: 24 }}>
        <StatCard value={`${stats.change_pct.toFixed(1)}`} unit="%" label="Predicted Change" color="#00d4ff" />
        <StatCard value={stats.changed_pixels.toLocaleString()} label="Changed Pixels" color="#7c3aed" />
        <StatCard value={`${(stats.mean_uncertainty * 100).toFixed(1)}`} unit="%" label="Mean Uncertainty" color="#f59e0b" />
        <StatCard value={`${stats.reliable_change_pct.toFixed(1)}`} unit="%" label="Reliable Change" color="#10b981" />
        <StatCard value={stats.n_hotspots} label="Detected Hotspots" color="#ef4444" />
        <StatCard value={`${(stats.mean_probability * 100).toFixed(1)}`} unit="%" label="Mean Probability" color="#60a5fa" />
      </div>

      {/* Analysis summary (expandable) */}
      {showSummary && (
        <div style={{
          marginBottom: 24,
          background: 'rgba(13,22,48,0.7)',
          border: '1px solid rgba(255,255,255,0.08)',
          borderRadius: 12,
          padding: 20,
        }}>
          <div style={{ fontSize: 13, fontWeight: 700, color: '#f0f4ff', marginBottom: 12 }}>Spatial Metadata & Pipeline Parameters</div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 12, fontSize: 12 }}>
            <div><span style={{ color: '#64748b' }}>Before Files: </span><span style={{ color: '#f0f4ff' }}>{beforeFiles.map(f => f.name).join(', ')}</span></div>
            <div><span style={{ color: '#64748b' }}>After Files: </span><span style={{ color: '#f0f4ff' }}>{afterFiles.map(f => f.name).join(', ')}</span></div>
            <div><span style={{ color: '#64748b' }}>Grid Dimensions: </span><span style={{ color: '#f0f4ff' }}>{stats.image_height}×{stats.image_width} px</span></div>
            <div><span style={{ color: '#64748b' }}>Bands Stacked: </span><span style={{ color: '#f0f4ff' }}>{result.bands_used.join(', ')}</span></div>
            <div><span style={{ color: '#64748b' }}>CRS: </span><span style={{ color: '#f0f4ff' }}>{(result.before_meta?.crs as string) ?? 'Not available'}</span></div>
            <div><span style={{ color: '#64748b' }}>Decision Threshold: </span><span style={{ color: '#f0f4ff' }}>{result.threshold.toFixed(3)}</span></div>
            <div><span style={{ color: '#64748b' }}>MC Uncertainty Passes: </span><span style={{ color: '#f0f4ff' }}>{stats.n_mc_passes}</span></div>
            <div><span style={{ color: '#64748b' }}>Spatial Alignment: </span><span style={{ color: '#10b981' }}>{result.spatial_alignment_message || 'Verified'}</span></div>
          </div>
        </div>
      )}

      {/* Main visualization grid */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 340px', gap: 24, marginBottom: 24 }}>

        {/* Left: Map / Visualizer Area */}
        <div style={{
          background: 'rgba(13,22,48,0.7)',
          border: '1px solid rgba(255,255,255,0.08)',
          borderRadius: 16,
          padding: 20,
        }}>
          {/* Controls Bar: Layers + Mode Toggle */}
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 16, flexWrap: 'wrap', gap: 10 }}>
            {/* Layer buttons */}
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              {(Object.keys(LAYER_LABELS) as LayerKey[]).map(layer => (
                <button
                  key={layer}
                  id={`layer-${layer}`}
                  onClick={() => setActiveLayer(layer)}
                  style={{
                    padding: '6px 12px',
                    background: activeLayer === layer ? 'rgba(0,212,255,0.15)' : 'rgba(255,255,255,0.04)',
                    border: `1px solid ${activeLayer === layer ? 'rgba(0,212,255,0.4)' : 'rgba(255,255,255,0.08)'}`,
                    borderRadius: 6,
                    color: activeLayer === layer ? '#00d4ff' : '#64748b',
                    fontSize: 12,
                    fontWeight: activeLayer === layer ? 700 : 500,
                    cursor: 'pointer',
                    transition: 'all 0.2s',
                  }}
                >
                  {LAYER_LABELS[layer]}
                </button>
              ))}
            </div>

            {/* View Mode Switcher: GIS Map vs Pixel Canvas */}
            <div style={{ display: 'flex', gap: 4, background: 'rgba(255,255,255,0.05)', padding: 3, borderRadius: 8 }}>
              <button
                onClick={() => setViewMode('geo')}
                disabled={!result.leaflet_bounds}
                style={{
                  padding: '5px 10px',
                  borderRadius: 6,
                  border: 'none',
                  background: viewMode === 'geo' ? 'linear-gradient(135deg, rgba(0,212,255,0.25), rgba(124,58,237,0.25))' : 'transparent',
                  color: viewMode === 'geo' ? '#00d4ff' : result.leaflet_bounds ? '#94a3b8' : '#475569',
                  fontSize: 11,
                  fontWeight: 700,
                  cursor: result.leaflet_bounds ? 'pointer' : 'not-allowed',
                }}
                title={result.leaflet_bounds ? 'Interactive GIS Map' : 'CRS coordinates not available'}
              >
                🗺 GIS Map
              </button>
              <button
                onClick={() => setViewMode('pixel')}
                style={{
                  padding: '5px 10px',
                  borderRadius: 6,
                  border: 'none',
                  background: viewMode === 'pixel' ? 'rgba(255,255,255,0.1)' : 'transparent',
                  color: viewMode === 'pixel' ? '#f0f4ff' : '#94a3b8',
                  fontSize: 11,
                  fontWeight: 700,
                  cursor: 'pointer',
                }}
              >
                ⬡ Pixel Canvas
              </button>
            </div>
          </div>

          {/* Map Display: either Leaflet GIS Map or HeatmapCanvas */}
          {viewMode === 'geo' && result.leaflet_bounds ? (
            <GeoLeafletMap
              bounds={result.leaflet_bounds}
              imageSrc={layerDataUrl}
              crs={result.before_meta?.crs as string}
              hotspots={result.hotspots}
              selectedHotspot={selectedHotspot}
              onSelectHotspot={setSelectedHotspot}
              title={`${LAYER_LABELS[activeLayer]} on Satellite Imagery`}
              height={460}
            />
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
              <HeatmapCanvas
                data={getLayerData(activeLayer)}
                colormap={LAYER_COLORMAPS[activeLayer]}
                width={560}
                height={440}
                title={LAYER_LABELS[activeLayer]}
                overlayText=""
              />
              {!result.leaflet_bounds && (
                <div style={{ fontSize: 11, color: '#f59e0b', marginTop: 8 }}>
                  ⚠ Geographic coordinate metadata was not found. Displaying in pixel coordinate space.
                </div>
              )}
            </div>
          )}

          {/* Legend and Caveats */}
          <div style={{ marginTop: 14, display: 'flex', justifyContent: 'center', gap: 20, fontSize: 11 }}>
            {activeLayer === 'change' && (
              <>
                <span style={{ color: '#10b981' }}>■ No Change</span>
                <span style={{ color: '#ef4444' }}>■ Change Detected (≥ {result.threshold.toFixed(2)})</span>
              </>
            )}
            {activeLayer === 'reliable' && (
              <>
                <span style={{ color: '#10b981' }}>■ Confirmed No Change</span>
                <span style={{ color: '#ef4444' }}>■ High Confidence Change</span>
                <span style={{ color: '#f59e0b' }}>■ Model Uncertain (MC Dropout)</span>
              </>
            )}
            {activeLayer === 'uncertainty' && (
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <span style={{ color: '#10b981' }}>Low Std</span>
                <div style={{ width: 100, height: 6, borderRadius: 3, background: 'linear-gradient(90deg, #10b981, #f59e0b, #ef4444)' }} />
                <span style={{ color: '#ef4444' }}>High Uncertainty</span>
              </div>
            )}
            {activeLayer === 'explanation' && (
              <div style={{ color: '#64748b' }}>
                {result.caveat_gradcam}
              </div>
            )}
          </div>
        </div>

        {/* Right Sidebar: Previews, Downloads, Hotspots */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>

          {/* Before/After Visual Previews */}
          <div style={{
            background: 'rgba(13,22,48,0.7)',
            border: '1px solid rgba(255,255,255,0.08)',
            borderRadius: 14,
            padding: 16,
          }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
              <div style={{ fontSize: 11, fontWeight: 700, letterSpacing: 1, color: '#64748b', textTransform: 'uppercase' }}>
                Reflectance Previews
              </div>
              <div style={{ display: 'flex', gap: 4 }}>
                <button
                  onClick={() => setPreviewColorMode('tc')}
                  style={{
                    padding: '2px 8px', fontSize: 10, fontWeight: 700, borderRadius: 4,
                    background: previewColorMode === 'tc' ? 'rgba(0,212,255,0.2)' : 'transparent',
                    border: `1px solid ${previewColorMode === 'tc' ? '#00d4ff' : 'rgba(255,255,255,0.1)'}`,
                    color: previewColorMode === 'tc' ? '#00d4ff' : '#64748b',
                    cursor: 'pointer',
                  }}
                >
                  True Color
                </button>
                <button
                  onClick={() => setPreviewColorMode('fc')}
                  style={{
                    padding: '2px 8px', fontSize: 10, fontWeight: 700, borderRadius: 4,
                    background: previewColorMode === 'fc' ? 'rgba(192,132,252,0.2)' : 'transparent',
                    border: `1px solid ${previewColorMode === 'fc' ? '#c084fc' : 'rgba(255,255,255,0.1)'}`,
                    color: previewColorMode === 'fc' ? '#c084fc' : '#64748b',
                    cursor: 'pointer',
                  }}
                >
                  NIR False Color
                </button>
              </div>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
              <RgbCanvas data={beforePreview} title="Before" width={135} height={135} />
              <RgbCanvas data={afterPreview} title="After" width={135} height={135} />
            </div>
            <div style={{ fontSize: 10, color: '#64748b', marginTop: 8, textAlign: 'center' }}>
              {previewColorMode === 'tc' ? 'RGB: B04 (Red), B03 (Green), B02 (Blue)' : 'False Color: B08 (NIR), B04 (Red), B03 (Green)'}
            </div>
          </div>

          {/* Export GIS & Image Products */}
          <div style={{
            background: 'rgba(13,22,48,0.7)',
            border: '1px solid rgba(255,255,255,0.08)',
            borderRadius: 14,
            padding: 16,
          }}>
            <div style={{ fontSize: 11, fontWeight: 700, letterSpacing: 1, color: '#64748b', textTransform: 'uppercase', marginBottom: 10 }}>
              Export Formats
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              <button
                id="download-geotiff-btn"
                onClick={() => downloadGeoTiff(activeLayer === 'probability' ? 'probability_map' : 'change_map')}
                style={{
                  padding: '8px 12px',
                  background: 'linear-gradient(135deg, rgba(0,212,255,0.15), rgba(16,185,129,0.15))',
                  border: '1px solid rgba(0,212,255,0.35)',
                  borderRadius: 6,
                  color: '#00d4ff',
                  fontSize: 12,
                  fontWeight: 700,
                  cursor: 'pointer',
                  textAlign: 'left',
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                }}
              >
                <span>🌍 Download GeoTIFF (.tif)</span>
                <span style={{ fontSize: 10, color: '#10b981' }}>QGIS Ready</span>
              </button>

              <button
                id="download-png-btn"
                onClick={() => downloadExport(activeLayer === 'probability' ? 'probability_map' : 'change_map')}
                style={{
                  padding: '8px 12px',
                  background: 'rgba(255,255,255,0.04)',
                  border: '1px solid rgba(255,255,255,0.1)',
                  borderRadius: 6,
                  color: '#f0f4ff',
                  fontSize: 12,
                  fontWeight: 600,
                  cursor: 'pointer',
                  textAlign: 'left',
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                }}
              >
                <span>🖼 Download PNG Map</span>
                <span style={{ fontSize: 10, color: '#94a3b8' }}>Image</span>
              </button>
            </div>
          </div>

          {/* Detected Hotspots List */}
          <div style={{
            background: 'rgba(13,22,48,0.7)',
            border: '1px solid rgba(255,255,255,0.08)',
            borderRadius: 14,
            padding: 16,
            flex: 1,
            maxHeight: 280,
            overflowY: 'auto',
          }}>
            <div style={{ fontSize: 11, fontWeight: 700, letterSpacing: 1, color: '#64748b', textTransform: 'uppercase', marginBottom: 10 }}>
              Priority Hotspots ({result.hotspots.length})
            </div>
            {result.hotspots.length === 0 ? (
              <div style={{ fontSize: 12, color: '#64748b' }}>No hotspots above area threshold.</div>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                {result.hotspots.slice(0, 10).map(hs => (
                  <div
                    key={hs.id}
                    onClick={() => setSelectedHotspot(hs)}
                    style={{
                      padding: '8px 10px',
                      borderRadius: 6,
                      background: selectedHotspot?.id === hs.id ? 'rgba(0,212,255,0.15)' : 'rgba(255,255,255,0.03)',
                      border: `1px solid ${selectedHotspot?.id === hs.id ? 'rgba(0,212,255,0.4)' : 'rgba(255,255,255,0.05)'}`,
                      cursor: 'pointer',
                      fontSize: 11,
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontWeight: 600, color: '#f0f4ff' }}>
                      <span>#{hs.rank} Hotspot</span>
                      <span style={{ color: '#ef4444' }}>{(hs.mean_change_probability * 100).toFixed(1)}% prob</span>
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'space-between', color: '#64748b', fontSize: 10, marginTop: 2 }}>
                      <span>Area: {hs.area_m2 ? `${hs.area_m2.toLocaleString()} m²` : `${hs.area_pixels} px`}</span>
                      <span>Score: {hs.priority_score.toFixed(1)}</span>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Scenario Lab Integration */}
      <div style={{
        background: 'rgba(13,22,48,0.7)',
        border: '1px solid rgba(255,255,255,0.08)',
        borderRadius: 16,
        padding: 24,
      }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
          <div>
            <h2 style={{ fontSize: '1.2rem', fontWeight: 800, color: '#f0f4ff', marginBottom: 4 }}>
              ⚗ Scenario Sensitivity Lab
            </h2>
            <div style={{ fontSize: 12, color: '#64748b' }}>
              Simulate environmental stresses on these uploaded Sentinel-2 images to test model sensitivity.
            </div>
          </div>
        </div>

        <div style={{ display: 'flex', gap: 16, alignItems: 'flex-end', flexWrap: 'wrap', marginBottom: 16 }}>
          <div>
            <div style={{ fontSize: 11, color: '#64748b', marginBottom: 6, fontWeight: 600 }}>SCENARIO TYPE</div>
            <select
              value={scenarioType}
              onChange={(e) => setScenarioType(e.target.value)}
              style={{
                background: 'rgba(13,22,48,0.8)',
                color: '#f0f4ff',
                border: '1px solid rgba(255,255,255,0.12)',
                borderRadius: 6,
                padding: '8px 12px',
                fontSize: 13,
              }}
            >
              <option value="spectral_shift">Vegetation Loss (NIR Depletion)</option>
              <option value="band_scale">Urban Impervious Surface Shift</option>
              <option value="pre_post_blend">Drought & Moisture Stress</option>
              <option value="noise_injection">Atmospheric / Cirrus Haze</option>
            </select>
          </div>

          <div style={{ flex: 1, minWidth: 200 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: '#64748b', marginBottom: 6 }}>
              <span style={{ fontWeight: 600 }}>PRESSURE / INTENSITY</span>
              <span style={{ color: '#00d4ff', fontWeight: 700 }}>{scenarioPressure}%</span>
            </div>
            <input
              type="range"
              min={0}
              max={200}
              step={10}
              value={scenarioPressure}
              onChange={(e) => setScenarioPressure(Number(e.target.value))}
              style={{ width: '100%', accentColor: '#00d4ff' }}
            />
          </div>

          <button
            id="run-scenario-btn"
            onClick={runScenario}
            disabled={scenarioLoading}
            style={{
              padding: '9px 20px',
              background: 'rgba(0,212,255,0.1)',
              border: '1px solid rgba(0,212,255,0.3)',
              borderRadius: 8,
              color: '#00d4ff',
              fontSize: 13,
              fontWeight: 700,
              cursor: scenarioLoading ? 'not-allowed' : 'pointer',
              opacity: scenarioLoading ? 0.6 : 1,
            }}
          >
            {scenarioLoading ? 'Running…' : 'Run Scenario'}
          </button>
        </div>

        {scenarioResult && (
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 20, marginTop: 16 }}>
            <div>
              <HeatmapCanvas
                data={scenarioResult.diff_map}
                colormap="jet"
                width={360}
                height={260}
                title="Prediction Difference (Scenario − Baseline)"
                overlayText={`Δ: ${scenarioResult.delta_change_pct >= 0 ? '+' : ''}${scenarioResult.delta_change_pct.toFixed(1)}%`}
              />
            </div>
            <div style={{ fontSize: 12, display: 'flex', flexDirection: 'column', gap: 8 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                <span style={{ color: '#64748b' }}>Baseline change:</span>
                <span style={{ color: '#f0f4ff' }}>{scenarioResult.baseline_change_pct.toFixed(2)}%</span>
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                <span style={{ color: '#64748b' }}>Scenario change:</span>
                <span style={{ color: '#f0f4ff' }}>{scenarioResult.scenario_change_pct.toFixed(2)}%</span>
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                <span style={{ color: '#64748b' }}>Delta:</span>
                <span style={{ color: scenarioResult.delta_change_pct > 0 ? '#ef4444' : '#10b981', fontWeight: 700 }}>
                  {scenarioResult.delta_change_pct >= 0 ? '+' : ''}{scenarioResult.delta_change_pct.toFixed(2)}%
                </span>
              </div>
              <div style={{ marginTop: 8, fontSize: 11, color: '#64748b', lineHeight: 1.5 }}>
                {scenarioResult.disclaimer}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
