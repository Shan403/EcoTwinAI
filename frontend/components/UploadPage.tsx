'use client';

import React, { useState, useCallback, useRef, useEffect } from 'react';
import { api } from '@/lib/api';
import type { ValidationResult, UploadPredictResult } from '@/lib/api';
import DataQualityPanel from './DataQualityPanel';
import ProgressIndicator, { ProgressStep } from './ProgressIndicator';

interface UploadPageProps {
  onResults: (result: UploadPredictResult, beforeFiles: File[], afterFiles: File[]) => void;
}

type WorkflowStep = 'upload' | 'validate' | 'analyze' | 'done';

const S2_BANDS = ['B01', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B8A', 'B09', 'B10', 'B11', 'B12'];
const REQUIRED_BANDS = ['B02', 'B03', 'B04', 'B08'];

const BAND_META: Record<string, { label: string; color: string; desc: string }> = {
  B02: { label: 'B02 · Blue', color: '#38bdf8', desc: '10m Blue band' },
  B03: { label: 'B03 · Green', color: '#4ade80', desc: '10m Green band' },
  B04: { label: 'B04 · Red', color: '#f87171', desc: '10m Red band' },
  B08: { label: 'B08 · NIR', color: '#c084fc', desc: '10m Near-Infrared band' },
};

function detectBandFromFilename(filename: string): string | null {
  const stem = filename.split('.')[0].toUpperCase();
  for (const b of S2_BANDS) {
    const regex = new RegExp(`(?:^|[^A-Z0-9])${b}(?:[^A-Z0-9]|$)`, 'i');
    if (regex.test(stem)) return b.toUpperCase();
  }
  return null;
}

interface MultiTiffDropZoneProps {
  label: string;
  files: File[];
  onAddFiles: (newFiles: File[]) => void;
  onRemoveFile: (index: number) => void;
  onClear: () => void;
  id: string;
}

function MultiTiffDropZone({ label, files, onAddFiles, onRemoveFile, onClear, id }: MultiTiffDropZoneProps) {
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
    if (e.dataTransfer.files?.length > 0) {
      onAddFiles(Array.from(e.dataTransfer.files));
    }
  }, [onAddFiles]);

  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setDragging(true);
  }, []);

  const handleDragLeave = useCallback(() => setDragging(false), []);

  const handleChange = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files?.length) {
      onAddFiles(Array.from(e.target.files));
      e.target.value = '';
    }
  }, [onAddFiles]);

  // Detected bands map
  const detectedBands: Record<string, File> = {};
  const extraFiles: File[] = [];

  for (const f of files) {
    const b = detectBandFromFilename(f.name);
    if (b && REQUIRED_BANDS.includes(b) && !detectedBands[b]) {
      detectedBands[b] = f;
    } else {
      extraFiles.push(f);
    }
  }

  const detectedCount = REQUIRED_BANDS.filter(b => detectedBands[b]).length;
  const missingBands = REQUIRED_BANDS.filter(b => !detectedBands[b]);

  return (
    <div style={{
      background: 'rgba(13,22,48,0.7)',
      border: '1px solid rgba(255,255,255,0.08)',
      borderRadius: 14,
      padding: 20,
    }}>
      {/* Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
        <div>
          <div style={{ fontSize: 11, fontWeight: 700, letterSpacing: 1.5, color: '#64748b', textTransform: 'uppercase' }}>
            {label}
          </div>
          <div style={{ fontSize: 13, color: '#f0f4ff', fontWeight: 600, marginTop: 2 }}>
            Sentinel-2 Band Files ({files.length} selected)
          </div>
        </div>
        {files.length > 0 && (
          <button
            onClick={onClear}
            style={{
              background: 'none',
              border: 'none',
              color: '#ef4444',
              fontSize: 11,
              fontWeight: 600,
              cursor: 'pointer',
              padding: '2px 6px',
            }}
          >
            Clear All
          </button>
        )}
      </div>

      {/* Required Bands Status Bar */}
      <div style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(4, 1fr)',
        gap: 6,
        marginBottom: 14,
      }}>
        {REQUIRED_BANDS.map(b => {
          const present = !!detectedBands[b];
          const info = BAND_META[b];
          return (
            <div
              key={b}
              style={{
                padding: '8px 10px',
                borderRadius: 8,
                background: present ? 'rgba(16,185,129,0.12)' : 'rgba(255,255,255,0.03)',
                border: `1px solid ${present ? 'rgba(16,185,129,0.4)' : 'rgba(255,255,255,0.08)'}`,
                display: 'flex',
                alignItems: 'center',
                gap: 6,
                transition: 'all 0.2s',
              }}
            >
              <span style={{
                width: 14,
                height: 14,
                borderRadius: '50%',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                fontSize: 10,
                fontWeight: 800,
                background: present ? '#10b981' : 'rgba(255,255,255,0.1)',
                color: present ? '#fff' : '#64748b',
                flexShrink: 0,
              }}>
                {present ? '✓' : '·'}
              </span>
              <div style={{ overflow: 'hidden' }}>
                <div style={{ fontSize: 11, fontWeight: 700, color: present ? '#10b981' : '#94a3b8' }}>
                  {b}
                </div>
                <div style={{ fontSize: 9, color: present ? '#6ee7b7' : '#64748b', textOverflow: 'ellipsis', whiteSpace: 'nowrap', overflow: 'hidden' }}>
                  {info.label.split(' · ')[1]}
                </div>
              </div>
            </div>
          );
        })}
      </div>

      {/* Missing Bands Warning */}
      {files.length > 0 && missingBands.length > 0 && (
        <div style={{
          marginBottom: 14,
          padding: '8px 12px',
          background: 'rgba(245,158,11,0.08)',
          border: '1px solid rgba(245,158,11,0.25)',
          borderRadius: 8,
          fontSize: 11,
          color: '#f59e0b',
          display: 'flex',
          alignItems: 'center',
          gap: 6,
        }}>
          <span>⚠</span>
          <span>Missing required band{missingBands.length > 1 ? 's' : ''}: <strong>{missingBands.join(', ')}</strong></span>
        </div>
      )}

      {/* Drop Zone Box */}
      <div
        onClick={() => inputRef.current?.click()}
        onDrop={handleDrop}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        style={{
          border: `2px dashed ${dragging ? '#00d4ff' : detectedCount === 4 ? 'rgba(16,185,129,0.4)' : 'rgba(255,255,255,0.12)'}`,
          borderRadius: 10,
          padding: files.length === 0 ? '24px 16px' : '14px 16px',
          textAlign: 'center',
          cursor: 'pointer',
          background: dragging
            ? 'rgba(0,212,255,0.06)'
            : detectedCount === 4
            ? 'rgba(16,185,129,0.04)'
            : 'rgba(10,15,30,0.5)',
          transition: 'all 0.2s ease',
          marginBottom: files.length > 0 ? 12 : 0,
        }}
        role="button"
        tabIndex={0}
        aria-label={`Upload ${label}`}
        onKeyDown={(e) => e.key === 'Enter' && inputRef.current?.click()}
        id={id}
      >
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 12 }}>
          <span style={{ fontSize: 22 }}>🛰</span>
          <div style={{ textAlign: 'left' }}>
            <div style={{
              display: 'inline-block',
              padding: '6px 14px',
              background: 'linear-gradient(135deg, rgba(0,212,255,0.15), rgba(124,58,237,0.15))',
              border: '1px solid rgba(0,212,255,0.4)',
              borderRadius: 6,
              fontSize: 12,
              color: '#00d4ff',
              fontWeight: 700,
            }}>
              Select TIFF Files
            </div>
            <span style={{ fontSize: 11, color: '#64748b', marginLeft: 10 }}>
              or drop multiple files (B02.tif, B03.tif, B04.tif, B08.tif)
            </span>
          </div>
        </div>
        <input
          ref={inputRef}
          type="file"
          accept=".tif,.tiff"
          multiple
          onChange={handleChange}
          style={{ display: 'none' }}
          aria-hidden
        />
      </div>

      {/* Selected Files List */}
      {files.length > 0 && (
        <div style={{
          display: 'flex',
          flexDirection: 'column',
          gap: 4,
          maxHeight: 180,
          overflowY: 'auto',
          marginTop: 8,
          paddingRight: 4,
        }}>
          {files.map((f, idx) => {
            const detected = detectBandFromFilename(f.name);
            const isReq = detected && REQUIRED_BANDS.includes(detected);
            return (
              <div
                key={`${f.name}-${idx}`}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  padding: '5px 10px',
                  borderRadius: 6,
                  background: 'rgba(255,255,255,0.03)',
                  border: '1px solid rgba(255,255,255,0.05)',
                  fontSize: 11,
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, overflow: 'hidden' }}>
                  <span style={{
                    padding: '2px 6px',
                    borderRadius: 4,
                    fontSize: 10,
                    fontWeight: 800,
                    background: isReq ? 'rgba(0,212,255,0.2)' : 'rgba(255,255,255,0.08)',
                    color: isReq ? '#00d4ff' : '#94a3b8',
                    border: `1px solid ${isReq ? 'rgba(0,212,255,0.4)' : 'rgba(255,255,255,0.1)'}`,
                  }}>
                    {detected || 'OTHER'}
                  </span>
                  <span style={{ color: '#f0f4ff', textOverflow: 'ellipsis', whiteSpace: 'nowrap', overflow: 'hidden', maxWidth: 220 }}>
                    {f.name}
                  </span>
                  <span style={{ color: '#64748b', fontSize: 10 }}>
                    ({(f.size / 1e6).toFixed(2)} MB)
                  </span>
                </div>
                <button
                  onClick={(e) => { e.stopPropagation(); onRemoveFile(idx); }}
                  title="Remove file"
                  style={{
                    background: 'none',
                    border: 'none',
                    color: '#94a3b8',
                    cursor: 'pointer',
                    fontSize: 14,
                    padding: '0 4px',
                    lineHeight: 1,
                  }}
                >
                  ×
                </button>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

export default function UploadPage({ onResults }: UploadPageProps) {
  const [beforeFiles, setBeforeFiles] = useState<File[]>([]);
  const [afterFiles, setAfterFiles] = useState<File[]>([]);

  const [step, setStep] = useState<WorkflowStep>('upload');
  const [validating, setValidating] = useState(false);
  const [validation, setValidation] = useState<ValidationResult | null>(null);

  const [running, setRunning] = useState(false);
  const [progressStep, setProgressStep] = useState<ProgressStep | null>(null);
  const [progressError, setProgressError] = useState<string | null>(null);

  // Demo sample loader state
  const [demoCities, setDemoCities] = useState<Array<{ id: string; name: string; before_files: string[]; after_files: string[] }>>([]);
  const [loadingDemo, setLoadingDemo] = useState(false);
  const [previewMode, setPreviewMode] = useState<'tc' | 'fc'>('tc');

  useEffect(() => {
    (async () => {
      try {
        const res = await api.demoCities();
        if (res.success && res.cities?.length) {
          setDemoCities(res.cities);
        }
      } catch {
        // Backend demo endpoint optional
      }
    })();
  }, []);

  const handleLoadDemo = async (cityId: string) => {
    setLoadingDemo(true);
    setValidation(null);
    try {
      const city = demoCities.find(c => c.id === cityId);
      if (!city) return;

      const bfs: File[] = [];
      const afs: File[] = [];

      for (const fname of city.before_files) {
        const f = await api.fetchDemoFile(cityId, 'before', fname);
        bfs.push(f);
      }
      for (const fname of city.after_files) {
        const f = await api.fetchDemoFile(cityId, 'after', fname);
        afs.push(f);
      }

      setBeforeFiles(bfs);
      setAfterFiles(afs);
    } catch (e) {
      console.error('Failed to load demo files:', e);
    } finally {
      setLoadingDemo(false);
    }
  };

  const canValidate = beforeFiles.length > 0 && afterFiles.length > 0;
  const canAnalyze = validation?.valid === true;

  const handleValidate = async () => {
    if (beforeFiles.length === 0 || afterFiles.length === 0) return;
    setValidating(true);
    setValidation(null);
    setStep('validate');
    try {
      const result = await api.uploadValidate(beforeFiles, afterFiles);
      setValidation(result);
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : 'Validation failed';
      setValidation({
        valid: false,
        overall_status: 'unsupported',
        summary_message: msg,
        before: {}, after: {}, compatibility: {}, band_info: {},
        warnings: [],
        errors: [{ code: 'VALIDATION_ERROR', message: msg }],
      });
    } finally {
      setValidating(false);
    }
  };

  const handleRunAnalysis = async () => {
    if (beforeFiles.length === 0 || afterFiles.length === 0) return;
    setRunning(true);
    setProgressError(null);
    setStep('analyze');

    try {
      setProgressStep('uploading');

      const progressTimer = (delay: number, s: ProgressStep) =>
        new Promise<void>(resolve => setTimeout(() => { setProgressStep(s); resolve(); }, delay));

      (async () => {
        await progressTimer(700, 'validating');
        await progressTimer(1400, 'preprocessing');
        await progressTimer(2400, 'inference');
      })();

      const result = await api.uploadPredict(beforeFiles, afterFiles, 20, 0.1, 32);

      setProgressStep('uncertainty');
      await new Promise(r => setTimeout(r, 250));
      setProgressStep('explanation');
      await new Promise(r => setTimeout(r, 250));
      setProgressStep('hotspots');
      await new Promise(r => setTimeout(r, 250));
      setProgressStep('preparing');
      await new Promise(r => setTimeout(r, 350));

      if (!result.success) {
        throw new Error((result as { message?: string }).message || 'Analysis failed');
      }

      setStep('done');
      onResults(result, beforeFiles, afterFiles);
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : 'Analysis failed. Please check your images and try again.';
      setProgressError(msg);
    } finally {
      setRunning(false);
    }
  };

  return (
    <div style={{ padding: '32px 40px', maxWidth: 1100, margin: '0 auto' }}>

      {/* Header */}
      <div style={{ marginBottom: 28 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 10 }}>
          <span style={{
            display: 'inline-flex', alignItems: 'center', gap: 4,
            padding: '4px 10px', borderRadius: 20, fontSize: 11, fontWeight: 700,
            letterSpacing: 0.5, textTransform: 'uppercase',
            background: 'rgba(0,212,255,0.1)', color: '#00d4ff',
            border: '1px solid rgba(0,212,255,0.3)',
          }}>
            MULTI-TIFF PIPELINE
          </span>
          <span style={{ fontSize: 12, color: '#64748b' }}>
            Sentinel-2 MSI · OSCD100 Compatible
          </span>
        </div>
        <h1 style={{ fontSize: '1.8rem', fontWeight: 800, color: '#f0f4ff', marginBottom: 8 }}>
          Satellite Change Detection
        </h1>
        <p style={{ fontSize: 14, color: '#94a3b8', maxWidth: 680, lineHeight: 1.6 }}>
          Select individual Sentinel-2 band GeoTIFFs (<strong>B02, B03, B04, B08</strong>) for before and after observations.
          Bands are automatically detected by filename, stacked into a 4-channel tensor, and evaluated with Monte Carlo uncertainty.
        </p>
      </div>

      {/* OSCD100 Quick Demo Bar */}
      {demoCities.length > 0 && (
        <div style={{
          marginBottom: 24,
          padding: '12px 18px',
          background: 'linear-gradient(135deg, rgba(0,212,255,0.08), rgba(124,58,237,0.08))',
          border: '1px solid rgba(0,212,255,0.2)',
          borderRadius: 12,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
          gap: 12,
        }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <span style={{ fontSize: 18 }}>🧪</span>
            <div>
              <div style={{ fontSize: 12, fontWeight: 700, color: '#f0f4ff' }}>
                Test with Real OSCD100 Satellite Dataset
              </div>
              <div style={{ fontSize: 11, color: '#94a3b8' }}>
                Quickly load 4-band before/after TIFF sets from the official dataset
              </div>
            </div>
          </div>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
            {demoCities.slice(0, 4).map(c => (
              <button
                key={c.id}
                onClick={() => handleLoadDemo(c.id)}
                disabled={loadingDemo}
                style={{
                  padding: '6px 12px',
                  background: 'rgba(0,212,255,0.12)',
                  border: '1px solid rgba(0,212,255,0.3)',
                  borderRadius: 6,
                  color: '#00d4ff',
                  fontSize: 12,
                  fontWeight: 600,
                  cursor: loadingDemo ? 'not-allowed' : 'pointer',
                  transition: 'all 0.2s',
                }}
              >
                {c.name}
              </button>
            ))}
            {loadingDemo && <span style={{ fontSize: 12, color: '#00d4ff' }}>Loading…</span>}
          </div>
        </div>
      )}

      {/* Workflow steps indicator */}
      <div style={{
        display: 'flex',
        alignItems: 'center',
        marginBottom: 28,
        background: 'rgba(13,22,48,0.5)',
        borderRadius: 10,
        padding: '12px 16px',
        border: '1px solid rgba(255,255,255,0.06)',
      }}>
        {[
          { n: '1', label: 'Select TIFFs', active: step === 'upload' || step === 'validate' },
          { n: '2', label: 'Band Detection & Validate', active: step === 'validate' },
          { n: '3', label: 'Run Inference', active: step === 'analyze' },
          { n: '4', label: 'Spatial Results', active: step === 'done' },
        ].map((s, i) => (
          <React.Fragment key={s.n}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <div style={{
                width: 24, height: 24, borderRadius: '50%',
                display: 'flex', alignItems: 'center', justifyContent: 'center',
                fontSize: 11, fontWeight: 700,
                background: s.active ? 'rgba(0,212,255,0.2)' : 'rgba(255,255,255,0.05)',
                border: `1px solid ${s.active ? 'rgba(0,212,255,0.5)' : 'rgba(255,255,255,0.1)'}`,
                color: s.active ? '#00d4ff' : '#64748b',
              }}>{s.n}</div>
              <span style={{ fontSize: 12, color: s.active ? '#f0f4ff' : '#64748b', fontWeight: s.active ? 600 : 400 }}>
                {s.label}
              </span>
            </div>
            {i < 3 && <div style={{ flex: 1, height: 1, background: 'rgba(255,255,255,0.08)', margin: '0 12px' }} />}
          </React.Fragment>
        ))}
      </div>

      {/* Main content: upload + quality panel side by side */}
      {(step === 'upload' || step === 'validate') && !running && (
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 340px', gap: 24, alignItems: 'start' }}>

          {/* Left: Upload zones */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
            <MultiTiffDropZone
              id="before-upload"
              label="BEFORE OBSERVATION"
              files={beforeFiles}
              onAddFiles={(newFiles) => {
                setBeforeFiles(prev => [...prev, ...newFiles]);
                setValidation(null);
              }}
              onRemoveFile={(idx) => {
                setBeforeFiles(prev => prev.filter((_, i) => i !== idx));
                setValidation(null);
              }}
              onClear={() => { setBeforeFiles([]); setValidation(null); }}
            />

            <MultiTiffDropZone
              id="after-upload"
              label="AFTER OBSERVATION"
              files={afterFiles}
              onAddFiles={(newFiles) => {
                setAfterFiles(prev => [...prev, ...newFiles]);
                setValidation(null);
              }}
              onRemoveFile={(idx) => {
                setAfterFiles(prev => prev.filter((_, i) => i !== idx));
                setValidation(null);
              }}
              onClear={() => { setAfterFiles([]); setValidation(null); }}
            />

            {/* Visual Previews Card if validation was successful */}
            {validation?.valid && validation.before_rgb && validation.after_rgb && (
              <div style={{
                background: 'rgba(13,22,48,0.7)',
                border: '1px solid rgba(16,185,129,0.3)',
                borderRadius: 14,
                padding: 16,
              }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
                  <div style={{ fontSize: 12, fontWeight: 700, color: '#f0f4ff' }}>
                    Visual Preview (Normalized Reflectance)
                  </div>
                  <div style={{ display: 'flex', gap: 4 }}>
                    <button
                      onClick={() => setPreviewMode('tc')}
                      style={{
                        padding: '4px 10px',
                        fontSize: 11,
                        fontWeight: 600,
                        borderRadius: 4,
                        background: previewMode === 'tc' ? 'rgba(0,212,255,0.2)' : 'transparent',
                        border: `1px solid ${previewMode === 'tc' ? '#00d4ff' : 'rgba(255,255,255,0.1)'}`,
                        color: previewMode === 'tc' ? '#00d4ff' : '#94a3b8',
                        cursor: 'pointer',
                      }}
                    >
                      True Color (B04-B03-B02)
                    </button>
                    <button
                      onClick={() => setPreviewMode('fc')}
                      style={{
                        padding: '4px 10px',
                        fontSize: 11,
                        fontWeight: 600,
                        borderRadius: 4,
                        background: previewMode === 'fc' ? 'rgba(192,132,252,0.2)' : 'transparent',
                        border: `1px solid ${previewMode === 'fc' ? '#c084fc' : 'rgba(255,255,255,0.1)'}`,
                        color: previewMode === 'fc' ? '#c084fc' : '#94a3b8',
                        cursor: 'pointer',
                      }}
                    >
                      False Color NIR (B08-B04-B03)
                    </button>
                  </div>
                </div>

                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12 }}>
                  <div>
                    <div style={{ fontSize: 11, color: '#94a3b8', marginBottom: 6 }}>Before Observation</div>
                    <PreviewCanvas
                      rgbData={previewMode === 'tc' ? validation.before_rgb : (validation.before_nir || validation.before_rgb)}
                    />
                  </div>
                  <div>
                    <div style={{ fontSize: 11, color: '#94a3b8', marginBottom: 6 }}>After Observation</div>
                    <PreviewCanvas
                      rgbData={previewMode === 'tc' ? validation.after_rgb : (validation.after_nir || validation.after_rgb)}
                    />
                  </div>
                </div>
              </div>
            )}

            {/* Action buttons */}
            <div style={{ display: 'flex', gap: 12 }}>
              <button
                id="validate-btn"
                onClick={handleValidate}
                disabled={!canValidate || validating}
                style={{
                  flex: 1,
                  padding: '12px 20px',
                  background: canValidate && !validating
                    ? 'rgba(0,212,255,0.1)'
                    : 'rgba(255,255,255,0.04)',
                  border: `1px solid ${canValidate && !validating ? 'rgba(0,212,255,0.4)' : 'rgba(255,255,255,0.08)'}`,
                  borderRadius: 8,
                  fontSize: 14,
                  fontWeight: 600,
                  color: canValidate && !validating ? '#00d4ff' : '#64748b',
                  cursor: canValidate && !validating ? 'pointer' : 'not-allowed',
                  transition: 'all 0.2s',
                }}
              >
                {validating ? 'Validating Bands…' : 'Validate Selected Files'}
              </button>

              <button
                id="run-analysis-btn"
                onClick={handleRunAnalysis}
                disabled={!canAnalyze}
                style={{
                  flex: 1,
                  padding: '12px 20px',
                  background: canAnalyze
                    ? 'linear-gradient(135deg, #00d4ff, #7c3aed)'
                    : 'rgba(255,255,255,0.04)',
                  border: 'none',
                  borderRadius: 8,
                  fontSize: 14,
                  fontWeight: 700,
                  color: canAnalyze ? '#fff' : '#64748b',
                  cursor: canAnalyze ? 'pointer' : 'not-allowed',
                  transition: 'all 0.2s',
                  letterSpacing: 0.5,
                }}
              >
                Run Change Analysis
              </button>
            </div>
          </div>

          {/* Right: Validation panel */}
          <DataQualityPanel
            validation={validation}
            loading={validating}
          />
        </div>
      )}

      {/* Progress indicator during analysis */}
      {running && (
        <div style={{ maxWidth: 480, margin: '0 auto' }}>
          <ProgressIndicator currentStep={progressStep} error={progressError} />
        </div>
      )}

      {/* Error after analysis (non-running) */}
      {!running && progressError && step === 'analyze' && (
        <div style={{
          maxWidth: 600,
          margin: '0 auto',
          padding: 20,
          background: 'rgba(239,68,68,0.08)',
          border: '1px solid rgba(239,68,68,0.3)',
          borderRadius: 12,
        }}>
          <div style={{ fontSize: 15, fontWeight: 700, color: '#ef4444', marginBottom: 8 }}>
            Analysis Failed
          </div>
          <div style={{ fontSize: 13, color: '#fca5a5', lineHeight: 1.6, marginBottom: 16 }}>
            {progressError}
          </div>
          <button
            onClick={() => { setStep('upload'); setProgressError(null); }}
            style={{
              padding: '8px 20px',
              background: 'rgba(239,68,68,0.15)',
              border: '1px solid rgba(239,68,68,0.4)',
              borderRadius: 6,
              color: '#ef4444',
              fontSize: 13,
              fontWeight: 600,
              cursor: 'pointer',
            }}
          >
            ← Try Again
          </button>
        </div>
      )}

      {/* Model architecture note */}
      {step === 'upload' && (
        <div style={{
          marginTop: 32,
          padding: 20,
          background: 'rgba(13,22,48,0.5)',
          border: '1px solid rgba(255,255,255,0.06)',
          borderRadius: 12,
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))',
          gap: 16,
          fontSize: 12,
        }}>
          <div>
            <div style={{ color: '#64748b', marginBottom: 2, fontWeight: 600 }}>MODEL</div>
            <div style={{ color: '#f0f4ff' }}>SiameseUNet (EcoTwin-XAI)</div>
          </div>
          <div>
            <div style={{ color: '#64748b', marginBottom: 2, fontWeight: 600 }}>REQUIRED BANDS</div>
            <div style={{ color: '#f0f4ff' }}>B02, B03, B04, B08 (10m)</div>
          </div>
          <div>
            <div style={{ color: '#64748b', marginBottom: 2, fontWeight: 600 }}>BAND COMBINATION</div>
            <div style={{ color: '#f0f4ff' }}>Automatic Multi-File Stacking</div>
          </div>
          <div>
            <div style={{ color: '#64748b', marginBottom: 2, fontWeight: 600 }}>SPATIAL METADATA</div>
            <div style={{ color: '#f0f4ff' }}>CRS & Geotransform Preserved</div>
          </div>
        </div>
      )}
    </div>
  );
}

function PreviewCanvas({ rgbData }: { rgbData: number[][][] }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !rgbData || rgbData.length === 0) return;
    const h = rgbData.length;
    const w = rgbData[0].length;
    canvas.width = w;
    canvas.height = h;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const imgData = ctx.createImageData(w, h);
    let idx = 0;
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) {
        const px = rgbData[r][c];
        imgData.data[idx] = px[0];
        imgData.data[idx + 1] = px[1];
        imgData.data[idx + 2] = px[2];
        imgData.data[idx + 3] = 255;
        idx += 4;
      }
    }
    ctx.putImageData(imgData, 0, 0);
  }, [rgbData]);

  return (
    <canvas
      ref={canvasRef}
      style={{
        width: '100%',
        height: 'auto',
        aspectRatio: '1/1',
        borderRadius: 8,
        border: '1px solid rgba(255,255,255,0.1)',
        background: '#0a0f1e',
        display: 'block',
      }}
    />
  );
}
