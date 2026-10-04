'use client';

import React, { useState, useCallback, useRef, useEffect } from 'react';
import {
  UploadCloud,
  CheckCircle2,
  AlertCircle,
  FileCode,
  Layers,
  Cpu,
  Sparkles,
  ArrowRight,
  Trash2,
  Compass,
  Radar,
  Sliders,
  Check,
  RotateCcw,
  Building2,
  Clock,
  Eye,
  FileCheck,
} from 'lucide-react';
import { api } from '@/lib/api';
import type { UploadPredictResult } from '@/lib/api';

interface ProductUploadPageProps {
  onResults: (result: UploadPredictResult, beforeFiles: File[], afterFiles: File[]) => void;
}

type Step = 'upload-before' | 'upload-after' | 'ready' | 'analyzing' | 'done' | 'error';

const REQUIRED_BANDS = ['B02', 'B03', 'B04', 'B08'];

const BAND_DISPLAY: Record<string, { name: string; color: string; wavelength: string }> = {
  B02: { name: 'Blue (B02)', color: '#38bdf8', wavelength: '490 nm' },
  B03: { name: 'Green (B03)', color: '#4ade80', wavelength: '560 nm' },
  B04: { name: 'Red (B04)', color: '#f87171', wavelength: '665 nm' },
  B08: { name: 'Near Infrared (B08)', color: '#c084fc', wavelength: '842 nm' },
};

const ANALYSIS_STEPS = [
  { id: 'preparing', label: 'Ingesting Multi-Spectral GeoTIFFs', desc: 'Validating raster geometry & projection alignment' },
  { id: 'validating', label: 'Radiometric Calibration', desc: 'Normalizing surface reflectance (L2A DNs)' },
  { id: 'preprocessing', label: 'Feature Tensor Stacking', desc: 'Constructing 4-band aligned multi-temporal arrays' },
  { id: 'inference', label: 'Siamese CNN Temporal Forward Pass', desc: 'Extracting multi-scale spatial representations' },
  { id: 'uncertainty', label: 'Monte Carlo Dropout Uncertainty', desc: 'Running 20 stochastic passes for variance estimation' },
  { id: 'explanation', label: 'Grad-CAM Bottleneck Saliency', desc: 'Computing attribution gradients on encoder features' },
  { id: 'hotspots', label: 'Morphological Hotspot Clustering', desc: 'Ranking priority alteration zones by impact score' },
  { id: 'preparing_results', label: 'Land-Use Intelligence Synthesis', desc: 'Evaluating residential, commercial, civil & farm feasibility' },
];

function detectBandFromFilename(filename: string): string | null {
  const stem = filename.split('.')[0].toUpperCase();
  for (const b of REQUIRED_BANDS) {
    const regex = new RegExp(`(?:^|[^A-Z0-9])${b}(?:[^A-Z0-9]|$)`, 'i');
    if (regex.test(stem)) return b;
  }
  return null;
}

function getDetectedBands(files: File[]): Record<string, File> {
  const detected: Record<string, File> = {};
  for (const f of files) {
    const b = detectBandFromFilename(f.name);
    if (b && REQUIRED_BANDS.includes(b) && !detected[b]) {
      detected[b] = f;
    }
  }
  return detected;
}

function BandDropZone({
  label,
  sublabel,
  dateLabel,
  files,
  onAddFiles,
  onClear,
  id,
  disabled,
}: {
  label: string;
  sublabel: string;
  dateLabel: string;
  files: File[];
  onAddFiles: (f: File[]) => void;
  onClear: () => void;
  id: string;
  disabled?: boolean;
}) {
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const detectedBands = getDetectedBands(files);
  const allPresent = REQUIRED_BANDS.every((b) => detectedBands[b]);

  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setDragging(false);
      if (e.dataTransfer.files?.length) onAddFiles(Array.from(e.dataTransfer.files));
    },
    [onAddFiles]
  );

  return (
    <div
      style={{
        flex: 1,
        background: allPresent ? 'rgba(16, 185, 129, 0.03)' : 'rgba(15, 23, 42, 0.6)',
        border: `1px solid ${
          allPresent
            ? 'rgba(16, 185, 129, 0.35)'
            : dragging
            ? '#0ea5e9'
            : 'rgba(255, 255, 255, 0.08)'
        }`,
        borderRadius: 16,
        padding: 24,
        boxShadow: '0 4px 20px -2px rgba(0, 0, 0, 0.3)',
        transition: 'all 0.2s ease',
      }}
    >
      {/* Top Tag & Title */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 16 }}>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 4 }}>
            <span
              style={{
                fontSize: 10,
                fontWeight: 700,
                letterSpacing: '0.06em',
                textTransform: 'uppercase',
                color: '#94a3b8',
              }}
            >
              {sublabel}
            </span>
            <span style={{ color: '#475569' }}>•</span>
            <span style={{ fontSize: 11, color: '#38bdf8', fontWeight: 500 }}>{dateLabel}</span>
          </div>
          <div style={{ fontSize: 16, fontWeight: 700, color: allPresent ? '#34d399' : '#f8fafc' }}>
            {label}
          </div>
        </div>

        {allPresent ? (
          <span
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 4,
              padding: '3px 10px',
              borderRadius: 20,
              fontSize: 11,
              fontWeight: 700,
              background: 'rgba(16, 185, 129, 0.15)',
              color: '#34d399',
              border: '1px solid rgba(16, 185, 129, 0.3)',
            }}
          >
            <Check size={12} />
            <span>4 / 4 BANDS</span>
          </span>
        ) : (
          <span
            style={{
              padding: '3px 8px',
              borderRadius: 6,
              fontSize: 11,
              fontWeight: 600,
              background: 'rgba(255, 255, 255, 0.04)',
              color: '#94a3b8',
              border: '1px solid rgba(255, 255, 255, 0.08)',
            }}
          >
            {Object.keys(detectedBands).length} / 4 uploaded
          </span>
        )}
      </div>

      {/* 4 Band status pills */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: 8, marginBottom: 16 }}>
        {REQUIRED_BANDS.map((b) => {
          const present = !!detectedBands[b];
          const info = BAND_DISPLAY[b];
          return (
            <div
              key={b}
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 8,
                padding: '8px 12px',
                borderRadius: 8,
                background: present ? 'rgba(16, 185, 129, 0.06)' : 'rgba(255, 255, 255, 0.02)',
                border: `1px solid ${present ? 'rgba(16, 185, 129, 0.25)' : 'rgba(255, 255, 255, 0.05)'}`,
                transition: 'all 0.15s ease',
              }}
            >
              <div
                style={{
                  width: 18,
                  height: 18,
                  borderRadius: '50%',
                  flexShrink: 0,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  background: present ? '#10b981' : 'rgba(255, 255, 255, 0.08)',
                }}
              >
                {present ? <Check size={11} color="#ffffff" /> : <div style={{ width: 4, height: 4, borderRadius: '50%', background: '#64748b' }} />}
              </div>
              <div style={{ flex: 1, minWidth: 0 }}>
                <div
                  style={{
                    fontSize: 11,
                    fontWeight: 600,
                    color: present ? '#f8fafc' : '#94a3b8',
                    overflow: 'hidden',
                    textOverflow: 'ellipsis',
                    whiteSpace: 'nowrap',
                  }}
                >
                  {info.name}
                </div>
                <div style={{ fontSize: 10, color: '#64748b' }}>{info.wavelength}</div>
              </div>
            </div>
          );
        })}
      </div>

      {/* Interactive Drag & Drop Box */}
      <div
        id={id}
        onClick={() => !disabled && inputRef.current?.click()}
        onDrop={disabled ? undefined : handleDrop}
        onDragOver={
          disabled
            ? undefined
            : (e) => {
                e.preventDefault();
                setDragging(true);
              }
        }
        onDragLeave={() => setDragging(false)}
        style={{
          border: `1.5px dashed ${
            dragging
              ? '#0ea5e9'
              : allPresent
              ? 'rgba(16, 185, 129, 0.3)'
              : 'rgba(255, 255, 255, 0.14)'
          }`,
          borderRadius: 10,
          padding: '24px 16px',
          textAlign: 'center',
          cursor: disabled ? 'not-allowed' : 'pointer',
          background: dragging ? 'rgba(14, 165, 233, 0.06)' : 'rgba(255, 255, 255, 0.01)',
          transition: 'all 0.2s ease',
          opacity: disabled ? 0.5 : 1,
        }}
        role="button"
        tabIndex={disabled ? -1 : 0}
        aria-label={`Upload files for ${label}`}
      >
        <UploadCloud
          size={26}
          color={dragging ? '#38bdf8' : allPresent ? '#34d399' : '#94a3b8'}
          style={{ margin: '0 auto 8px' }}
        />
        <div style={{ fontSize: 13, fontWeight: 600, color: '#f8fafc', marginBottom: 2 }}>
          {allPresent ? 'Replace or add bands' : 'Click to select GeoTIFFs'}
        </div>
        <div style={{ fontSize: 11, color: '#64748b' }}>
          Drop Sentinel-2 B02, B03, B04, B08 files here
        </div>
        <input
          ref={inputRef}
          type="file"
          accept=".tif,.tiff"
          multiple
          onChange={(e) => e.target.files && onAddFiles(Array.from(e.target.files))}
          style={{ display: 'none' }}
          aria-hidden
        />
      </div>

      {/* Uploaded File List */}
      {files.length > 0 && (
        <div style={{ marginTop: 14 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
            <span style={{ fontSize: 11, color: '#64748b', fontWeight: 600 }}>
              {files.length} raster file{files.length !== 1 ? 's' : ''} staged
            </span>
            <button
              onClick={onClear}
              disabled={disabled}
              style={{
                background: 'none',
                border: 'none',
                color: '#fb7185',
                fontSize: 11,
                fontWeight: 600,
                cursor: 'pointer',
                display: 'inline-flex',
                alignItems: 'center',
                gap: 4,
              }}
            >
              <Trash2 size={11} />
              <span>Clear</span>
            </button>
          </div>
          <div style={{ maxHeight: 90, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: 4 }}>
            {files.slice(0, 6).map((f, i) => {
              const band = detectBandFromFilename(f.name);
              return (
                <div
                  key={i}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: 8,
                    padding: '4px 8px',
                    borderRadius: 6,
                    background: 'rgba(255, 255, 255, 0.02)',
                    fontSize: 11,
                  }}
                >
                  <span
                    style={{
                      padding: '1px 5px',
                      borderRadius: 4,
                      fontSize: 10,
                      fontWeight: 700,
                      background: band ? 'rgba(56, 189, 248, 0.15)' : 'rgba(255, 255, 255, 0.06)',
                      color: band ? '#38bdf8' : '#94a3b8',
                    }}
                  >
                    {band || 'TIFF'}
                  </span>
                  <span
                    style={{
                      color: '#94a3b8',
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                      whiteSpace: 'nowrap',
                      flex: 1,
                    }}
                  >
                    {f.name}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}

function StepIndicator({ current }: { current: string }) {
  const stepIndex = ANALYSIS_STEPS.findIndex((s) => s.id === current);

  return (
    <div style={{ maxWidth: 540, margin: '0 auto', padding: '40px 0' }}>
      <div style={{ textAlign: 'center', marginBottom: 32 }}>
        <div
          style={{
            width: 48,
            height: 48,
            borderRadius: 12,
            background: 'linear-gradient(135deg, #0284c7 0%, #6366f1 100%)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            margin: '0 auto 16px',
            boxShadow: '0 4px 20px rgba(2, 132, 199, 0.35)',
          }}
        >
          <Cpu size={24} color="#ffffff" className="animate-spin" />
        </div>
        <h2 style={{ fontSize: '1.4rem', fontWeight: 800, color: '#f8fafc', marginBottom: 6 }}>
          AI Assessment Pipeline Running
        </h2>
        <p style={{ fontSize: 13, color: '#94a3b8', margin: 0 }}>
          Computing biophysical differences, uncertainty bounds, and land-use outlooks…
        </p>
      </div>

      <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        {ANALYSIS_STEPS.map((s, i) => {
          const status = i < stepIndex ? 'done' : i === stepIndex ? 'active' : 'pending';
          return (
            <div
              key={s.id}
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 14,
                padding: '12px 18px',
                borderRadius: 10,
                background:
                  status === 'active'
                    ? 'rgba(14, 165, 233, 0.08)'
                    : status === 'done'
                    ? 'rgba(16, 185, 129, 0.04)'
                    : 'rgba(255, 255, 255, 0.015)',
                border: `1px solid ${
                  status === 'active'
                    ? 'rgba(14, 165, 233, 0.3)'
                    : status === 'done'
                    ? 'rgba(16, 185, 129, 0.2)'
                    : 'rgba(255, 255, 255, 0.04)'
                }`,
                transition: 'all 0.2s ease',
              }}
            >
              <div
                style={{
                  width: 24,
                  height: 24,
                  borderRadius: '50%',
                  flexShrink: 0,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  fontSize: 11,
                  background:
                    status === 'done'
                      ? '#10b981'
                      : status === 'active'
                      ? 'rgba(14, 165, 233, 0.2)'
                      : 'rgba(255, 255, 255, 0.05)',
                  color: status === 'done' ? '#ffffff' : status === 'active' ? '#38bdf8' : '#475569',
                }}
              >
                {status === 'done' ? <Check size={13} /> : status === 'active' ? (
                  <div
                    style={{
                      width: 8,
                      height: 8,
                      borderRadius: '50%',
                      background: '#38bdf8',
                      boxShadow: '0 0 8px #38bdf8',
                    }}
                  />
                ) : (
                  i + 1
                )}
              </div>

              <div style={{ flex: 1, minWidth: 0 }}>
                <div
                  style={{
                    fontSize: 13,
                    fontWeight: status === 'active' ? 700 : 500,
                    color: status === 'pending' ? '#64748b' : status === 'done' ? '#34d399' : '#f8fafc',
                  }}
                >
                  {s.label}
                </div>
                <div style={{ fontSize: 11, color: '#64748b', marginTop: 1 }}>{s.desc}</div>
              </div>

              {status === 'active' && (
                <div style={{ fontSize: 11, color: '#38bdf8', fontWeight: 600, display: 'flex', alignItems: 'center', gap: 5 }}>
                  <span style={{ width: 5, height: 5, borderRadius: '50%', background: '#38bdf8' }} className="animate-ping" />
                  Running
                </div>
              )}
              {status === 'done' && (
                <div style={{ fontSize: 11, color: '#34d399', fontWeight: 600 }}>Completed</div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

export default function ProductUploadPage({ onResults }: ProductUploadPageProps) {
  const [beforeFiles, setBeforeFiles] = useState<File[]>([]);
  const [afterFiles, setAfterFiles] = useState<File[]>([]);
  const [currentStep, setCurrentStep] = useState<Step>('upload-before');
  const [analysisStep, setAnalysisStep] = useState<string>('preparing');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [demoCities, setDemoCities] = useState<
    Array<{ id: string; name: string; before_files: string[]; after_files: string[] }>
  >([]);
  const [loadingDemo, setLoadingDemo] = useState(false);
  const [demoLoaded, setDemoLoaded] = useState<string | null>(null);

  const beforeBands = getDetectedBands(beforeFiles);
  const afterBands = getDetectedBands(afterFiles);
  const beforeReady = REQUIRED_BANDS.every((b) => beforeBands[b]);
  const afterReady = REQUIRED_BANDS.every((b) => afterBands[b]);
  const canAnalyze = beforeReady && afterReady;
  const isAnalyzing = currentStep === 'analyzing';

  useEffect(() => {
    (async () => {
      try {
        const res = await api.demoCities();
        if (res.success && res.cities?.length) setDemoCities(res.cities);
      } catch {
        /* optional */
      }
    })();
  }, []);

  const handleLoadDemo = async (city: (typeof demoCities)[0]) => {
    setLoadingDemo(true);
    setDemoLoaded(null);
    try {
      const bfs: File[] = [];
      const afs: File[] = [];
      for (const fname of city.before_files) bfs.push(await api.fetchDemoFile(city.id, 'before', fname));
      for (const fname of city.after_files) afs.push(await api.fetchDemoFile(city.id, 'after', fname));
      setBeforeFiles(bfs);
      setAfterFiles(afs);
      setDemoLoaded(city.name);
      setCurrentStep('ready');
    } catch {
      /* ignore */
    } finally {
      setLoadingDemo(false);
    }
  };

  useEffect(() => {
    if (currentStep === 'analyzing' || currentStep === 'done' || currentStep === 'error') return;
    if (beforeReady && afterReady) setCurrentStep('ready');
    else if (beforeReady) setCurrentStep('upload-after');
    else setCurrentStep('upload-before');
  }, [beforeReady, afterReady, currentStep]);

  const handleAnalyze = async () => {
    setCurrentStep('analyzing');
    setErrorMsg(null);

    const stepSequence = ANALYSIS_STEPS.map((s) => s.id);
    let stepIdx = 0;
    setAnalysisStep(stepSequence[0]);

    const advanceStep = (delay: number) =>
      new Promise<void>((resolve) =>
        setTimeout(() => {
          stepIdx = Math.min(stepIdx + 1, stepSequence.length - 1);
          setAnalysisStep(stepSequence[stepIdx]);
          resolve();
        }, delay)
      );

    try {
      const advanceLoop = (async () => {
        for (let i = 0; i < stepSequence.length - 2; i++) {
          await advanceStep(700 + Math.random() * 300);
        }
      })();

      const result = await api.uploadFullAssessment(beforeFiles, afterFiles, 20, 0.1, 32);

      await advanceLoop;
      setAnalysisStep(stepSequence[stepSequence.length - 1]);
      await new Promise((r) => setTimeout(r, 400));

      if (!result.success) {
        throw new Error((result as { message?: string }).message || 'Analysis failed');
      }

      setCurrentStep('done');
      onResults(result, beforeFiles, afterFiles);
    } catch (e: unknown) {
      const msg =
        e instanceof Error
          ? e.message
          : 'Analysis failed. Please verify that TIFF files contain valid Sentinel-2 bands.';
      setErrorMsg(msg);
      setCurrentStep('error');
    }
  };

  return (
    <div style={{ padding: '36px 36px 80px', maxWidth: 1080, margin: '0 auto' }}>
      {/* Header */}
      <div style={{ marginBottom: 28 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8 }}>
          <span
            style={{
              padding: '3px 8px',
              borderRadius: 4,
              fontSize: 10,
              fontWeight: 700,
              background: 'rgba(56, 189, 248, 0.1)',
              color: '#38bdf8',
              border: '1px solid rgba(56, 189, 248, 0.25)',
              letterSpacing: '0.04em',
              textTransform: 'uppercase',
            }}
          >
            OBSERVATION WORKFLOW
          </span>
          <span style={{ fontSize: 12, color: '#64748b' }}>
            Sentinel-2 MSI Level-2A Compatible
          </span>
        </div>
        <h1 style={{ fontSize: '1.85rem', fontWeight: 800, color: '#f8fafc', marginBottom: 8, letterSpacing: -0.5 }}>
          Upload Observation Pair
        </h1>
        <p style={{ fontSize: 14, color: '#94a3b8', lineHeight: 1.5, maxWidth: 640 }}>
          Upload 4 multi-spectral GeoTIFF bands (B02 Blue, B03 Green, B04 Red, B08 NIR) for each
          observation date. Bands are matched automatically from standard filenames.
        </p>
      </div>

      {/* Quick Load Benchmark Samples */}
      {demoCities.length > 0 && (
        <div
          style={{
            background: 'rgba(15, 23, 42, 0.5)',
            border: '1px solid rgba(255, 255, 255, 0.07)',
            borderRadius: 12,
            padding: '16px 20px',
            marginBottom: 28,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: 12,
          }}
        >
          <div>
            <div style={{ fontSize: 11, fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.04em', color: '#94a3b8' }}>
              Instant Benchmark Demonstration
            </div>
            <div style={{ fontSize: 13, color: '#cbd5e1', marginTop: 2 }}>
              Don't have Sentinel-2 GeoTIFFs on hand? Load verified test benchmark scenes:
            </div>
          </div>

          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            {demoCities.slice(0, 4).map((city) => (
              <button
                key={city.id}
                onClick={() => handleLoadDemo(city)}
                disabled={loadingDemo || isAnalyzing}
                style={{
                  padding: '7px 14px',
                  background:
                    demoLoaded === city.name
                      ? 'rgba(16, 185, 129, 0.15)'
                      : 'rgba(255, 255, 255, 0.04)',
                  border: `1px solid ${
                    demoLoaded === city.name ? 'rgba(16, 185, 129, 0.35)' : 'rgba(255, 255, 255, 0.1)'
                  }`,
                  borderRadius: 6,
                  color: demoLoaded === city.name ? '#34d399' : '#f8fafc',
                  fontSize: 12,
                  fontWeight: 600,
                  cursor: loadingDemo ? 'wait' : 'pointer',
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 6,
                  transition: 'all 0.15s ease',
                }}
              >
                {demoLoaded === city.name ? <Check size={12} /> : <Building2 size={12} color="#38bdf8" />}
                <span>{city.name}</span>
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Main Analysis View or Stepper View */}
      {isAnalyzing ? (
        <StepIndicator current={analysisStep} />
      ) : (
        <>
          {/* Dual Dropzone Grid */}
          <div style={{ display: 'flex', gap: 20, flexWrap: 'wrap', marginBottom: 28 }}>
            <BandDropZone
              id="before-dropzone"
              label="Pre-Event Observation"
              sublabel="Time Period 1 (T1)"
              dateLabel="Baseline Image"
              files={beforeFiles}
              onAddFiles={(f) => setBeforeFiles((prev) => [...prev, ...f])}
              onClear={() => setBeforeFiles([])}
              disabled={isAnalyzing}
            />

            <BandDropZone
              id="after-dropzone"
              label="Post-Event Observation"
              sublabel="Time Period 2 (T2)"
              dateLabel="Recent Image"
              files={afterFiles}
              onAddFiles={(f) => setAfterFiles((prev) => [...prev, ...f])}
              onClear={() => setAfterFiles([])}
              disabled={isAnalyzing}
            />
          </div>

          {/* Error Message if any */}
          {errorMsg && (
            <div
              style={{
                display: 'flex',
                alignItems: 'flex-start',
                gap: 12,
                padding: '14px 18px',
                background: 'rgba(244, 63, 94, 0.08)',
                border: '1px solid rgba(244, 63, 94, 0.25)',
                borderRadius: 10,
                marginBottom: 24,
                color: '#fb7185',
                fontSize: 13,
              }}
            >
              <AlertCircle size={18} style={{ flexShrink: 0, marginTop: 1 }} />
              <div>
                <strong style={{ fontWeight: 700 }}>Inference Exception:</strong> {errorMsg}
              </div>
            </div>
          )}

          {/* Action Row */}
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              padding: '20px 24px',
              background: 'rgba(15, 23, 42, 0.65)',
              border: '1px solid rgba(255, 255, 255, 0.08)',
              borderRadius: 14,
              flexWrap: 'wrap',
              gap: 16,
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
              <div
                style={{
                  width: 38,
                  height: 38,
                  borderRadius: 8,
                  background: canAnalyze ? 'rgba(16, 185, 129, 0.12)' : 'rgba(255, 255, 255, 0.03)',
                  border: `1px solid ${canAnalyze ? 'rgba(16, 185, 129, 0.3)' : 'rgba(255, 255, 255, 0.06)'}`,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                }}
              >
                {canAnalyze ? <FileCheck size={18} color="#34d399" /> : <Layers size={18} color="#64748b" />}
              </div>
              <div>
                <div style={{ fontSize: 13, fontWeight: 700, color: canAnalyze ? '#34d399' : '#f8fafc' }}>
                  {canAnalyze ? 'All Required Bands Staged' : 'Awaiting Spectral Bands'}
                </div>
                <div style={{ fontSize: 12, color: '#94a3b8' }}>
                  {canAnalyze
                    ? '8 total spectral bands ready for Siamese spatial CNN analysis'
                    : 'Ensure Blue (B02), Green (B03), Red (B04), NIR (B08) are uploaded for both dates'}
                </div>
              </div>
            </div>

            <button
              id="analyze-btn"
              onClick={handleAnalyze}
              disabled={!canAnalyze || isAnalyzing}
              style={{
                padding: '12px 28px',
                background: canAnalyze
                  ? 'linear-gradient(180deg, #0284c7 0%, #0369a1 100%)'
                  : 'rgba(255, 255, 255, 0.04)',
                border: `1px solid ${canAnalyze ? 'rgba(255, 255, 255, 0.2)' : 'rgba(255, 255, 255, 0.08)'}`,
                borderRadius: 8,
                color: canAnalyze ? '#ffffff' : '#64748b',
                fontSize: 14,
                fontWeight: 700,
                cursor: canAnalyze ? 'pointer' : 'not-allowed',
                display: 'inline-flex',
                alignItems: 'center',
                gap: 8,
                boxShadow: canAnalyze ? '0 4px 16px rgba(2, 132, 199, 0.35)' : 'none',
                transition: 'all 0.18s ease',
              }}
            >
              <Cpu size={16} />
              <span>Execute Spatial Change Assessment</span>
              <ArrowRight size={15} />
            </button>
          </div>
        </>
      )}
    </div>
  );
}
