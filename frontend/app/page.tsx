'use client';

import { useState, useEffect } from 'react';
import LandingPage from '@/components/LandingPage';
import ProductUploadPage from '@/components/ProductUploadPage';
import ProductResultsPage from '@/components/ProductResultsPage';
// Research-mode components (advanced / accessible via Research Mode)
import Dashboard from '@/components/Dashboard';
import MapExplorer from '@/components/MapExplorer';
import AnalyzePanel from '@/components/AnalyzePanel';
import ScenarioLab from '@/components/ScenarioLab';
import ResearchPage from '@/components/ResearchPage';
import type { ModelInfo, DatasetStatus, UploadPredictResult } from '@/lib/api';
import { api } from '@/lib/api';
import {
  Satellite,
  ArrowLeft,
  LayoutDashboard,
  Map,
  Microscope,
  Sliders,
  BarChart3,
  FlaskConical,
  Plus,
  Eye,
  CheckCircle2,
  Cpu,
  Layers,
} from 'lucide-react';

// Product pages: shown by default to ordinary users
type ProductPage = 'landing' | 'upload' | 'results';

// Research pages: hidden behind "Research Mode" toggle
type ResearchPage_ = 'dashboard' | 'map' | 'analyze' | 'scenario' | 'research';

type Page = ProductPage | ResearchPage_;

const RESEARCH_NAV: { id: ResearchPage_; label: string; icon: React.ComponentType<{ size?: number; color?: string }> }[] = [
  { id: 'dashboard', label: 'Overview', icon: LayoutDashboard },
  { id: 'map',       label: 'Spatial Explorer', icon: Map },
  { id: 'analyze',   label: 'Attribution Lab', icon: Microscope },
  { id: 'scenario',  label: 'Sensitivity Simulator', icon: Sliders },
  { id: 'research',  label: 'Benchmark & Validation', icon: BarChart3 },
];

export default function Home() {
  const [page, setPage] = useState<Page>('landing');
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [datasetStatus, setDatasetStatus] = useState<DatasetStatus | null>(null);
  const [apiStatus, setApiStatus] = useState<'checking' | 'online' | 'offline'>('checking');
  const [selectedSample, setSelectedSample] = useState(0);
  const [researchMode, setResearchMode] = useState(false);

  // Analysis state
  const [analysisResult, setAnalysisResult] = useState<UploadPredictResult | null>(null);
  const [beforeFiles, setBeforeFiles] = useState<File[]>([]);
  const [afterFiles, setAfterFiles] = useState<File[]>([]);

  // Boot: check API health
  useEffect(() => {
    (async () => {
      try {
        await api.health();
        setApiStatus('online');
        const [info, ds] = await Promise.all([api.modelInfo(), api.datasetStatus()]);
        setModelInfo(info);
        setDatasetStatus(ds);
      } catch {
        setApiStatus('offline');
      }
    })();
  }, []);

  function handleAnalysisComplete(result: UploadPredictResult, bfs: File[], afs: File[]) {
    setAnalysisResult(result);
    setBeforeFiles(bfs);
    setAfterFiles(afs);
    setPage('results');
  }

  function handleNewAnalysis() {
    setAnalysisResult(null);
    setBeforeFiles([]);
    setAfterFiles([]);
    setPage('upload');
  }

  function enterResearchMode() {
    setResearchMode(true);
    setPage('dashboard');
  }

  function exitResearchMode() {
    setResearchMode(false);
    setPage(analysisResult ? 'results' : 'landing');
  }

  // ── Product-mode pages (Clean, modern SaaS layout) ─────────────────────────

  if (!researchMode) {
    if (page === 'landing') {
      return (
        <LandingPage
          apiStatus={apiStatus}
          onStartAnalysis={() => setPage('upload')}
          onLearnMore={() => setPage('upload')}
          onGoToResearch={enterResearchMode}
        />
      );
    }

    if (page === 'upload') {
      return (
        <div style={{ minHeight: '100vh', background: 'var(--bg-primary)' }}>
          {/* Top Bar */}
          <nav
            style={{
              position: 'sticky',
              top: 0,
              zIndex: 100,
              background: 'rgba(7, 10, 19, 0.85)',
              backdropFilter: 'blur(20px)',
              borderBottom: '1px solid rgba(255, 255, 255, 0.07)',
              padding: '0 36px',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              height: 60,
            }}
          >
            <button
              onClick={() => setPage('landing')}
              style={{
                background: 'none',
                border: 'none',
                cursor: 'pointer',
                padding: 0,
                display: 'flex',
                alignItems: 'center',
                gap: 10,
                color: '#f8fafc',
              }}
            >
              <div
                style={{
                  width: 28,
                  height: 28,
                  borderRadius: 7,
                  background: 'linear-gradient(135deg, #0284c7 0%, #6366f1 100%)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                }}
              >
                <Satellite size={16} color="#ffffff" />
              </div>
              <span style={{ fontSize: 15, fontWeight: 700, letterSpacing: -0.3 }}>
                EcoTwin<span style={{ color: '#38bdf8' }}>·XAI</span>
              </span>
              <span style={{ color: '#475569' }}>/</span>
              <span style={{ fontSize: 13, color: '#94a3b8', fontWeight: 500 }}>Upload Studio</span>
            </button>

            <div style={{ display: 'flex', gap: 12, alignItems: 'center' }}>
              <div
                style={{
                  fontSize: 11,
                  color: apiStatus === 'online' ? '#34d399' : '#fb7185',
                  display: 'flex',
                  alignItems: 'center',
                  gap: 5,
                  padding: '3px 8px',
                  borderRadius: 12,
                  background: apiStatus === 'online' ? 'rgba(16, 185, 129, 0.08)' : 'rgba(244, 63, 94, 0.08)',
                  border: `1px solid ${apiStatus === 'online' ? 'rgba(16, 185, 129, 0.2)' : 'rgba(244, 63, 94, 0.2)'}`,
                }}
              >
                <div style={{ width: 5, height: 5, borderRadius: '50%', background: 'currentColor' }} />
                <span>{apiStatus === 'online' ? 'AI Ready' : 'AI Offline'}</span>
              </div>

              <button
                onClick={enterResearchMode}
                style={{
                  padding: '6px 14px',
                  background: 'rgba(255, 255, 255, 0.04)',
                  border: '1px solid rgba(255, 255, 255, 0.1)',
                  borderRadius: 7,
                  color: '#cbd5e1',
                  fontSize: 12,
                  fontWeight: 500,
                  cursor: 'pointer',
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 6,
                  transition: 'all 0.15s ease',
                }}
              >
                <FlaskConical size={13} color="#38bdf8" />
                <span>Research Mode</span>
              </button>

              {analysisResult && (
                <button
                  onClick={() => setPage('results')}
                  style={{
                    padding: '6px 14px',
                    background: 'rgba(16, 185, 129, 0.1)',
                    border: '1px solid rgba(16, 185, 129, 0.25)',
                    borderRadius: 7,
                    color: '#34d399',
                    fontSize: 12,
                    fontWeight: 600,
                    cursor: 'pointer',
                  }}
                >
                  View Last Results
                </button>
              )}
            </div>
          </nav>
          <ProductUploadPage onResults={handleAnalysisComplete} />
        </div>
      );
    }

    if (page === 'results' && analysisResult && beforeFiles.length > 0) {
      return (
        <div style={{ minHeight: '100vh', background: 'var(--bg-primary)' }}>
          {/* Top Bar */}
          <nav
            style={{
              position: 'sticky',
              top: 0,
              zIndex: 100,
              background: 'rgba(7, 10, 19, 0.85)',
              backdropFilter: 'blur(20px)',
              borderBottom: '1px solid rgba(255, 255, 255, 0.07)',
              padding: '0 36px',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              height: 60,
            }}
          >
            <button
              onClick={() => setPage('landing')}
              style={{
                background: 'none',
                border: 'none',
                cursor: 'pointer',
                padding: 0,
                display: 'flex',
                alignItems: 'center',
                gap: 10,
                color: '#f8fafc',
              }}
            >
              <div
                style={{
                  width: 28,
                  height: 28,
                  borderRadius: 7,
                  background: 'linear-gradient(135deg, #0284c7 0%, #6366f1 100%)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                }}
              >
                <Satellite size={16} color="#ffffff" />
              </div>
              <span style={{ fontSize: 15, fontWeight: 700, letterSpacing: -0.3 }}>
                EcoTwin<span style={{ color: '#38bdf8' }}>·XAI</span>
              </span>
              <span style={{ color: '#475569' }}>/</span>
              <span style={{ fontSize: 13, color: '#94a3b8', fontWeight: 500 }}>Assessment Report</span>
            </button>

            <div style={{ display: 'flex', gap: 14, alignItems: 'center' }}>
              {/* Quick stats in navbar */}
              <div style={{ fontSize: 12, color: '#94a3b8', display: 'flex', gap: 14 }}>
                <span>
                  Change:{' '}
                  <strong style={{ color: '#38bdf8' }}>
                    {analysisResult.stats.change_pct.toFixed(1)}%
                  </strong>
                </span>
                <span>
                  Hotspots:{' '}
                  <strong style={{ color: '#fbbf24' }}>
                    {analysisResult.stats.n_hotspots}
                  </strong>
                </span>
              </div>

              <button
                onClick={() => setPage('upload')}
                style={{
                  padding: '6px 14px',
                  background: 'rgba(56, 189, 248, 0.08)',
                  border: '1px solid rgba(56, 189, 248, 0.25)',
                  borderRadius: 7,
                  color: '#38bdf8',
                  fontSize: 12,
                  fontWeight: 600,
                  cursor: 'pointer',
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 5,
                }}
              >
                <Plus size={13} />
                <span>New Analysis</span>
              </button>

              <button
                onClick={enterResearchMode}
                style={{
                  padding: '6px 14px',
                  background: 'rgba(255, 255, 255, 0.04)',
                  border: '1px solid rgba(255, 255, 255, 0.1)',
                  borderRadius: 7,
                  color: '#cbd5e1',
                  fontSize: 12,
                  fontWeight: 500,
                  cursor: 'pointer',
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 6,
                }}
              >
                <FlaskConical size={13} color="#38bdf8" />
                <span>Research Mode</span>
              </button>
            </div>
          </nav>
          <ProductResultsPage
            result={analysisResult}
            beforeFiles={beforeFiles}
            afterFiles={afterFiles}
            onNewAnalysis={handleNewAnalysis}
          />
        </div>
      );
    }

    // Fallback to landing
    return (
      <LandingPage
        apiStatus={apiStatus}
        onStartAnalysis={() => setPage('upload')}
        onLearnMore={() => setPage('upload')}
        onGoToResearch={enterResearchMode}
      />
    );
  }

  // ── Research Mode (Comprehensive Deep-Dive Interface with Modern Sidebar) ──

  return (
    <div style={{ display: 'flex', minHeight: '100vh', background: 'var(--bg-primary)' }}>
      {/* Sidebar */}
      <aside
        style={{
          width: 230,
          flexShrink: 0,
          background: 'rgba(11, 17, 32, 0.95)',
          borderRight: '1px solid rgba(255, 255, 255, 0.07)',
          display: 'flex',
          flexDirection: 'column',
          padding: '20px 14px',
          position: 'sticky',
          top: 0,
          height: '100vh',
          overflow: 'auto',
        }}
      >
        {/* Brand */}
        <div style={{ marginBottom: 18, padding: '0 6px' }}>
          <button
            onClick={exitResearchMode}
            style={{
              background: 'none',
              border: 'none',
              cursor: 'pointer',
              padding: 0,
              textAlign: 'left',
              width: '100%',
              display: 'flex',
              alignItems: 'center',
              gap: 9,
            }}
          >
            <div
              style={{
                width: 26,
                height: 26,
                borderRadius: 7,
                background: 'linear-gradient(135deg, #0284c7 0%, #6366f1 100%)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
              }}
            >
              <Satellite size={15} color="#ffffff" />
            </div>
            <div>
              <div style={{ fontSize: 14, fontWeight: 800, color: '#f8fafc', letterSpacing: -0.3 }}>
                EcoTwin<span style={{ color: '#38bdf8' }}>·XAI</span>
              </div>
            </div>
          </button>
        </div>

        {/* Back to product button */}
        <button
          onClick={exitResearchMode}
          style={{
            marginBottom: 16,
            padding: '7px 10px',
            background: 'rgba(99, 102, 241, 0.08)',
            border: '1px solid rgba(99, 102, 241, 0.25)',
            borderRadius: 7,
            color: '#a5b4fc',
            fontSize: 11,
            fontWeight: 600,
            cursor: 'pointer',
            display: 'flex',
            alignItems: 'center',
            gap: 6,
            transition: 'all 0.15s ease',
          }}
        >
          <ArrowLeft size={13} />
          <span>Back to Product Mode</span>
        </button>

        {/* Status Chip */}
        <div style={{ marginBottom: 16, padding: '0 4px' }}>
          <div
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 5,
              padding: '3px 8px',
              borderRadius: 12,
              background: apiStatus === 'online' ? 'rgba(16, 185, 129, 0.08)' : 'rgba(244, 63, 94, 0.08)',
              border: `1px solid ${apiStatus === 'online' ? 'rgba(16, 185, 129, 0.2)' : 'rgba(244, 63, 94, 0.2)'}`,
              fontSize: 11,
              color: apiStatus === 'online' ? '#34d399' : '#fb7185',
              fontWeight: 500,
            }}
          >
            <span style={{ width: 5, height: 5, borderRadius: '50%', background: 'currentColor' }} />
            <span>{apiStatus === 'online' ? 'Backend Live' : 'Backend Offline'}</span>
          </div>
        </div>

        {/* Nav Items */}
        <nav style={{ display: 'flex', flexDirection: 'column', gap: 3, flex: 1 }}>
          <div
            style={{
              padding: '0 6px',
              marginBottom: 6,
              fontSize: 10,
              fontWeight: 700,
              letterSpacing: '0.08em',
              textTransform: 'uppercase',
              color: '#64748b',
            }}
          >
            Research Tools
          </div>

          {/* Product upload shortcut */}
          <button
            className={`nav-item${page === 'upload' || page === 'results' ? ' active' : ''}`}
            onClick={() => setPage(analysisResult ? 'results' : 'upload')}
            style={{ fontSize: 13, gap: 10, padding: '8px 12px' }}
          >
            <Satellite size={16} color={page === 'upload' || page === 'results' ? '#38bdf8' : '#64748b'} />
            <span>Analyze Observation</span>
            {analysisResult && (
              <span
                style={{
                  marginLeft: 'auto',
                  width: 6,
                  height: 6,
                  borderRadius: '50%',
                  background: '#34d399',
                  flexShrink: 0,
                }}
              />
            )}
          </button>

          {RESEARCH_NAV.map((item) => {
            const Icon = item.icon;
            const isActive = page === item.id;
            return (
              <button
                key={item.id}
                className={`nav-item${isActive ? ' active' : ''}`}
                onClick={() => setPage(item.id)}
                style={{ fontSize: 13, gap: 10, padding: '8px 12px' }}
              >
                <Icon size={16} color={isActive ? '#38bdf8' : '#64748b'} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Model info footer card */}
        {modelInfo && (
          <div
            style={{
              marginTop: 12,
              padding: '10px 12px',
              background: 'rgba(255, 255, 255, 0.02)',
              borderRadius: 8,
              border: '1px solid rgba(255, 255, 255, 0.05)',
              fontSize: 11,
            }}
          >
            <div style={{ color: '#64748b', fontWeight: 600, letterSpacing: '0.04em', textTransform: 'uppercase', fontSize: 10 }}>
              FROZEN MODEL
            </div>
            <div style={{ color: '#f8fafc', fontWeight: 600, marginTop: 2 }}>{modelInfo.model_name}</div>
            <div style={{ color: '#94a3b8', fontSize: 10, marginTop: 2 }}>
              Threshold: {modelInfo.threshold.toFixed(2)} • 4 Bands
            </div>
          </div>
        )}
      </aside>

      {/* Main Content Area */}
      <main style={{ flex: 1, overflow: 'auto', minHeight: '100vh' }}>
        {page === 'upload' && (
          <ProductUploadPage onResults={(r, b, a) => handleAnalysisComplete(r, b, a)} />
        )}
        {page === 'results' && analysisResult && beforeFiles.length > 0 && (
          <ProductResultsPage
            result={analysisResult}
            beforeFiles={beforeFiles}
            afterFiles={afterFiles}
            onNewAnalysis={handleNewAnalysis}
          />
        )}
        {page === 'dashboard' && (
          <Dashboard
            modelInfo={modelInfo}
            datasetStatus={datasetStatus}
            apiStatus={apiStatus}
            onNavigate={(p) => setPage(p)}
            selectedSample={selectedSample}
            onSampleChange={setSelectedSample}
          />
        )}
        {page === 'map' && (
          <MapExplorer
            selectedSample={selectedSample}
            onSampleChange={setSelectedSample}
          />
        )}
        {page === 'analyze' && (
          <AnalyzePanel
            selectedSample={selectedSample}
            onSampleChange={setSelectedSample}
          />
        )}
        {page === 'scenario' && <ScenarioLab selectedSample={selectedSample} />}
        {page === 'research' && <ResearchPage />}
      </main>
    </div>
  );
}
