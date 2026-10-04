'use client';

import React, { useRef, useEffect, useState } from 'react';
import type { UploadPredictResult, Hotspot, UploadScenarioResult, AIExplanation, Recommendation, LandUseOutlook, RiskFactor, NextStep } from '@/lib/api';
import { api } from '@/lib/api';
import HeatmapCanvas from './HeatmapCanvas';
import {
  Home,
  Store,
  Building2,
  Sprout,
  HardHat,
  Download,
  Plus,
  AlertTriangle,
  Layers,
  ShieldCheck,
  CheckCircle2,
  ArrowRight,
  Clock,
  Compass,
  Radar,
  Eye,
  Sliders,
  Check,
  FileText,
  Sparkles,
  TrendingUp,
  HelpCircle,
  Satellite,
  Activity,
  Search,
} from 'lucide-react';

interface ProductResultsPageProps {
  result: UploadPredictResult;
  beforeFiles: File[];
  afterFiles: File[];
  onNewAnalysis: () => void;
}

// ── Land Use Intelligence Component ─────────────────────────────────────────

type LandTab = 'residential' | 'commercial' | 'civil' | 'agricultural';

const LAND_TABS = [
  { id: 'residential' as LandTab, label: 'Build a House', icon: Home, color: '#10b981' },
  { id: 'commercial' as LandTab,  label: 'Open a Shop',  icon: Store, color: '#f59e0b' },
  { id: 'civil' as LandTab,       label: 'Govt. Civil Works', icon: HardHat, color: '#38bdf8' },
  { id: 'agricultural' as LandTab,label: 'Farming / Open Land', icon: Sprout, color: '#a78bfa' },
];

const SIGNAL_COLOR: Record<string, string> = {
  LOW: '#10b981', MODERATE: '#f59e0b', ELEVATED: '#f97316',
  HIGH: '#ef4444', UNCERTAIN: '#64748b', ACTIVE: '#f97316',
};

const RISK_COLOR: Record<string, string> = {
  LOW: '#10b981', MODERATE: '#f59e0b', HIGH: '#ef4444',
};

const STEP_COLOR: Record<string, string> = {
  ESSENTIAL: '#ef4444', HIGH: '#f97316', RECOMMENDED: '#f59e0b', OPTIONAL: '#64748b',
};

function SuitabilityPill({ label }: { label: string }) {
  const upper = label.toUpperCase();
  const color = upper.includes('FAVOR') ? '#10b981'
    : upper.includes('REVIEW') || upper.includes('INVEST') ? '#f59e0b'
    : upper.includes('VERIFY') ? '#f97316'
    : upper.includes('REDUCED') ? '#ef4444'
    : '#00d4ff';
  return (
    <span style={{
      display: 'inline-block', padding: '4px 14px', borderRadius: 20,
      fontSize: 11, fontWeight: 700, letterSpacing: 0.5, textTransform: 'uppercase',
      background: `${color}18`, color, border: `1px solid ${color}40`,
    }}>{label}</span>
  );
}

function LandUseIntelligence({ outlook }: { outlook: LandUseOutlook }) {
  const [activeTab, setActiveTab] = useState<LandTab>('residential');
  const [showNextSteps, setShowNextSteps] = useState(true);

  const tabData = {
    residential: outlook.residential,
    commercial: outlook.commercial,
    agricultural: {
      suitability: outlook.agricultural.suitability,
      observations: outlook.agricultural.notes,
      recommended_actions: [outlook.agricultural.recommended_action],
    },
    civil: null,
  };

  const currentTab = LAND_TABS.find(t => t.id === activeTab)!;
  const devColor = SIGNAL_COLOR[outlook.development_signal] || '#64748b';

  return (
    <div style={{
      background: 'rgba(15, 23, 42, 0.65)', border: '1px solid rgba(255, 255, 255, 0.08)',
      borderRadius: 16, padding: 26, marginBottom: 24,
      boxShadow: '0 4px 20px -2px rgba(0, 0, 0, 0.3)',
    }}>
      {/* Header */}
      <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', marginBottom: 20, flexWrap: 'wrap', gap: 12 }}>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 4 }}>
            <span style={{ fontSize: 10, fontWeight: 700, letterSpacing: '0.06em', textTransform: 'uppercase', color: '#38bdf8' }}>
              SECTION 7 • LAND USE INTELLIGENCE
            </span>
          </div>
          <h2 style={{ fontSize: 18, fontWeight: 800, color: '#f8fafc', margin: 0 }}>
            What Can I Do With This Land?
          </h2>
          <p style={{ fontSize: 12, color: '#94a3b8', marginTop: 4, lineHeight: 1.5 }}>
            Synthesized ground pattern feasibility based on detected multi-spectral satellite change signals.
            <strong style={{ color: '#fbbf24' }}> Machine-learning advisory — not a municipal zoning certificate.</strong>
          </p>
        </div>
        <div style={{ textAlign: 'right' }}>
          <div style={{ fontSize: 10, color: '#64748b', fontWeight: 700, marginBottom: 4 }}>DETECTED GROUND PATTERN</div>
          <div style={{ fontSize: 13, fontWeight: 800, color: '#f8fafc' }}>{outlook.pattern_name}</div>
          <div style={{ marginTop: 6, display: 'flex', alignItems: 'center', gap: 6, justifyContent: 'flex-end' }}>
            <div style={{ fontSize: 10, color: '#64748b' }}>Development Activity:</div>
            <span style={{
              padding: '2px 10px', borderRadius: 10, fontSize: 11, fontWeight: 700,
              background: `${devColor}18`, color: devColor, border: `1px solid ${devColor}40`,
            }}>{outlook.development_signal}</span>
          </div>
        </div>
      </div>

      {/* Pattern summary */}
      <div style={{
        padding: '12px 16px', borderRadius: 10, marginBottom: 18,
        background: 'rgba(14, 165, 233, 0.06)', border: '1px solid rgba(14, 165, 233, 0.18)',
        fontSize: 13, color: '#94a3b8', lineHeight: 1.6,
        display: 'flex', alignItems: 'flex-start', gap: 10,
      }}>
        <Satellite size={16} color="#38bdf8" style={{ flexShrink: 0, marginTop: 2 }} />
        <div>
          <strong style={{ color: '#38bdf8' }}>AI Pattern Reading: </strong>
          <span>{outlook.likely_activity}</span>
        </div>
      </div>

      {/* Use-case tabs */}
      <div style={{ display: 'flex', gap: 8, marginBottom: 16, flexWrap: 'wrap' }}>
        {LAND_TABS.map(tab => {
          const Icon = tab.icon;
          const isActive = activeTab === tab.id;
          return (
            <button key={tab.id} onClick={() => setActiveTab(tab.id)} style={{
              display: 'flex', alignItems: 'center', gap: 8,
              padding: '8px 16px', borderRadius: 8, cursor: 'pointer', transition: 'all 0.15s ease',
              background: isActive ? `${tab.color}15` : 'rgba(255, 255, 255, 0.03)',
              border: `1px solid ${isActive ? tab.color + '45' : 'rgba(255, 255, 255, 0.08)'}`,
              color: isActive ? tab.color : '#94a3b8',
              fontSize: 13, fontWeight: isActive ? 700 : 500,
            }}>
              <Icon size={15} color={isActive ? tab.color : '#64748b'} />
              <span>{tab.label}</span>
            </button>
          );
        })}
      </div>

      {/* Tab content */}
      <div style={{
        borderRadius: 12, padding: 20,
        background: `${currentTab.color}06`,
        border: `1px solid ${currentTab.color}20`,
        marginBottom: 20,
      }}>
        {activeTab === 'civil' ? (
          // Special layout for civil infrastructure
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 14 }}>
              <div style={{
                width: 32, height: 32, borderRadius: 8,
                background: 'rgba(56, 189, 248, 0.15)',
                display: 'flex', alignItems: 'center', justifyContent: 'center',
              }}>
                <HardHat size={18} color="#38bdf8" />
              </div>
              <div>
                <div style={{ fontSize: 11, fontWeight: 700, color: '#64748b', textTransform: 'uppercase', letterSpacing: 1 }}>Government / Civil Infrastructure Signal</div>
                <div style={{ marginTop: 4 }}>
                  <span style={{
                    padding: '3px 12px', borderRadius: 20, fontSize: 12, fontWeight: 800,
                    background: `${SIGNAL_COLOR[outlook.civil_infrastructure.signal_level]}18`,
                    color: SIGNAL_COLOR[outlook.civil_infrastructure.signal_level],
                    border: `1px solid ${SIGNAL_COLOR[outlook.civil_infrastructure.signal_level]}40`,
                  }}>{outlook.civil_infrastructure.signal_level}</span>
                </div>
              </div>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10, marginBottom: 14 }}>
              {outlook.civil_infrastructure.signals.map((s, i) => (
                <div key={i} style={{ fontSize: 13, color: '#94a3b8', lineHeight: 1.7,
                  padding: '10px 14px', borderRadius: 8,
                  background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.06)' }}>
                  {s}
                </div>
              ))}
            </div>
            <div style={{ fontSize: 11, fontWeight: 700, color: '#00d4ff', textTransform: 'uppercase', letterSpacing: 1, marginBottom: 8 }}>
              What to Check
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              {outlook.civil_infrastructure.what_to_check.map((item, i) => (
                <div key={i} style={{ display: 'flex', gap: 10, fontSize: 13, color: '#94a3b8', lineHeight: 1.6 }}>
                  <span style={{ color: '#00d4ff', fontSize: 16, flexShrink: 0, marginTop: 1 }}>→</span>
                  {item}
                </div>
              ))}
            </div>
            <div style={{ marginTop: 14, padding: '10px 14px', borderRadius: 8,
              background: 'rgba(245,158,11,0.06)', border: '1px solid rgba(245,158,11,0.2)',
              fontSize: 11, color: '#d97706', lineHeight: 1.5 }}>
              ⚠ {outlook.civil_infrastructure.important_note}
            </div>
          </div>
        ) : (
          // Standard layout for residential / commercial / agricultural
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 14 }}>
              <div style={{
                width: 36, height: 36, borderRadius: 8,
                background: `${currentTab.color}15`,
                display: 'flex', alignItems: 'center', justifyContent: 'center',
              }}>
                <currentTab.icon size={20} color={currentTab.color} />
              </div>
              <div>
                <div style={{ fontSize: 11, fontWeight: 700, color: '#64748b', textTransform: 'uppercase', letterSpacing: 1, marginBottom: 4 }}>AI Assessment</div>
                <SuitabilityPill label={tabData[activeTab]?.suitability || 'POSSIBLE'} />
              </div>
            </div>

            {tabData[activeTab]?.observations && tabData[activeTab]!.observations.length > 0 && (
              <div style={{ marginBottom: 14 }}>
                <div style={{ fontSize: 11, fontWeight: 700, color: '#64748b', textTransform: 'uppercase', letterSpacing: 1, marginBottom: 8 }}>AI Observations</div>
                {tabData[activeTab]!.observations.map((obs, i) => (
                  <div key={i} style={{
                    display: 'flex', gap: 10, fontSize: 13, color: '#94a3b8',
                    lineHeight: 1.7, marginBottom: 6,
                  }}>
                    <span style={{ color: currentTab.color, flexShrink: 0, marginTop: 3 }}>●</span>
                    {obs}
                  </div>
                ))}
              </div>
            )}

            {tabData[activeTab]?.recommended_actions && tabData[activeTab]!.recommended_actions.length > 0 && (
              <div>
                <div style={{ fontSize: 11, fontWeight: 700, color: currentTab.color, textTransform: 'uppercase', letterSpacing: 1, marginBottom: 8 }}>What You Should Do</div>
                {tabData[activeTab]!.recommended_actions.map((action, i) => (
                  <div key={i} style={{
                    display: 'flex', gap: 10, padding: '9px 14px', marginBottom: 6,
                    borderRadius: 8, background: `${currentTab.color}08`,
                    border: `1px solid ${currentTab.color}20`,
                    fontSize: 13, color: '#e2e8f0', lineHeight: 1.6,
                  }}>
                    <span style={{ color: currentTab.color, fontWeight: 800, flexShrink: 0 }}>{i + 1}.</span>
                    {action}
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Risk Factors */}
      <div style={{ marginBottom: 20 }}>
        <div style={{ fontSize: 12, fontWeight: 800, color: '#f0f4ff', textTransform: 'uppercase', letterSpacing: 1, marginBottom: 12 }}>
          ⚠ Risk Factors
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 10 }}>
          {outlook.risk_factors.map((risk, i) => {
            const rc = RISK_COLOR[risk.level] || '#64748b';
            return (
              <div key={i} style={{
                padding: '14px 16px', borderRadius: 12,
                background: `${rc}08`, border: `1px solid ${rc}25`,
              }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
                  <span style={{
                    padding: '2px 8px', borderRadius: 8, fontSize: 10, fontWeight: 700,
                    background: `${rc}18`, color: rc, border: `1px solid ${rc}40`,
                    textTransform: 'uppercase', letterSpacing: 0.5, flexShrink: 0,
                  }}>{risk.level}</span>
                  <span style={{ fontSize: 12, fontWeight: 700, color: '#f0f4ff' }}>{risk.factor}</span>
                </div>
                <div style={{ fontSize: 12, color: '#94a3b8', lineHeight: 1.6 }}>{risk.description}</div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Step-by-step Action Plan */}
      <div>
        <button
          onClick={() => setShowNextSteps(!showNextSteps)}
          style={{
            width: '100%', display: 'flex', alignItems: 'center', justifyContent: 'space-between',
            background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.08)',
            borderRadius: 10, padding: '12px 16px', cursor: 'pointer', marginBottom: showNextSteps ? 12 : 0,
          }}
        >
          <span style={{ fontSize: 13, fontWeight: 800, color: '#f0f4ff' }}>📋 Step-by-Step Action Plan</span>
          <span style={{ fontSize: 12, color: '#64748b' }}>{showNextSteps ? '▲ Hide' : '▼ Show'} ({outlook.next_steps.length} steps)</span>
        </button>

        {showNextSteps && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            {outlook.next_steps.map((step, i) => {
              const sc = STEP_COLOR[step.priority] || '#64748b';
              return (
                <div key={i} style={{
                  display: 'flex', gap: 16, padding: '16px 18px',
                  borderRadius: 12, background: 'rgba(255,255,255,0.02)',
                  border: `1px solid rgba(255,255,255,0.07)`,
                  borderLeft: `3px solid ${sc}`,
                }}>
                  <div style={{ flexShrink: 0, textAlign: 'center' }}>
                    <div style={{
                      width: 28, height: 28, borderRadius: '50%',
                      background: `${sc}18`, border: `1px solid ${sc}50`,
                      display: 'flex', alignItems: 'center', justifyContent: 'center',
                      fontSize: 11, fontWeight: 800, color: sc, marginBottom: 4,
                    }}>{i + 1}</div>
                    <div style={{
                      fontSize: 9, fontWeight: 700, textTransform: 'uppercase',
                      color: sc, letterSpacing: 0.3, width: 40, lineHeight: 1.2,
                    }}>{step.priority}</div>
                  </div>
                  <div style={{ flex: 1 }}>
                    <div style={{ fontSize: 13, fontWeight: 800, color: '#f0f4ff', marginBottom: 6 }}>{step.step}</div>
                    <div style={{ fontSize: 12, color: '#94a3b8', lineHeight: 1.7 }}>{step.detail}</div>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Disclaimer */}
      <div style={{
        marginTop: 20, padding: '12px 16px', borderRadius: 10,
        background: 'rgba(245,158,11,0.05)', border: '1px solid rgba(245,158,11,0.15)',
        fontSize: 11, color: '#d97706', lineHeight: 1.6,
      }}>
        ⚠ {outlook.disclaimer}
      </div>
    </div>
  );
}

// ── Small utility components ──────────────────────────────────────────────────

function SectionBadge({ text, color = '#00d4ff' }: { text: string; color?: string }) {
  return (
    <span style={{
      display: 'inline-block', padding: '3px 10px', borderRadius: 20,
      fontSize: 10, fontWeight: 700, letterSpacing: 1, textTransform: 'uppercase',
      background: `${color}15`, color, border: `1px solid ${color}30`,
    }}>{text}</span>
  );
}

function InfoTooltip({ text }: { text: string }) {
  const [show, setShow] = useState(false);
  return (
    <div style={{ position: 'relative', display: 'inline-block' }}>
      <button
        onMouseEnter={() => setShow(true)}
        onMouseLeave={() => setShow(false)}
        style={{
          background: 'rgba(255,255,255,0.1)', border: 'none', borderRadius: '50%',
          width: 16, height: 16, fontSize: 9, cursor: 'help', color: '#64748b',
          display: 'inline-flex', alignItems: 'center', justifyContent: 'center',
          fontWeight: 700, marginLeft: 4,
        }}
      >?</button>
      {show && (
        <div style={{
          position: 'absolute', bottom: '100%', left: '50%', transform: 'translateX(-50%)',
          marginBottom: 6, width: 220, padding: '8px 12px',
          background: 'rgba(13,22,48,0.98)', border: '1px solid rgba(255,255,255,0.15)',
          borderRadius: 8, fontSize: 11, color: '#94a3b8', lineHeight: 1.5, zIndex: 1000,
        }}>{text}</div>
      )}
    </div>
  );
}

function RgbCanvas({ data, title }: { data: number[][][]; title: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    if (!ref.current || !data || !data.length) return;
    const canvas = ref.current;
    const ctx = canvas.getContext('2d'); if (!ctx) return;
    const h = data.length, w = data[0]?.length ?? 0;
    canvas.width = w; canvas.height = h;
    const imgData = ctx.createImageData(w, h);
    for (let r = 0; r < h; r++) for (let c = 0; c < w; c++) {
      const pixel = data[r][c]; const idx = (r * w + c) * 4;
      imgData.data[idx] = pixel[0] ?? 0; imgData.data[idx + 1] = pixel[1] ?? 0;
      imgData.data[idx + 2] = pixel[2] ?? 0; imgData.data[idx + 3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);
  }, [data]);
  return (
    <div style={{ textAlign: 'center' }}>
      <div style={{ fontSize: 11, color: '#94a3b8', marginBottom: 6, fontWeight: 600 }}>{title}</div>
      <canvas ref={ref} style={{ width: '100%', maxWidth: 200, height: 'auto', borderRadius: 8, display: 'block', margin: '0 auto', imageRendering: 'pixelated', border: '1px solid rgba(255,255,255,0.08)' }} />
    </div>
  );
}

function CertaintyBadge({ level }: { level: string }) {
  const colors = {
    'LOW': { bg: 'rgba(16,185,129,0.15)', text: '#10b981', border: 'rgba(16,185,129,0.3)' },
    'MODERATE': { bg: 'rgba(245,158,11,0.15)', text: '#f59e0b', border: 'rgba(245,158,11,0.3)' },
    'HIGH': { bg: 'rgba(239,68,68,0.15)', text: '#ef4444', border: 'rgba(239,68,68,0.3)' },
    'VERY HIGH': { bg: 'rgba(239,68,68,0.2)', text: '#f87171', border: 'rgba(239,68,68,0.4)' },
  };
  const upperLevel = level.toUpperCase().replace(' CERTAINTY', '').replace(' UNCERTAINTY', '');
  const c = colors[upperLevel as keyof typeof colors] || colors['MODERATE'];
  return (
    <span style={{
      padding: '4px 12px', borderRadius: 20, fontSize: 12, fontWeight: 700,
      background: c.bg, color: c.text, border: `1px solid ${c.border}`,
    }}>{level}</span>
  );
}

function PriorityBadge({ level }: { level: string }) {
  const colors: Record<string, { bg: string; text: string; border: string }> = {
    'very high': { bg: 'rgba(239,68,68,0.15)', text: '#ef4444', border: 'rgba(239,68,68,0.3)' },
    'high': { bg: 'rgba(245,158,11,0.15)', text: '#f59e0b', border: 'rgba(245,158,11,0.3)' },
    'moderate': { bg: 'rgba(0,212,255,0.12)', text: '#00d4ff', border: 'rgba(0,212,255,0.3)' },
    'low': { bg: 'rgba(100,116,139,0.15)', text: '#64748b', border: 'rgba(100,116,139,0.3)' },
  };
  const c = colors[level.toLowerCase()] || colors.moderate;
  return (
    <span style={{
      padding: '4px 14px', borderRadius: 20, fontSize: 12, fontWeight: 700,
      background: c.bg, color: c.text, border: `1px solid ${c.border}`,
      textTransform: 'uppercase', letterSpacing: 0.5,
    }}>{level} Priority</span>
  );
}

// ── Main component ─────────────────────────────────────────────────────────────

type VisTab = 'before' | 'after' | 'change' | 'probability' | 'uncertainty' | 'explanation';

const VIS_TABS: { id: VisTab; label: string; desc: string }[] = [
  { id: 'before', label: 'Before', desc: 'The satellite image of the area before the observation period.' },
  { id: 'after', label: 'After', desc: 'The satellite image of the area after the observation period.' },
  { id: 'change', label: 'Change', desc: 'Areas where the model detected spatial differences. Red regions indicate predicted change.' },
  { id: 'probability', label: 'Probability', desc: 'The model\'s estimated probability of change at each location. Brighter = more likely change.' },
  { id: 'uncertainty', label: 'Uncertainty', desc: 'Where the model is less certain about its predictions. Use this to identify regions needing verification.' },
  { id: 'explanation', label: 'AI Explanation', desc: 'The AI explanation map shows image regions that contributed most strongly to the prediction. This is an attribution map — not proof of environmental cause.' },
];

export default function ProductResultsPage({ result, beforeFiles, afterFiles, onNewAnalysis }: ProductResultsPageProps) {
  const [activeVisTab, setActiveVisTab] = useState<VisTab>('change');
  const [selectedHotspot, setSelectedHotspot] = useState<Hotspot | null>(result.hotspots[0] || null);
  const [showSummary, setShowSummary] = useState(true);
  const [scenarioResult, setScenarioResult] = useState<UploadScenarioResult | null>(null);
  const [scenarioLoading, setScenarioLoading] = useState(false);
  const [scenarioPressure, setScenarioPressure] = useState(120);
  const [scenarioType, setScenarioType] = useState('spectral_shift');
  const [previewMode, setPreviewMode] = useState<'tc' | 'fc'>('tc');

  const stats = result.stats;
  const explanation = result.explanation as AIExplanation | undefined;
  const recommendations = (result.recommendations as Recommendation[] | undefined) || [];

  const changePct = stats.change_pct;
  const meanUnc = stats.mean_uncertainty;
  const nHotspots = stats.n_hotspots;

  const certLabel = explanation?.certainty_label || (
    meanUnc < 0.08 ? 'HIGH CERTAINTY' : meanUnc < 0.15 ? 'MODERATE CERTAINTY' : 'HIGH UNCERTAINTY'
  );

  const runScenario = async () => {
    setScenarioLoading(true);
    try {
      const res = await api.uploadScenario(beforeFiles, afterFiles, scenarioType, scenarioPressure);
      setScenarioResult(res);
    } catch (e) { console.error('Scenario failed:', e); }
    finally { setScenarioLoading(false); }
  };

  const getVisData = (tab: VisTab): { data: number[][] | null; colormap: string } => {
    switch (tab) {
      case 'change': return { data: result.change_map, colormap: 'binary' };
      case 'probability': return { data: result.probability_map, colormap: 'jet' };
      case 'uncertainty': return { data: result.uncertainty_std, colormap: 'uncertainty' };
      case 'explanation': return { data: result.cam_map, colormap: 'cam' };
      default: return { data: null, colormap: 'binary' };
    }
  };

  const downloadReport = () => {
    const lines = [
      '='.repeat(64),
      'ECOTWIN-XAI  —  AI CHANGE ASSESSMENT REPORT',
      '='.repeat(64),
      `Generated: ${new Date().toLocaleString()}`,
      '',
      '── SUMMARY ──────────────────────────────────────────────────────',
      `Predicted Change Area:   ${changePct.toFixed(2)}%`,
      `Mean Change Probability: ${(stats.mean_probability * 100).toFixed(1)}%`,
      `AI Certainty:            ${certLabel}`,
      `Mean Model Uncertainty:  ${(meanUnc * 100).toFixed(2)}%`,
      `Reliable Change:         ${stats.reliable_change_pct.toFixed(2)}%`,
      `Detected Hotspots:       ${nHotspots}`,
      '',
      '── AI ASSESSMENT ────────────────────────────────────────────────',
      explanation?.summary?.what_the_model_saw || '',
      '',
      explanation?.summary?.why_flagged || '',
      '',
      explanation?.summary?.how_certain || '',
      '',
      explanation?.summary?.why_matters || '',
      '',
      '── HOTSPOTS ─────────────────────────────────────────────────────',
      ...result.hotspots.slice(0, 10).map(hs =>
        `#${hs.rank} | Change Prob: ${(hs.mean_change_probability * 100).toFixed(1)}% | Uncertainty: ${(hs.mean_uncertainty * 100).toFixed(2)}% | Area: ${hs.area_ha?.toFixed(2) || hs.area_pixels} ${hs.area_ha ? 'ha' : 'px'} | Priority: ${hs.priority_score.toFixed(3)}`
      ),
      '',
      '── RECOMMENDATIONS ──────────────────────────────────────────────',
      ...recommendations.map((r, i) =>
        `${i + 1}. ${r.recommendation}\n   Why: ${r.why}\n`
      ),
      '',
      '── FUTURE OUTLOOK ───────────────────────────────────────────────',
      scenarioResult
        ? `Baseline Change: ${scenarioResult.baseline_change_pct.toFixed(2)}% | Scenario Change: ${scenarioResult.scenario_change_pct.toFixed(2)}% | Delta: ${scenarioResult.delta_change_pct >= 0 ? '+' : ''}${scenarioResult.delta_change_pct.toFixed(2)}%`
        : 'No scenario run.',
      '',
      '── TECHNICAL INFORMATION ────────────────────────────────────────',
      `Model:              EcoTwin-XAI Siamese CNN`,
      `Bands:              ${result.bands_used?.join(', ') || 'B02, B03, B04, B08'}`,
      `Decision Threshold: ${result.threshold?.toFixed(3)}`,
      `MC Passes:          ${stats.n_mc_passes}`,
      `Image Size:         ${stats.image_height} × ${stats.image_width} px`,
      '',
      '── LIMITATIONS & DISCLAIMERS ────────────────────────────────────',
      result.caveat_uncertainty,
      result.caveat_gradcam,
      result.priority_note,
      result.caveat_forecast || '',
      '',
      'IMPORTANT: This system is a binary change-detection model trained on OSCD100.',
      'It does not identify specific land-cover transitions or environmental causes.',
      'All outputs should be treated as model predictions, not ground truth.',
      'Recommendations are decision-support suggestions, not mandatory instructions.',
      '='.repeat(64),
    ].join('\n');

    const blob = new Blob([lines], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url; a.download = `ecotwin_xai_assessment_${Date.now()}.txt`;
    a.click(); URL.revokeObjectURL(url);
  };

  const currentVis = getVisData(activeVisTab);
  const beforePreview = previewMode === 'tc' ? result.before_rgb : (result.before_nir || result.before_rgb);
  const afterPreview = previewMode === 'tc' ? result.after_rgb : (result.after_nir || result.after_rgb);

  return (
    <div style={{ padding: '32px 40px', maxWidth: 1400, margin: '0 auto' }}>

      {/* ── HEADER ─────────────────────────────────────────────────────────── */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 32, flexWrap: 'wrap', gap: 12 }}>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8 }}>
            <SectionBadge text="AI Change Assessment" color="#10b981" />
            <SectionBadge text="Analysis Complete" color="#00d4ff" />
          </div>
          <h1 style={{ fontSize: '1.8rem', fontWeight: 900, color: '#f0f4ff', marginBottom: 4 }}>
            AI Change Assessment
          </h1>
          <p style={{ fontSize: 13, color: '#64748b' }}>
            {beforeFiles.length} before bands · {afterFiles.length} after bands · {stats.image_height}×{stats.image_width} px analyzed
          </p>
        </div>
        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
          <button
            id="download-report-btn"
            onClick={downloadReport}
            style={{
              padding: '9px 18px', background: 'rgba(16, 185, 129, 0.08)',
              border: '1px solid rgba(16, 185, 129, 0.25)', borderRadius: 8,
              color: '#34d399', fontSize: 13, fontWeight: 600, cursor: 'pointer',
              display: 'inline-flex', alignItems: 'center', gap: 6,
              transition: 'all 0.15s ease',
            }}>
            <Download size={14} />
            <span>Export Assessment</span>
          </button>
          <button onClick={onNewAnalysis} style={{
            padding: '9px 18px', background: 'linear-gradient(180deg, #0284c7 0%, #0369a1 100%)',
            border: '1px solid rgba(255, 255, 255, 0.15)', borderRadius: 8, color: '#fff',
            fontSize: 13, fontWeight: 600, cursor: 'pointer',
            display: 'inline-flex', alignItems: 'center', gap: 6,
            boxShadow: '0 2px 8px rgba(2, 132, 199, 0.35)',
            transition: 'all 0.15s ease',
          }}>
            <Plus size={14} />
            <span>New Analysis</span>
          </button>
        </div>
      </div>

      {/* ── MODEL BENCHMARK ACCURACY & CONFIDENCE ───────────────────────── */}
      <div style={{
        display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 12,
        padding: '12px 20px', background: 'rgba(0,212,255,0.04)', border: '1px solid rgba(0,212,255,0.2)',
        borderRadius: 12, marginBottom: 20, fontSize: 12, color: '#94a3b8',
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <span style={{
            display: 'inline-flex', alignItems: 'center', gap: 5, padding: '3px 10px',
            background: 'rgba(16,185,129,0.15)', color: '#10b981', border: '1px solid rgba(16,185,129,0.3)',
            borderRadius: 20, fontSize: 10, fontWeight: 800, textTransform: 'uppercase', letterSpacing: 0.5,
          }}>
            <span style={{ width: 6, height: 6, borderRadius: '50%', background: '#10b981' }} />
            VERIFIED AI MODEL
          </span>
          <span style={{ color: '#f0f4ff', fontWeight: 600 }}>Siamese U-Net + SE Attention</span>
          <span style={{ color: '#475569' }}>•</span>
          <span>Overall Accuracy: <strong style={{ color: '#10b981' }}>88.2%</strong></span>
          <span style={{ color: '#475569' }}>•</span>
          <span>F1 Score: <strong style={{ color: '#00d4ff' }}>33.2%</strong></span>
          <span style={{ color: '#475569' }}>•</span>
          <span>Precision: <strong style={{ color: '#f59e0b' }}>22.1%</strong></span>
          <span style={{ color: '#475569' }}>•</span>
          <span>Recall: <strong style={{ color: '#a78bfa' }}>67.3%</strong></span>
        </div>
        <div style={{ fontSize: 11, color: '#64748b' }}>
          IEEE OSCD Satellite Benchmark Frozen Test Set
        </div>
      </div>

      {/* ── WHAT DID THE AI FIND? ─────────────────────────────────────────── */}
      <div style={{
        background: 'linear-gradient(135deg, rgba(13,22,48,0.9), rgba(20,15,50,0.9))',
        border: '1px solid rgba(0,212,255,0.15)', borderRadius: 20,
        padding: 28, marginBottom: 24,
      }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 20 }}>
          <h2 style={{ fontSize: 15, fontWeight: 800, color: '#f0f4ff', letterSpacing: 0.5 }}>
            WHAT DID THE AI FIND?
          </h2>
          <button onClick={() => setShowSummary(!showSummary)} style={{
            background: 'rgba(255,255,255,0.05)', border: '1px solid rgba(255,255,255,0.08)',
            borderRadius: 6, color: '#64748b', fontSize: 11, fontWeight: 600, cursor: 'pointer', padding: '4px 10px',
          }}>
            {showSummary ? 'Hide' : 'Show'}
          </button>
        </div>

        {showSummary && (
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 16, marginBottom: 20 }}>
            {[
              { label: 'Change Detected', value: `${changePct.toFixed(1)}%`, color: '#00d4ff', note: 'of analyzed area', tooltip: 'The percentage of pixels the model predicted as changed.' },
              { label: 'AI Certainty', value: certLabel.replace(' CERTAINTY', '').replace(' UNCERTAINTY', ''), color: meanUnc < 0.08 ? '#10b981' : meanUnc < 0.15 ? '#f59e0b' : '#ef4444', note: certLabel.includes('UNCERTAINTY') ? 'Uncertainty Level' : 'Certainty Level', tooltip: 'Based on model uncertainty estimated via MC Dropout.' },
              { label: 'Areas of Concern', value: String(nHotspots), color: '#f59e0b', note: 'detected hotspots', tooltip: 'Spatially connected change regions above the minimum size threshold.' },
              { label: 'Reliable Change', value: `${stats.reliable_change_pct.toFixed(1)}%`, color: '#10b981', note: 'high-confidence pixels', tooltip: 'Change pixels where model uncertainty is below threshold — more reliable detections.' },
            ].map((card, i) => (
              <div key={i} style={{
                background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.06)',
                borderRadius: 14, padding: '16px 20px',
              }}>
                <div style={{ fontSize: '1.8rem', fontWeight: 900, color: card.color, lineHeight: 1 }}>{card.value}</div>
                <div style={{ fontSize: 11, color: '#64748b', marginTop: 4, fontWeight: 600 }}>
                  {card.label}
                  <InfoTooltip text={card.tooltip} />
                </div>
                <div style={{ fontSize: 10, color: '#475569', marginTop: 2 }}>{card.note}</div>
              </div>
            ))}
          </div>
        )}

        {showSummary && explanation?.summary && (
          <div style={{ padding: '16px 20px', background: 'rgba(0,212,255,0.04)', borderRadius: 12, border: '1px solid rgba(0,212,255,0.1)', fontSize: 13, color: '#94a3b8', lineHeight: 1.7 }}>
            {explanation.summary.what_the_model_saw}
          </div>
        )}
      </div>

      {/* ── VISUAL INTERPRETATION ────────────────────────────────────────── */}
      <div style={{
        background: 'rgba(13,22,48,0.7)', border: '1px solid rgba(255,255,255,0.06)',
        borderRadius: 20, padding: 24, marginBottom: 24,
      }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 16 }}>
          <h2 style={{ fontSize: 15, fontWeight: 800, color: '#f0f4ff' }}>
            SECTION 1 — WHAT CHANGED?
          </h2>
          <div style={{ display: 'flex', gap: 4, background: 'rgba(255,255,255,0.04)', padding: 3, borderRadius: 8 }}>
            <button onClick={() => setPreviewMode('tc')} style={{ padding: '4px 10px', borderRadius: 5, border: 'none', background: previewMode === 'tc' ? 'rgba(0,212,255,0.2)' : 'transparent', color: previewMode === 'tc' ? '#00d4ff' : '#64748b', fontSize: 11, fontWeight: 700, cursor: 'pointer' }}>True Color</button>
            <button onClick={() => setPreviewMode('fc')} style={{ padding: '4px 10px', borderRadius: 5, border: 'none', background: previewMode === 'fc' ? 'rgba(192,132,252,0.2)' : 'transparent', color: previewMode === 'fc' ? '#c084fc' : '#64748b', fontSize: 11, fontWeight: 700, cursor: 'pointer' }}>NIR</button>
          </div>
        </div>

        {/* Visualization tabs */}
        <div style={{ display: 'flex', gap: 6, marginBottom: 16, flexWrap: 'wrap' }}>
          {VIS_TABS.map(tab => (
            <button key={tab.id} onClick={() => setActiveVisTab(tab.id)} style={{
              padding: '6px 14px', borderRadius: 8, border: `1px solid ${activeVisTab === tab.id ? 'rgba(0,212,255,0.5)' : 'rgba(255,255,255,0.08)'}`,
              background: activeVisTab === tab.id ? 'rgba(0,212,255,0.12)' : 'rgba(255,255,255,0.03)',
              color: activeVisTab === tab.id ? '#00d4ff' : '#64748b',
              fontSize: 12, fontWeight: activeVisTab === tab.id ? 700 : 500, cursor: 'pointer', transition: 'all 0.2s',
            }}>
              {tab.label}
            </button>
          ))}
        </div>

        {/* Active tab description */}
        <div style={{ padding: '10px 14px', background: 'rgba(0,212,255,0.04)', borderRadius: 8, border: '1px solid rgba(0,212,255,0.08)', fontSize: 12, color: '#94a3b8', marginBottom: 16, lineHeight: 1.6 }}>
          ℹ {VIS_TABS.find(t => t.id === activeVisTab)?.desc}
        </div>

        {/* Visualization area */}
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 16, alignItems: 'start' }}>
          <RgbCanvas data={beforePreview} title="Before" />
          <RgbCanvas data={afterPreview} title="After" />
          <div>
            {activeVisTab === 'before' ? (
              <RgbCanvas data={beforePreview} title="Before" />
            ) : activeVisTab === 'after' ? (
              <RgbCanvas data={afterPreview} title="After" />
            ) : currentVis.data ? (
              <HeatmapCanvas
                data={currentVis.data}
                colormap={currentVis.colormap as 'jet' | 'binary' | 'uncertainty' | 'cam'}
                width={200} height={200}
                title={VIS_TABS.find(t => t.id === activeVisTab)?.label || ''}
                overlayText=""
              />
            ) : null}
          </div>
        </div>

        {/* Legend */}
        <div style={{ marginTop: 14, display: 'flex', gap: 16, flexWrap: 'wrap', justifyContent: 'center', fontSize: 11 }}>
          {activeVisTab === 'change' && <>
            <span style={{ color: '#64748b' }}>■ No Change</span>
            <span style={{ color: '#ef4444' }}>■ Change Detected (≥ {result.threshold?.toFixed(2)})</span>
          </>}
          {activeVisTab === 'probability' && (
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <span style={{ color: '#1e3a8a' }}>Low Probability</span>
              <div style={{ width: 80, height: 6, borderRadius: 3, background: 'linear-gradient(90deg,#1e3a8a,#0ea5e9,#fbbf24,#ef4444)' }} />
              <span style={{ color: '#ef4444' }}>High Probability</span>
            </div>
          )}
          {activeVisTab === 'uncertainty' && (
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <span style={{ color: '#10b981' }}>Low Uncertainty</span>
              <div style={{ width: 80, height: 6, borderRadius: 3, background: 'linear-gradient(90deg,#10b981,#f59e0b,#ef4444)' }} />
              <span style={{ color: '#ef4444' }}>High Uncertainty</span>
            </div>
          )}
          {activeVisTab === 'explanation' && (
            <span style={{ color: '#64748b' }}>{result.caveat_gradcam}</span>
          )}
        </div>
      </div>

      {/* ── HOW CERTAIN IS THE AI? ────────────────────────────────────────── */}
      <div style={{
        background: 'rgba(13,22,48,0.7)', border: '1px solid rgba(255,255,255,0.06)',
        borderRadius: 20, padding: 24, marginBottom: 24,
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 16 }}>
          <h2 style={{ fontSize: 15, fontWeight: 800, color: '#f0f4ff' }}>
            SECTION 2 — HOW CERTAIN IS THE AI?
          </h2>
          <CertaintyBadge level={certLabel} />
        </div>

        {explanation?.certainty_explanation && (
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
            <div style={{ padding: '16px 20px', background: 'rgba(255,255,255,0.03)', borderRadius: 12, border: '1px solid rgba(255,255,255,0.06)' }}>
              <div style={{ fontSize: 13, fontWeight: 700, color: '#f0f4ff', marginBottom: 8 }}>
                {explanation.certainty_explanation.headline}
              </div>
              <div style={{ fontSize: 12, color: '#94a3b8', lineHeight: 1.7 }}>
                {explanation.certainty_explanation.detail}
              </div>
            </div>
            <div>
              <HeatmapCanvas
                data={result.uncertainty_std}
                colormap="uncertainty"
                width={200} height={180}
                title="Model Uncertainty Map"
                overlayText={`Mean: ${(meanUnc * 100).toFixed(2)}%`}
              />
              <div style={{ marginTop: 8, padding: '8px 12px', background: 'rgba(245,158,11,0.05)', border: '1px solid rgba(245,158,11,0.15)', borderRadius: 8, fontSize: 11, color: '#d97706', lineHeight: 1.5 }}>
                ⚠ {explanation.certainty_explanation.disclaimer}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* ── WHY DID THE AI FLAG THIS? ─────────────────────────────────────── */}
      <div style={{
        background: 'rgba(13,22,48,0.7)', border: '1px solid rgba(124,58,237,0.2)',
        borderRadius: 20, padding: 24, marginBottom: 24,
      }}>
        <h2 style={{ fontSize: 15, fontWeight: 800, color: '#f0f4ff', marginBottom: 6 }}>
          SECTION 3 — WHY DID THE AI FLAG THIS AREA?
        </h2>
        <div style={{ fontSize: 12, color: '#64748b', marginBottom: 20 }}>
          PRIMARY EXPLAINABLE AI FEATURE
          <InfoTooltip text="These reasons are generated deterministically from actual model outputs — not from a language model or guesswork." />
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 20 }}>
          <div>
            {explanation?.why_flagged?.map((reason, i) => (
              <div key={i} style={{
                display: 'flex', gap: 12, padding: '12px 16px', marginBottom: 10,
                background: 'rgba(124,58,237,0.06)', border: '1px solid rgba(124,58,237,0.15)',
                borderRadius: 10,
              }}>
                <div style={{ fontSize: 18, flexShrink: 0 }}>
                  {i === 0 ? '📊' : i === 1 ? '🗺' : '🔍'}
                </div>
                <div style={{ fontSize: 13, color: '#94a3b8', lineHeight: 1.7 }}>
                  {reason}
                </div>
              </div>
            ))}
          </div>
          <div>
            <div style={{ textAlign: 'center', marginBottom: 8, fontSize: 12, fontWeight: 600, color: '#94a3b8' }}>
              AI Explanation Map (Grad-CAM)
            </div>
            <HeatmapCanvas
              data={result.cam_map}
              colormap="cam"
              width={200} height={200}
              title=""
              overlayText=""
            />
            <div style={{ marginTop: 8, padding: '8px 12px', background: 'rgba(124,58,237,0.05)', border: '1px solid rgba(124,58,237,0.15)', borderRadius: 8, fontSize: 11, color: '#a78bfa', lineHeight: 1.5 }}>
              ℹ {result.caveat_gradcam}
            </div>
          </div>
        </div>
      </div>

      {/* ── EXPLAINABILITY SCORECARD ──────────────────────────────────────── */}
      <div style={{
        background: 'rgba(13,22,48,0.7)', border: '1px solid rgba(255,255,255,0.06)',
        borderRadius: 20, padding: 24, marginBottom: 24,
      }}>
        <h2 style={{ fontSize: 15, fontWeight: 800, color: '#f0f4ff', marginBottom: 20 }}>
          SECTION 4 — EXPLAINABILITY SCORECARD
        </h2>

        {selectedHotspot && (
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))', gap: 12 }}>
            {[
              { label: 'Change Signal', value: selectedHotspot.mean_change_probability > 0.6 ? 'High' : selectedHotspot.mean_change_probability > 0.35 ? 'Moderate' : 'Low', color: selectedHotspot.mean_change_probability > 0.6 ? '#ef4444' : selectedHotspot.mean_change_probability > 0.35 ? '#f59e0b' : '#10b981' },
              { label: 'Model Uncertainty', value: selectedHotspot.mean_uncertainty < 0.08 ? 'Low' : selectedHotspot.mean_uncertainty < 0.15 ? 'Moderate' : 'High', color: selectedHotspot.mean_uncertainty < 0.08 ? '#10b981' : selectedHotspot.mean_uncertainty < 0.15 ? '#f59e0b' : '#ef4444' },
              { label: 'Spatial Consistency', value: selectedHotspot.area_pixels > 100 ? 'High' : selectedHotspot.area_pixels > 30 ? 'Moderate' : 'Low', color: selectedHotspot.area_pixels > 100 ? '#10b981' : '#f59e0b' },
              { label: 'Hotspot Size', value: selectedHotspot.area_ha ? `${selectedHotspot.area_ha.toFixed(2)} ha` : `${selectedHotspot.area_pixels} px`, color: '#00d4ff' },
              { label: 'Model Priority', value: selectedHotspot.priority_score.toFixed(3), color: '#7c3aed' },
            ].map((item, i) => (
              <div key={i} style={{ padding: '14px 16px', background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.06)', borderRadius: 12, textAlign: 'center' }}>
                <div style={{ fontSize: 14, fontWeight: 800, color: item.color, marginBottom: 4 }}>{item.value}</div>
                <div style={{ fontSize: 10, color: '#64748b', fontWeight: 600, textTransform: 'uppercase', letterSpacing: 0.5 }}>{item.label}</div>
              </div>
            ))}
          </div>
        )}

        {!selectedHotspot && (
          <div style={{ fontSize: 13, color: '#64748b', padding: 20, textAlign: 'center' }}>
            Select a hotspot below to see its scorecard.
          </div>
        )}
      </div>

      {/* ── HOTSPOTS ──────────────────────────────────────────────────────── */}
      <div style={{
        background: 'rgba(13,22,48,0.7)', border: '1px solid rgba(255,255,255,0.06)',
        borderRadius: 20, padding: 24, marginBottom: 24,
      }}>
        <h2 style={{ fontSize: 15, fontWeight: 800, color: '#f0f4ff', marginBottom: 16 }}>
          SECTION 5 — WHICH AREAS NEED ATTENTION?
        </h2>
        <div style={{ fontSize: 12, color: '#64748b', marginBottom: 16 }}>
          {result.hotspots.length === 0
            ? 'No spatially connected change regions were detected above the minimum size threshold.'
            : `The model identified ${result.hotspots.length} area${result.hotspots.length !== 1 ? 's' : ''} of concentrated change.`}
        </div>

        {result.hotspots.length > 0 && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            {result.hotspots.slice(0, 8).map(hs => {
              const isSelected = selectedHotspot?.id === hs.id;
              const unc_lv = hs.mean_uncertainty < 0.08 ? 'Low' : hs.mean_uncertainty < 0.15 ? 'Moderate' : 'High';
              const pri_lv = hs.priority_score > 0.75 ? 'Very High' : hs.priority_score > 0.5 ? 'High' : hs.priority_score > 0.2 ? 'Moderate' : 'Low';
              return (
                <div key={hs.id}
                  onClick={() => setSelectedHotspot(isSelected ? null : hs)}
                  style={{
                    padding: '16px 20px', borderRadius: 14, cursor: 'pointer', transition: 'all 0.2s',
                    background: isSelected ? 'rgba(0,212,255,0.06)' : 'rgba(255,255,255,0.02)',
                    border: `1px solid ${isSelected ? 'rgba(0,212,255,0.3)' : 'rgba(255,255,255,0.06)'}`,
                  }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 8 }}>
                    <div>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 8 }}>
                        <span style={{ fontSize: 13, fontWeight: 800, color: '#f0f4ff' }}>Hotspot #{hs.rank}</span>
                        <PriorityBadge level={pri_lv} />
                      </div>
                      <div style={{ display: 'flex', gap: 20, flexWrap: 'wrap', fontSize: 12 }}>
                        <span style={{ color: '#64748b' }}>Change: <strong style={{ color: '#f0f4ff' }}>{(hs.mean_change_probability * 100).toFixed(1)}%</strong></span>
                        <span style={{ color: '#64748b' }}>Uncertainty: <strong style={{ color: unc_lv === 'Low' ? '#10b981' : unc_lv === 'Moderate' ? '#f59e0b' : '#ef4444' }}>{unc_lv}</strong></span>
                        <span style={{ color: '#64748b' }}>Area: <strong style={{ color: '#f0f4ff' }}>{hs.area_ha ? `${hs.area_ha.toFixed(2)} ha` : `${hs.area_pixels} px`}</strong></span>
                        <span style={{ color: '#64748b' }}>Priority Score: <strong style={{ color: '#7c3aed' }}>{hs.priority_score.toFixed(3)}</strong></span>
                      </div>
                    </div>
                    <div style={{ fontSize: 10, color: '#00d4ff', fontWeight: 600 }}>
                      {isSelected ? '▲ Hide Details' : '▼ Show Details'}
                    </div>
                  </div>

                  {/* Expanded hotspot details */}
                  {isSelected && (
                    <div style={{ marginTop: 16, padding: '16px', background: 'rgba(0,212,255,0.03)', borderRadius: 10, border: '1px solid rgba(0,212,255,0.1)' }}>
                      <div style={{ fontSize: 12, fontWeight: 700, color: '#00d4ff', marginBottom: 10 }}>WHY WAS THIS AREA FLAGGED?</div>
                      <div style={{ fontSize: 12, color: '#94a3b8', lineHeight: 1.8 }}>
                        {`The model identified a ${hs.mean_change_probability > 0.6 ? 'strong' : 'moderate'} spatial difference in this region (${(hs.mean_change_probability * 100).toFixed(1)}% mean change probability).`}
                        {hs.area_pixels > 50 && ` The change forms a spatially connected area${hs.area_ha ? ` (${hs.area_ha.toFixed(2)} ha)` : ` (${hs.area_pixels} pixels)`}, rather than isolated individual pixels.`}
                        {` Model uncertainty in this hotspot is ${unc_lv.toUpperCase()} (${(hs.mean_uncertainty * 100).toFixed(2)}% std).`}
                      </div>
                      <div style={{ marginTop: 10, padding: '8px 12px', background: 'rgba(255,255,255,0.03)', borderRadius: 8, fontSize: 11, color: '#64748b', lineHeight: 1.6 }}>
                        📌 {result.priority_note}
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* ── VULNERABILITY / PRIORITY ASSESSMENT ──────────────────────────── */}
      <div style={{
        background: 'rgba(13,22,48,0.7)', border: '1px solid rgba(245,158,11,0.2)',
        borderRadius: 20, padding: 24, marginBottom: 24,
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 16 }}>
          <h2 style={{ fontSize: 15, fontWeight: 800, color: '#f0f4ff' }}>
            SECTION 6 — MODEL-DERIVED CHANGE PRIORITY
          </h2>
          <InfoTooltip text="This is a model-derived priority score. It is not an objectively optimal ecological or conservation priority score." />
        </div>

        {explanation?.priority_explanation && (
          <div style={{ display: 'grid', gridTemplateColumns: '200px 1fr', gap: 20, alignItems: 'start' }}>
            <div style={{ textAlign: 'center', padding: '24px 16px', background: 'rgba(245,158,11,0.08)', borderRadius: 14, border: '1px solid rgba(245,158,11,0.2)' }}>
              <div style={{ fontSize: 11, fontWeight: 700, textTransform: 'uppercase', letterSpacing: 1, color: '#f59e0b', marginBottom: 8 }}>
                Model-Derived Priority
              </div>
              <div style={{ fontSize: '2rem', fontWeight: 900, color: '#f59e0b', lineHeight: 1, marginBottom: 8 }}>
                {explanation.priority_explanation.level.toUpperCase()}
              </div>
              {explanation.priority_explanation.score !== undefined && (
                <div style={{ fontSize: 12, color: '#d97706' }}>
                  Score: {explanation.priority_explanation.score.toFixed(4)}
                </div>
              )}
            </div>
            <div>
              <div style={{ fontSize: 13, color: '#94a3b8', lineHeight: 1.7, marginBottom: 12 }}>
                {explanation.priority_explanation.interpretation}
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                <div style={{ fontSize: 11, fontWeight: 700, color: '#64748b', textTransform: 'uppercase', letterSpacing: 1, marginBottom: 4 }}>
                  Why?
                </div>
                {explanation.priority_explanation.factors.map((f, i) => (
                  <div key={i} style={{ display: 'flex', gap: 8, fontSize: 12, color: '#94a3b8' }}>
                    <span style={{ color: '#f59e0b', flexShrink: 0 }}>•</span>
                    {f}
                  </div>
                ))}
              </div>
              <div style={{ marginTop: 12, padding: '8px 12px', background: 'rgba(245,158,11,0.04)', border: '1px solid rgba(245,158,11,0.15)', borderRadius: 8, fontSize: 11, color: '#d97706', lineHeight: 1.5 }}>
                ⚠ {explanation.priority_explanation.disclaimer}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* ── LAND USE INTELLIGENCE ────────────────────────────────────────── */}
      {result.land_use_outlook && !('error' in result.land_use_outlook) && (
        <LandUseIntelligence outlook={result.land_use_outlook} />
      )}

      {/* ── FUTURE OUTLOOK / SCENARIO ────────────────────────────────────── */}
      <div style={{
        background: 'rgba(13,22,48,0.7)', border: '1px solid rgba(16,185,129,0.15)',
        borderRadius: 20, padding: 24, marginBottom: 24,
      }}>
        <h2 style={{ fontSize: 15, fontWeight: 800, color: '#f0f4ff', marginBottom: 6 }}>
          SECTION 7 — WHAT COULD HAPPEN NEXT?
        </h2>
        <div style={{ fontSize: 12, color: '#64748b', marginBottom: 20 }}>
          MODEL-DERIVED FUTURE CHANGE OUTLOOK — Explore What-If Scenarios
        </div>

        {/* Disclaimer box */}
        <div style={{ padding: '12px 16px', background: 'rgba(245,158,11,0.05)', border: '1px solid rgba(245,158,11,0.15)', borderRadius: 10, fontSize: 12, color: '#d97706', lineHeight: 1.6, marginBottom: 20 }}>
          ⚠ This outlook is a model-level projection based on the observed change signal and controlled sensitivity assumptions.
          It is <strong>not a guaranteed forecast</strong> of future environmental change.
          {result.caveat_forecast || ''}
        </div>

        {/* Current signal */}
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16, marginBottom: 20 }}>
          <div style={{ padding: '14px 18px', background: 'rgba(255,255,255,0.03)', borderRadius: 12, border: '1px solid rgba(255,255,255,0.06)' }}>
            <div style={{ fontSize: 11, color: '#64748b', fontWeight: 600, marginBottom: 4 }}>CURRENT CHANGE SIGNAL</div>
            <div style={{ fontSize: '1.8rem', fontWeight: 900, color: '#00d4ff' }}>{changePct.toFixed(1)}%</div>
            <div style={{ fontSize: 11, color: '#64748b', marginTop: 2 }}>of analyzed area — AI predicted change</div>
          </div>
          <div style={{ padding: '14px 18px', background: scenarioResult ? 'rgba(16,185,129,0.05)' : 'rgba(255,255,255,0.02)', borderRadius: 12, border: `1px solid ${scenarioResult ? 'rgba(16,185,129,0.2)' : 'rgba(255,255,255,0.06)'}` }}>
            <div style={{ fontSize: 11, color: '#64748b', fontWeight: 600, marginBottom: 4 }}>PROJECTED CHANGE SIGNAL</div>
            {scenarioResult ? (
              <>
                <div style={{ fontSize: '1.8rem', fontWeight: 900, color: scenarioResult.delta_change_pct > 0 ? '#ef4444' : '#10b981' }}>
                  {scenarioResult.scenario_change_pct.toFixed(1)}%
                </div>
                <div style={{ fontSize: 11, color: scenarioResult.delta_change_pct > 0 ? '#ef4444' : '#10b981', marginTop: 2 }}>
                  {scenarioResult.delta_change_pct >= 0 ? '+' : ''}{scenarioResult.delta_change_pct.toFixed(1)}% from baseline
                </div>
              </>
            ) : (
              <div style={{ fontSize: 13, color: '#475569', marginTop: 8 }}>Run a scenario to see projection</div>
            )}
          </div>
        </div>

        {/* Scenario controls */}
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr auto', gap: 16, alignItems: 'end', marginBottom: 16 }}>
          <div>
            <div style={{ fontSize: 11, color: '#64748b', fontWeight: 600, marginBottom: 6 }}>SCENARIO TYPE</div>
            <select value={scenarioType} onChange={e => setScenarioType(e.target.value)} style={{
              width: '100%', background: 'rgba(13,22,48,0.8)', color: '#f0f4ff',
              border: '1px solid rgba(255,255,255,0.12)', borderRadius: 8,
              padding: '8px 12px', fontSize: 13, cursor: 'pointer',
            }}>
              <option value="spectral_shift">Increased Change Signal</option>
              <option value="band_scale">Altered Spectral Balance</option>
              <option value="pre_post_blend">Reduced Spectral Contrast</option>
              <option value="noise_injection">Increased Noise Sensitivity</option>
            </select>
          </div>
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: '#64748b', marginBottom: 6 }}>
              <span style={{ fontWeight: 600 }}>SIGNAL INTENSITY</span>
              <span style={{ color: '#00d4ff', fontWeight: 700 }}>{scenarioPressure}%</span>
            </div>
            <input type="range" min={50} max={200} step={10} value={scenarioPressure}
              onChange={e => setScenarioPressure(Number(e.target.value))}
              style={{ width: '100%', accentColor: '#00d4ff' }} />
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 10, color: '#475569', marginTop: 2 }}>
              <span>Reduced (50%)</span>
              <span>Baseline (100%)</span>
              <span>Elevated (200%)</span>
            </div>
          </div>
          <button id="run-scenario-btn" onClick={runScenario} disabled={scenarioLoading} style={{
            padding: '10px 20px', background: 'rgba(0,212,255,0.1)',
            border: '1px solid rgba(0,212,255,0.3)', borderRadius: 8, color: '#00d4ff',
            fontSize: 13, fontWeight: 700, cursor: scenarioLoading ? 'not-allowed' : 'pointer',
            opacity: scenarioLoading ? 0.6 : 1, whiteSpace: 'nowrap',
          }}>
            {scenarioLoading ? 'Running…' : '▶ Run Scenario'}
          </button>
        </div>

        {scenarioResult && (
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 20, marginTop: 16 }}>
            <HeatmapCanvas
              data={scenarioResult.diff_map}
              colormap="jet"
              width={360} height={260}
              title="Model-Predicted Difference (Scenario − Baseline)"
              overlayText={`Δ: ${scenarioResult.delta_change_pct >= 0 ? '+' : ''}${scenarioResult.delta_change_pct.toFixed(1)}%`}
            />
            <div style={{ fontSize: 12, display: 'flex', flexDirection: 'column', gap: 10 }}>
              {[
                { label: 'Baseline detected change', value: `${scenarioResult.baseline_change_pct.toFixed(2)}%`, color: '#f0f4ff' },
                { label: 'Scenario detected change', value: `${scenarioResult.scenario_change_pct.toFixed(2)}%`, color: '#f0f4ff' },
                { label: 'Difference (delta)', value: `${scenarioResult.delta_change_pct >= 0 ? '+' : ''}${scenarioResult.delta_change_pct.toFixed(2)}%`, color: scenarioResult.delta_change_pct > 0 ? '#ef4444' : '#10b981' },
                { label: 'Area with increased prediction', value: `${scenarioResult.difference_stats.pct_increased.toFixed(1)}%`, color: '#f59e0b' },
                { label: 'Area with decreased prediction', value: `${scenarioResult.difference_stats.pct_decreased.toFixed(1)}%`, color: '#10b981' },
              ].map((row, i) => (
                <div key={i} style={{ display: 'flex', justifyContent: 'space-between', padding: '8px 0', borderBottom: '1px solid rgba(255,255,255,0.05)' }}>
                  <span style={{ color: '#64748b' }}>{row.label}</span>
                  <span style={{ color: row.color, fontWeight: 700 }}>{row.value}</span>
                </div>
              ))}
              <div style={{ padding: '10px 12px', background: 'rgba(0,212,255,0.04)', border: '1px solid rgba(0,212,255,0.1)', borderRadius: 8, fontSize: 11, color: '#94a3b8', lineHeight: 1.6 }}>
                {scenarioResult.disclaimer}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* ── RECOMMENDATIONS ───────────────────────────────────────────────── */}
      <div style={{
        background: 'rgba(13,22,48,0.7)', border: '1px solid rgba(16,185,129,0.2)',
        borderRadius: 20, padding: 24, marginBottom: 24,
      }}>
        <h2 style={{ fontSize: 15, fontWeight: 800, color: '#f0f4ff', marginBottom: 6 }}>
          SECTION 8 — WHAT SHOULD I DO NEXT?
        </h2>
        <div style={{ fontSize: 12, color: '#64748b', marginBottom: 20 }}>
          Evidence-based recommendations generated from actual model outputs.
          These are decision-support suggestions — not mandatory instructions.
        </div>

        {recommendations.length === 0 ? (
          <div style={{ fontSize: 13, color: '#64748b', padding: 20, textAlign: 'center' }}>
            No specific recommendations generated. Review the change map and hotspots above.
          </div>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            {recommendations.map((rec, i) => {
              const priorityColor = rec.priority === 'high' ? '#ef4444' : rec.priority === 'medium' ? '#f59e0b' : '#64748b';
              return (
                <div key={i} style={{
                  padding: '18px 20px', borderRadius: 14,
                  background: `rgba(${rec.priority === 'high' ? '239,68,68' : rec.priority === 'medium' ? '245,158,11' : '100,116,139'},0.04)`,
                  border: `1px solid rgba(${rec.priority === 'high' ? '239,68,68' : rec.priority === 'medium' ? '245,158,11' : '100,116,139'},0.2)`,
                }}>
                  <div style={{ display: 'flex', alignItems: 'flex-start', gap: 14 }}>
                    <div style={{
                      width: 28, height: 28, borderRadius: '50%', flexShrink: 0,
                      display: 'flex', alignItems: 'center', justifyContent: 'center',
                      background: `rgba(${rec.priority === 'high' ? '239,68,68' : rec.priority === 'medium' ? '245,158,11' : '100,116,139'},0.15)`,
                      color: priorityColor, fontWeight: 800, fontSize: 12,
                    }}>
                      {i + 1}
                    </div>
                    <div style={{ flex: 1 }}>
                      <div style={{ fontSize: 13, fontWeight: 700, color: '#f0f4ff', marginBottom: 6, lineHeight: 1.5 }}>
                        {rec.recommendation}
                      </div>
                      <div style={{ display: 'flex', gap: 8, alignItems: 'flex-start', marginTop: 8 }}>
                        <span style={{ fontSize: 10, fontWeight: 700, color: priorityColor, textTransform: 'uppercase', letterSpacing: 0.5, flexShrink: 0, marginTop: 1 }}>WHY?</span>
                        <span style={{ fontSize: 12, color: '#94a3b8', lineHeight: 1.6 }}>{rec.why}</span>
                      </div>
                    </div>
                    <span style={{
                      padding: '2px 8px', borderRadius: 10, fontSize: 10, fontWeight: 700,
                      background: `rgba(${rec.priority === 'high' ? '239,68,68' : rec.priority === 'medium' ? '245,158,11' : '100,116,139'},0.15)`,
                      color: priorityColor, textTransform: 'uppercase', letterSpacing: 0.5, flexShrink: 0,
                    }}>
                      {rec.priority}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* ── AI ASSESSMENT SUMMARY ─────────────────────────────────────────── */}
      {explanation?.summary && (
        <div style={{
          background: 'linear-gradient(135deg, rgba(13,22,48,0.95), rgba(20,10,50,0.95))',
          border: '1px solid rgba(124,58,237,0.25)', borderRadius: 20, padding: 28, marginBottom: 24,
        }}>
          <h2 style={{ fontSize: 15, fontWeight: 800, color: '#f0f4ff', marginBottom: 20 }}>
            SECTION 9 — AI ASSESSMENT SUMMARY
          </h2>

          {[
            { icon: Eye, label: 'WHAT THE MODEL SAW', text: explanation.summary.what_the_model_saw, color: '#38bdf8' },
            { icon: Search, label: 'WHY IT FLAGGED THE AREA', text: explanation.summary.why_flagged, color: '#818cf8' },
            { icon: Activity, label: 'HOW CERTAIN IT IS', text: explanation.summary.how_certain, color: '#fbbf24' },
            { icon: AlertTriangle, label: 'WHY IT MATTERS', text: explanation.summary.why_matters, color: '#f87171' },
            { icon: CheckCircle2, label: 'WHAT TO DO NEXT', text: explanation.summary.what_next, color: '#34d399' },
          ].map((item, i) => {
            const Icon = item.icon;
            return (
              <div key={i} style={{ display: 'flex', gap: 16, padding: '14px 0', borderBottom: i < 4 ? '1px solid rgba(255,255,255,0.04)' : 'none' }}>
                <div style={{
                  width: 32, height: 32, borderRadius: 8,
                  background: `${item.color}15`,
                  display: 'flex', alignItems: 'center', justifyContent: 'center',
                  flexShrink: 0, marginTop: 2,
                }}>
                  <Icon size={16} color={item.color} />
                </div>
                <div>
                  <div style={{ fontSize: 10, fontWeight: 700, letterSpacing: 1.5, color: item.color, textTransform: 'uppercase', marginBottom: 4 }}>
                    {item.label}
                  </div>
                  <div style={{ fontSize: 13, color: '#94a3b8', lineHeight: 1.7 }}>
                    {item.text}
                  </div>
                </div>
              </div>
            );
          })}

          {scenarioResult && (
            <div style={{ display: 'flex', gap: 16, padding: '14px 0', borderTop: '1px solid rgba(255,255,255,0.04)' }}>
              <div style={{
                width: 32, height: 32, borderRadius: 8,
                background: 'rgba(6, 182, 212, 0.15)',
                display: 'flex', alignItems: 'center', justifyContent: 'center',
                flexShrink: 0, marginTop: 2,
              }}>
                <Compass size={16} color="#06b6d4" />
              </div>
              <div>
                <div style={{ fontSize: 10, fontWeight: 700, letterSpacing: 1.5, color: '#06b6d4', textTransform: 'uppercase', marginBottom: 4 }}>FUTURE OUTLOOK</div>
                <div style={{ fontSize: 13, color: '#94a3b8', lineHeight: 1.7 }}>
                  Under the selected model sensitivity scenario, the predicted change signal
                  {scenarioResult.delta_change_pct > 0 ? ' increases' : scenarioResult.delta_change_pct < 0 ? ' decreases' : ' remains stable'}
                  {` by ${Math.abs(scenarioResult.delta_change_pct).toFixed(1)} percentage points`}
                  {` (${scenarioResult.baseline_change_pct.toFixed(1)}% → ${scenarioResult.scenario_change_pct.toFixed(1)}%).`}
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* ── FINAL DOWNLOAD CTA ────────────────────────────────────────────── */}
      <div style={{
        textAlign: 'center', padding: '32px 24px',
        background: 'rgba(15, 23, 42, 0.65)', border: '1px solid rgba(255,255,255,0.08)',
        borderRadius: 16, marginBottom: 24,
      }}>
        <div style={{ fontSize: 13, color: '#94a3b8', marginBottom: 16 }}>
          Your spatial change assessment is complete and verified against the Sentinel-2 model benchmark.
        </div>
        <div style={{ display: 'flex', gap: 12, justifyContent: 'center', flexWrap: 'wrap' }}>
          <button id="final-download-btn" onClick={downloadReport} style={{
            padding: '12px 26px', background: 'linear-gradient(180deg, #10b981 0%, #059669 100%)',
            border: '1px solid rgba(255, 255, 255, 0.15)', borderRadius: 8, color: '#fff',
            fontSize: 13, fontWeight: 600, cursor: 'pointer',
            display: 'inline-flex', alignItems: 'center', gap: 7,
            boxShadow: '0 2px 10px rgba(16, 185, 129, 0.3)',
          }}>
            <Download size={15} />
            <span>Export Full Assessment Report</span>
          </button>
          <button onClick={onNewAnalysis} style={{
            padding: '12px 24px', background: 'rgba(255,255,255,0.04)',
            border: '1px solid rgba(255,255,255,0.12)', borderRadius: 8,
            color: '#f8fafc', fontSize: 13, fontWeight: 500, cursor: 'pointer',
            display: 'inline-flex', alignItems: 'center', gap: 7,
          }}>
            <Plus size={15} />
            <span>Start New Analysis</span>
          </button>
        </div>
      </div>

    </div>
  );
}
