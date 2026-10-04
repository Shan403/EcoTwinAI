// lib/api.ts
// API client for EcoTwin-XAI backend

const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

async function apiFetch(path: string, options?: RequestInit) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `API error: ${res.status}`);
  }
  return res.json();
}

async function apiUpload(path: string, formData: FormData) {
  const res = await fetch(`${API_BASE}${path}`, {
    method: 'POST',
    body: formData,
    // Do NOT set Content-Type — browser sets it with boundary
  });
  const data = await res.json().catch(() => ({
    success: false,
    error_code: 'PARSE_ERROR',
    message: res.statusText,
  }));
  if (!res.ok) {
    const detail = data?.detail || data;
    const msg = detail?.message || detail?.detail || `Upload error: ${res.status}`;
    const code = detail?.error_code || 'UPLOAD_ERROR';
    const err = new Error(msg) as Error & { error_code: string };
    err.error_code = code;
    throw err;
  }
  return data;
}

// ── Types ────────────────────────────────────────────────────────────────────

export interface ChangeStats {
  total_pixels: number;
  changed_pixels: number;
  change_pct: number;
  mean_probability: number;
  threshold_used: number;
}

export interface PredictResult {
  sample_index: number;
  split: string;
  probability_map: number[][];
  change_map: number[][];
  stats: ChangeStats;
  metrics: Record<string, number>;
}

export interface UncertaintyResult {
  sample_index: number;
  n_passes: number;
  mean_prob: number[][];
  uncertainty_std: number[][];
  reliable_change: number[][];
  stats: Record<string, number>;
  caveat: string;
}

export interface ExplainResult {
  sample_index: number;
  cam_map: number[][];
  prediction_map: number[][];
  caveat: string;
}

export interface Hotspot {
  id: number;
  rank: number;
  area_pixels: number;
  area_m2: number;
  area_ha: number;
  mean_change_probability: number;
  max_change_probability: number;
  mean_uncertainty: number;
  priority_score: number;
  centroid: { row: number; col: number };
  centroid_geo?: { x: number; y: number };
  bbox: { row_min: number; row_max: number; col_min: number; col_max: number };
}

export interface HotspotResult {
  sample_index: number;
  n_hotspots: number;
  hotspots: Hotspot[];
  stats: ChangeStats;
  priority_note: string;
}

export interface ScenarioResult {
  sample_index: number;
  scenario_type: string;
  baseline_change_pct: number;
  scenario_change_pct: number;
  delta_change_pct: number;
  baseline_mean_prob: number;
  scenario_mean_prob: number;
  diff_mean: number;
  diff_map: number[][];
  difference_stats: { pct_increased: number; pct_decreased: number; pct_minimal: number };
  disclaimer: string;
  label: string;
}

export interface ModelInfo {
  model_name: string;
  bands: string[];
  n_params: number;
  threshold: number;
  n_mc_passes: number;
  best_val_f1: number | null;
  best_val_iou: number | null;
  checkpoint_path: string;
  timestamp: string | null;
  status: string;
}

export interface DatasetStatus {
  available: boolean;
  n_train: number;
  n_val: number;
  n_test: number;
  bands: string[];
  image_shape: number[] | null;
  is_synthetic: boolean;
  message: string;
}

export interface ExperimentsData {
  training_history?: {
    exp_name: string;
    model: string;
    bands: string[];
    best_val_f1: number;
    best_val_iou: number;
    best_epoch?: number;
    threshold: number;
    epochs_trained: number;
    history: Array<{
      epoch: number;
      train_loss: number;
      val_loss: number;
      train_f1: number;
      val_f1: number;
      train_iou: number;
      val_iou: number;
      lr?: number;
    }>;
    note?: string;
  };
  final_metrics?: {
    split: string;
    model: string;
    precision: number;
    recall: number;
    f1: number;
    iou: number;
    dice: number;
    accuracy: number;
    threshold: number;
    note?: string;
  };
  calibration?: {
    brier_score: number;
    ece: number;
    bins?: Array<{
      bin: [number, number];
      n_samples: number;
      mean_confidence: number;
      accuracy: number;
      fraction: number;
    }>;
    note?: string;
  };
}

// ── Upload-specific types ─────────────────────────────────────────────────────

export interface ValidationResult {
  valid: boolean;
  overall_status: 'good' | 'warning' | 'unsupported' | 'unknown';
  summary_message: string;
  before: Record<string, unknown>;
  after: Record<string, unknown>;
  compatibility: Record<string, unknown>;
  band_info: Record<string, unknown>;
  before_rgb?: number[][][];
  before_nir?: number[][][];
  after_rgb?: number[][][];
  after_nir?: number[][][];
  leaflet_bounds?: [[number, number], [number, number]] | null;
  wgs84_bounds?: [number, number, number, number] | null;
  warnings: string[];
  errors: Array<{ code: string; message: string }>;
}

export interface UploadStats {
  total_pixels: number;
  changed_pixels: number;
  change_pct: number;
  mean_probability: number;
  mean_uncertainty: number;
  max_uncertainty: number;
  uncertain_pixels: number;
  uncertain_pct: number;
  reliable_change_pixels: number;
  reliable_change_pct: number;
  threshold_used: number;
  n_mc_passes: number;
  image_height: number;
  image_width: number;
  n_hotspots: number;
}

// ── Explanation & Recommendation types ──────────────────────────────────────

export interface CertaintyExplanation {
  headline: string;
  detail: string;
  disclaimer: string;
}

export interface PriorityExplanation {
  level: string;
  score?: number;
  headline: string;
  factors: string[];
  interpretation: string;
  disclaimer: string;
}

export interface FutureOutlookText {
  available: string;
  headline: string;
  detail: string;
  disclaimer: string;
  baseline_pct?: number;
  scenario_pct?: number;
  delta_pct?: number;
}

export interface AssessmentSummary {
  what_the_model_saw: string;
  why_flagged: string;
  how_certain: string;
  why_matters: string;
  what_next: string;
}

export interface HotspotExplanation {
  hotspot_id: number;
  rank: number;
  change_signal: string;
  uncertainty_level: string;
  spatial_consistency: string;
  area: string;
  priority_level: string;
  priority_score: number;
  why_flagged: string[];
  gradcam_note: string;
  reliability_note: string;
}

export interface AIExplanation {
  what_the_model_saw: string;
  certainty_explanation: CertaintyExplanation;
  certainty_label: string;
  change_level: string;
  uncertainty_level: string;
  why_flagged: string[];
  priority_explanation: PriorityExplanation;
  future_outlook: FutureOutlookText;
  summary: AssessmentSummary;
  hotspot_explanation?: HotspotExplanation;
}

export interface Recommendation {
  recommendation: string;
  why: string;
  supporting_metrics: Record<string, unknown>;
  priority: 'low' | 'medium' | 'high';
}

export interface CamStats {
  mean_activation: number;
  max_activation: number;
  coverage_above_threshold: number;
}

// ── Land-Use Outlook types ─────────────────────────────────────────────────

export interface LandUseCategory {
  suitability: string;
  observations: string[];
  recommended_actions: string[];
}

export interface CivilInfrastructure {
  signal_level: 'LOW' | 'MODERATE' | 'ELEVATED' | 'HIGH' | 'UNCERTAIN';
  signals: string[];
  what_to_check: string[];
  important_note: string;
}

export interface Agricultural {
  suitability: string;
  notes: string[];
  recommended_action: string;
}

export interface RiskFactor {
  factor: string;
  level: 'LOW' | 'MODERATE' | 'HIGH';
  description: string;
}

export interface NextStep {
  step: string;
  priority: 'ESSENTIAL' | 'HIGH' | 'RECOMMENDED' | 'OPTIONAL';
  detail: string;
}

export interface LandUseOutlook {
  pattern_name: string;
  likely_activity: string;
  development_signal: 'LOW' | 'MODERATE' | 'ACTIVE' | 'HIGH' | 'UNCERTAIN';
  residential: LandUseCategory;
  commercial: LandUseCategory;
  civil_infrastructure: CivilInfrastructure;
  agricultural: Agricultural;
  risk_factors: RiskFactor[];
  next_steps: NextStep[];
  disclaimer: string;
}

export interface UploadPredictResult {
  success: boolean;
  session_id: string;
  probability_map: number[][];
  change_map: number[][];
  uncertainty_std: number[][];
  reliable_change: number[][];
  cam_map: number[][];
  before_rgb: number[][][];
  before_nir?: number[][][];
  after_rgb: number[][][];
  after_nir?: number[][][];
  stats: UploadStats;
  hotspots: Hotspot[];
  threshold: number;
  bands_used: string[];
  before_meta: Record<string, unknown>;
  after_meta: Record<string, unknown>;
  before_band_info: Record<string, unknown>;
  after_band_info: Record<string, unknown>;
  spatial_alignment?: 'verified' | 'partially_verified' | 'incompatible';
  spatial_alignment_message?: string;
  leaflet_bounds?: [[number, number], [number, number]] | null;
  wgs84_bounds?: [number, number, number, number] | null;
  caveat_uncertainty: string;
  caveat_gradcam: string;
  caveat_forecast?: string;
  priority_note: string;
  // Product-grade explanation fields (from /upload/full_assessment)
  explanation?: AIExplanation;
  recommendations?: Recommendation[];
  land_use_outlook?: LandUseOutlook;
  cam_stats?: CamStats;
}

export interface UploadScenarioResult {
  success: boolean;
  scenario_type: string;
  baseline_change_pct: number;
  scenario_change_pct: number;
  delta_change_pct: number;
  baseline_mean_prob: number;
  scenario_mean_prob: number;
  diff_map: number[][];
  difference_stats: { pct_increased: number; pct_decreased: number; pct_minimal: number };
  disclaimer: string;
}

// ── API calls ────────────────────────────────────────────────────────────────

export const api = {
  health: () => apiFetch('/health'),

  datasetStatus: (): Promise<DatasetStatus> => apiFetch('/dataset/status'),

  modelInfo: (): Promise<ModelInfo> => apiFetch('/model/info'),

  experiments: (): Promise<ExperimentsData> => apiFetch('/experiments'),

  predict: (sampleIndex: number, split = 'test', threshold?: number): Promise<PredictResult> =>
    apiFetch('/predict', {
      method: 'POST',
      body: JSON.stringify({ sample_index: sampleIndex, split, threshold }),
    }),

  predictUncertainty: (
    sampleIndex: number,
    split = 'test',
    nPasses = 20,
    uncertaintyThreshold = 0.1,
  ): Promise<UncertaintyResult> =>
    apiFetch('/predict/uncertainty', {
      method: 'POST',
      body: JSON.stringify({
        sample_index: sampleIndex,
        split,
        n_passes: nPasses,
        uncertainty_threshold: uncertaintyThreshold,
      }),
    }),

  explain: (sampleIndex: number, split = 'test'): Promise<ExplainResult> =>
    apiFetch('/explain', {
      method: 'POST',
      body: JSON.stringify({ sample_index: sampleIndex, split }),
    }),

  hotspots: (sampleIndex: number, split = 'test', minAreaPixels = 10): Promise<HotspotResult> =>
    apiFetch('/hotspots', {
      method: 'POST',
      body: JSON.stringify({ sample_index: sampleIndex, split, min_area_pixels: minAreaPixels }),
    }),

  scenario: (
    sampleIndex: number,
    split = 'test',
    pressurePct = 100.0,
    scenarioType = 'spectral_shift',
  ): Promise<ScenarioResult> =>
    apiFetch('/scenario', {
      method: 'POST',
      body: JSON.stringify({
        sample_index: sampleIndex,
        split,
        pressure_pct: pressurePct,
        scenario_type: scenarioType,
      }),
    }),

  // ── Multi-TIFF Upload-based API ───────────────────────────────────────────

  uploadValidate: (beforeFiles: File[], afterFiles: File[]): Promise<ValidationResult> => {
    const form = new FormData();
    for (const f of beforeFiles) {
      form.append('before_images', f);
    }
    for (const f of afterFiles) {
      form.append('after_images', f);
    }
    return apiUpload('/upload/validate', form);
  },

  uploadPredict: (
    beforeFiles: File[],
    afterFiles: File[],
    nMcPasses = 20,
    uncertaintyThreshold = 0.1,
    tileOverlap = 32,
  ): Promise<UploadPredictResult> => {
    const form = new FormData();
    for (const f of beforeFiles) {
      form.append('before_images', f);
    }
    for (const f of afterFiles) {
      form.append('after_images', f);
    }
    form.append('n_mc_passes', String(nMcPasses));
    form.append('uncertainty_threshold', String(uncertaintyThreshold));
    form.append('tile_overlap', String(tileOverlap));
    return apiUpload('/upload/predict', form);
  },

  uploadScenario: (
    beforeFiles: File[],
    afterFiles: File[],
    scenarioType = 'spectral_shift',
    pressurePct = 100.0,
  ): Promise<UploadScenarioResult> => {
    const form = new FormData();
    for (const f of beforeFiles) {
      form.append('before_images', f);
    }
    for (const f of afterFiles) {
      form.append('after_images', f);
    }
    form.append('scenario_type', scenarioType);
    form.append('pressure_pct', String(pressurePct));
    return apiUpload('/upload/scenario', form);
  },

  getExportUrl: (sessionId: string, exportType: string): string =>
    `${API_BASE}/upload/export/${sessionId}/${exportType}`,

  getExportGeoTiffUrl: (sessionId: string, exportType: string): string =>
    `${API_BASE}/upload/export_geotiff/${sessionId}/${exportType}`,

  uploadFullAssessment: (
    beforeFiles: File[],
    afterFiles: File[],
    nMcPasses = 20,
    uncertaintyThreshold = 0.1,
    tileOverlap = 32,
  ): Promise<UploadPredictResult> => {
    const form = new FormData();
    for (const f of beforeFiles) form.append('before_images', f);
    for (const f of afterFiles) form.append('after_images', f);
    form.append('n_mc_passes', String(nMcPasses));
    form.append('uncertainty_threshold', String(uncertaintyThreshold));
    form.append('tile_overlap', String(tileOverlap));
    return apiUpload('/upload/full_assessment', form);
  },

  demoCities: (): Promise<{ success: boolean; cities: Array<{ id: string; name: string; before_files: string[]; after_files: string[] }> }> =>
    apiFetch('/upload/demo_cities'),

  fetchDemoFile: async (city: string, side: 'before' | 'after', filename: string): Promise<File> => {
    const res = await fetch(`${API_BASE}/upload/demo_file/${city}/${side}/${filename}`);
    if (!res.ok) throw new Error(`Failed to load ${filename}`);
    const blob = await res.blob();
    return new File([blob], filename, { type: 'image/tiff' });
  },
};

