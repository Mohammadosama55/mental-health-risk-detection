import type {
  AblationReport,
  DatasetManifest,
  EvaluationReport,
  ModelId,
  ModelMeta,
  PredictionResult,
  XaiReport,
} from './types';

const API_BASE = '/api';

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, init);
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`API error (${res.status}): ${errText}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => fetchJson<{ status: string; device: string; loaded_models: string[] }>('/health'),
  models: () => fetchJson<{ models: ModelMeta[] }>('/models'),
  predict: (payload: {
    text: string;
    model_id: ModelId;
    include_explanation: boolean;
    explanation_method: 'both' | 'lime' | 'shap' | 'none';
  }) =>
    fetchJson<PredictionResult>('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  summary: () => fetchJson<EvaluationReport>('/results/summary'),
  ablation: () => fetchJson<AblationReport>('/results/ablation'),
  xai: () => fetchJson<XaiReport>('/results/xai'),
  dataset: () => fetchJson<DatasetManifest>('/results/dataset'),
};
