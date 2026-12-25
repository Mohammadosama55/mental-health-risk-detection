import { useState } from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  ReferenceLine,
  Cell,
} from 'recharts';
import { Sparkles, Shield, AlertCircle, Loader2, Clock } from 'lucide-react';
import { api } from '../api';
import type { AttributionItem, ModelId, ModelMeta, PredictionResult } from '../types';

interface Props {
  models: ModelMeta[];
}

const SAMPLE_TEXTS = [
  {
    label: 'Work Stress Example',
    text: 'I have been working 12-hour days all week, my manager keeps adding urgent deadlines, and I honestly feel completely overwhelmed and unable to sleep.',
  },
  {
    label: 'Everyday Update Example',
    text: 'Finally finished painting the kitchen cabinet this afternoon and went for a nice walk in the park before making pasta for dinner.',
  },
];

function AttributionChart({ title, items }: { title: string; items: AttributionItem[] }) {
  const data = [...items]
    .sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight))
    .slice(0, 8)
    .reverse();

  return (
    <div className="card-research p-5">
      <div className="flex items-center justify-between mb-3">
        <h4 className="font-serif text-base font-semibold text-slate-900">{title}</h4>
        <div className="flex items-center gap-3 text-[11px] text-slate-500">
          <span className="flex items-center gap-1">
            <span className="w-2.5 h-2.5 rounded-sm bg-rose-500" /> Stress (+)
          </span>
          <span className="flex items-center gap-1">
            <span className="w-2.5 h-2.5 rounded-sm bg-teal-600" /> No Stress (−)
          </span>
        </div>
      </div>
      <div className="h-64">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} layout="vertical" margin={{ left: 10, right: 20, top: 4, bottom: 4 }}>
            <XAxis type="number" tick={{ fontSize: 11, fill: '#64748B' }} />
            <YAxis
              type="category"
              dataKey="token"
              width={86}
              tick={{ fontSize: 12, fill: '#1E293B' }}
            />
            <Tooltip
              formatter={(v: number) => [v.toFixed(4), 'Attribution']}
              contentStyle={{ borderRadius: 10, fontSize: 12 }}
            />
            <ReferenceLine x={0} stroke="#94A3B8" />
            <Bar dataKey="weight" radius={[4, 4, 4, 4]}>
              {data.map((entry, i) => (
                <Cell key={i} fill={entry.weight >= 0 ? '#E11D48' : '#0D9488'} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

export default function AnalyzePage({ models }: Props) {
  const [text, setText] = useState('');
  const [modelId, setModelId] = useState<ModelId>('distilbert');
  const [method, setMethod] = useState<'both' | 'lime' | 'shap' | 'none'>('both');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResult | null>(null);

  const handleAnalyze = async () => {
    if (text.trim().length < 5) {
      setError('Please enter at least 5 characters of text to analyze.');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await api.predict({
        text: text.trim(),
        model_id: modelId,
        include_explanation: method !== 'none',
        explanation_method: method,
      });
      setResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Inference request failed.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <h2 className="font-serif text-3xl font-semibold text-slate-900">AI Text Analysis</h2>
        <p className="text-sm text-slate-600">
          Submit a social media-style text segment to run real inference across any of the six
          trained models with live LIME and SHAP word-level attributions.
        </p>
      </header>

      <div className="grid lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 card-research p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <label htmlFor="text-input" className="text-sm font-medium text-slate-800">
              Text Segment
            </label>
            <div className="flex flex-wrap gap-2">
              {SAMPLE_TEXTS.map((s) => (
                <button
                  key={s.label}
                  type="button"
                  onClick={() => setText(s.text)}
                  className="text-xs px-2.5 py-1 rounded-lg bg-slate-100 hover:bg-slate-200 text-slate-700 transition-colors"
                >
                  Load: {s.label}
                </button>
              ))}
            </div>
          </div>

          <textarea
            id="text-input"
            rows={5}
            value={text}
            onChange={(e) => setText(e.target.value)}
            maxLength={4000}
            placeholder="Paste or type a short social media-style post here (e.g., describing work pressure, daily events, or emotional stress)..."
            className="w-full rounded-xl border border-slate-300 px-4 py-3 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-teal-600/30 focus:border-teal-600"
          />

          <div className="flex flex-wrap items-center justify-between gap-3">
            <span className="text-xs text-slate-500 flex items-center gap-1.5">
              <Shield className="w-3.5 h-3.5 text-teal-700" />
              Zero-retention: text is processed in memory and never stored.
            </span>
            <span className="font-mono text-xs text-slate-400">{text.length} / 4000</span>
          </div>

          {error && (
            <div className="flex items-start gap-2 p-3 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-sm">
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
              <span>{error}</span>
            </div>
          )}

          <button
            onClick={handleAnalyze}
            disabled={loading}
            className="inline-flex items-center justify-center gap-2 px-5 py-2.5 rounded-xl bg-teal-700 hover:bg-teal-800 disabled:bg-slate-400 text-white text-sm font-medium transition-colors"
          >
            {loading ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" /> Running Inference &amp; XAI...
              </>
            ) : (
              <>
                <Sparkles className="w-4 h-4" /> Analyze Text
              </>
            )}
          </button>
        </div>

        {/* Controls */}
        <div className="card-research p-6 space-y-5">
          <div>
            <label className="block text-sm font-medium text-slate-800 mb-2">Model Selection</label>
            <select
              value={modelId}
              onChange={(e) => setModelId(e.target.value as ModelId)}
              className="w-full rounded-xl border border-slate-300 bg-white px-3 py-2.5 text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-teal-600/30"
            >
              {models.map((m) => (
                <option key={m.model_id} value={m.model_id}>
                  {m.display_name} ({m.family})
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-sm font-medium text-slate-800 mb-2">
              Explanation Method
            </label>
            <div className="grid grid-cols-2 gap-2">
              {(['both', 'lime', 'shap', 'none'] as const).map((opt) => (
                <button
                  key={opt}
                  type="button"
                  onClick={() => setMethod(opt)}
                  className={`px-3 py-2 rounded-lg text-xs font-medium border transition-colors ${
                    method === opt
                      ? 'bg-teal-50 border-teal-600 text-teal-800'
                      : 'bg-white border-slate-200 text-slate-600 hover:bg-slate-50'
                  }`}
                >
                  {opt === 'both' ? 'LIME + SHAP' : opt.toUpperCase()}
                </button>
              ))}
            </div>
            <p className="mt-2 text-xs text-slate-500">
              LIME &amp; SHAP run live perturbation evaluations on the selected model; DistilBERT
              takes a few seconds.
            </p>
          </div>
        </div>
      </div>

      {/* Results */}
      {result && (
        <div className="space-y-5">
          <div className="card-research p-6">
            <div className="flex flex-wrap items-center justify-between gap-4 pb-5 border-b border-slate-100">
              <div>
                <p className="text-xs font-medium uppercase tracking-wider text-slate-500">
                  Detected Language Pattern · {result.display_name}
                </p>
                <div className="mt-1 flex items-center gap-3">
                  <span
                    className={`font-serif text-3xl font-semibold ${
                      result.predicted_label === 1 ? 'text-rose-700' : 'text-teal-700'
                    }`}
                  >
                    {result.predicted_class}
                  </span>
                  <span className="badge-subtle bg-slate-100 text-slate-700">
                    {result.uncertainty_band}
                  </span>
                </div>
              </div>

              <div className="flex items-center gap-6 font-mono text-sm">
                <div>
                  <p className="text-[11px] font-sans text-slate-500">Stress Score</p>
                  <p className="text-lg font-semibold text-rose-700">
                    {(result.probability_stress * 100).toFixed(1)}%
                  </p>
                </div>
                <div>
                  <p className="text-[11px] font-sans text-slate-500">Entropy (bits)</p>
                  <p className="text-lg font-semibold text-slate-800">
                    {result.uncertainty_entropy.toFixed(3)}
                  </p>
                </div>
                <div>
                  <p className="text-[11px] font-sans text-slate-500 flex items-center gap-1">
                    <Clock className="w-3 h-3" /> Latency
                  </p>
                  <p className="text-lg font-semibold text-slate-800">{result.latency_ms} ms</p>
                </div>
              </div>
            </div>

            {/* Probability bar */}
            <div className="mt-5 space-y-2">
              <div className="flex justify-between text-xs font-medium text-slate-600">
                <span>No Stress ({(result.probability_no_stress * 100).toFixed(1)}%)</span>
                <span>Stress ({(result.probability_stress * 100).toFixed(1)}%)</span>
              </div>
              <div className="w-full h-3 rounded-full bg-teal-100 overflow-hidden">
                <div
                  className="h-full bg-rose-500 transition-all duration-300"
                  style={{ width: `${result.probability_stress * 100}%` }}
                />
              </div>
            </div>

            <div className="mt-4 p-3 rounded-xl bg-amber-50/70 border border-amber-200/70 text-xs text-amber-950">
              {result.disclaimer}
            </div>
          </div>

          {(result.lime_attributions || result.shap_attributions) && (
            <div className="grid md:grid-cols-2 gap-5">
              {result.lime_attributions && (
                <AttributionChart title="LIME Word Attributions" items={result.lime_attributions} />
              )}
              {result.shap_attributions && (
                <AttributionChart title="SHAP Word Attributions" items={result.shap_attributions} />
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
