import { ArrowRight, ShieldCheck, Layers, FlaskConical, Eye, AlertTriangle } from 'lucide-react';
import type { DatasetManifest, EvaluationReport } from '../types';

interface Props {
  summary: EvaluationReport | null;
  dataset: DatasetManifest | null;
  onNavigate: (page: string) => void;
}

export default function HomePage({ summary, dataset, onNavigate }: Props) {
  const bestModel = summary
    ? [...summary.models].sort((a, b) => b.macro_f1 - a.macro_f1)[0]
    : null;
  const totalSamples = dataset
    ? dataset.splits.train.n_samples + dataset.splits.val.n_samples + dataset.splits.test.n_samples
    : null;

  return (
    <div className="space-y-8">
      {/* Hero */}
      <section className="card-research p-8 md:p-10 bg-gradient-to-br from-white via-white to-teal-50/50">
        <div className="max-w-3xl space-y-5">
          <div className="badge-subtle bg-teal-50 text-teal-800 border border-teal-200/70">
            <FlaskConical className="w-3.5 h-3.5" />
            Original AI Capstone · Non-Diagnostic Research System
          </div>
          <h1 className="font-serif text-3xl md:text-5xl font-semibold text-slate-900 tracking-tight leading-[1.12]">
            Explainable Stress-Related Language Detection from Social Media Text
          </h1>
          <p className="text-slate-600 text-base md:text-lg leading-relaxed">
            An independently implemented, reproducible comparative study evaluating four traditional
            machine learning models and two deep learning architectures (BiLSTM &amp; DistilBERT)
            on a leakage-resistant Dreaddit split, audited with LIME and SHAP attribution methods.
          </p>
          <div className="flex flex-wrap gap-3 pt-2">
            <button
              onClick={() => onNavigate('analyze')}
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-teal-700 hover:bg-teal-800 text-white text-sm font-medium transition-colors"
            >
              Try AI Text Analysis <ArrowRight className="w-4 h-4" />
            </button>
            <button
              onClick={() => onNavigate('comparison')}
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-white hover:bg-slate-50 text-slate-800 border border-slate-300 text-sm font-medium transition-colors"
            >
              Explore Model Benchmarks
            </button>
          </div>
        </div>
      </section>

      {/* Non-diagnostic banner */}
      <div className="flex items-start gap-3 p-4 rounded-2xl bg-amber-50/80 border border-amber-200/80 text-amber-950 text-sm">
        <AlertTriangle className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" />
        <div>
          <span className="font-semibold">Non-Diagnostic Research Scope: </span>
          This platform detects <em>stress-related language patterns</em> in text segments similar
          to public Reddit posts (Dreaddit). It does <strong>not</strong> diagnose mental health
          conditions, assess clinical risk, or profile individuals.
        </div>
      </div>

      {/* Live verified KPIs */}
      <section className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="card-research p-5">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-500">Models Trained</p>
          <p className="mt-2 font-mono text-3xl font-semibold text-slate-900">6</p>
          <p className="mt-1 text-xs text-slate-500">4 Traditional ML · 2 Deep Learning</p>
        </div>
        <div className="card-research p-5">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-500">Best Macro-F1</p>
          <p className="mt-2 font-mono text-3xl font-semibold text-teal-700">
            {bestModel ? bestModel.macro_f1.toFixed(3) : '—'}
          </p>
          <p className="mt-1 text-xs text-slate-500">{bestModel ? bestModel.display_name : 'Loading...'}</p>
        </div>
        <div className="card-research p-5">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-500">Clean Corpus Size</p>
          <p className="mt-2 font-mono text-3xl font-semibold text-slate-900">
            {totalSamples ? totalSamples.toLocaleString() : '—'}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            {summary ? `${summary.test_samples} untouched test samples` : 'Zero-leakage split'}
          </p>
        </div>
        <div className="card-research p-5">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-500">XAI Auditors</p>
          <p className="mt-2 font-mono text-3xl font-semibold text-slate-900">2</p>
          <p className="mt-1 text-xs text-slate-500">LIME &amp; SHAP with faithfulness tests</p>
        </div>
      </section>

      {/* Capabilities grid */}
      <section className="grid md:grid-cols-3 gap-5">
        <div className="card-research p-6 space-y-2.5">
          <Layers className="w-5 h-5 text-teal-700" />
          <h3 className="font-serif text-lg font-semibold text-slate-900">Leakage-Resistant Benchmarking</h3>
          <p className="text-sm text-slate-600 leading-relaxed">
            Deduplicated across normalized text and grouped by Reddit post ID so related segments
            never span train, validation, and test partitions.
          </p>
        </div>
        <div className="card-research p-6 space-y-2.5">
          <Eye className="w-5 h-5 text-teal-700" />
          <h3 className="font-serif text-lg font-semibold text-slate-900">Dual Explainability Auditing</h3>
          <p className="text-sm text-slate-600 leading-relaxed">
            Real-time token attributions from LIME and SHAP evaluated for cross-method agreement
            (Jaccard@5, Spearman), seed stability, and deletion faithfulness.
          </p>
        </div>
        <div className="card-research p-6 space-y-2.5">
          <ShieldCheck className="w-5 h-5 text-teal-700" />
          <h3 className="font-serif text-lg font-semibold text-slate-900">Privacy-First Architecture</h3>
          <p className="text-sm text-slate-600 leading-relaxed">
            Zero-retention inference: user-submitted text is processed exclusively in RAM and never
            logged, stored, or persisted to disk.
          </p>
        </div>
      </section>
    </div>
  );
}
