import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  Legend,
} from 'recharts';
import type { AblationReport, EvaluationReport } from '../types';

interface Props {
  summary: EvaluationReport | null;
  ablation: AblationReport | null;
}

export default function FindingsPage({ summary, ablation }: Props) {
  if (!summary) {
    return (
      <div className="card-research p-8 text-sm text-slate-500">
        Loading experimental findings...
      </div>
    );
  }

  // Group ablation by model
  const ablationByModel = ablation
    ? ['logistic_regression', 'svm', 'multinomial_nb'].map((mid) => {
        const entry: Record<string, string | number> = { model: mid };
        for (const r of ablation.ablation_results) {
          if (r.model_id === mid) entry[r.preprocessing_mode] = r.test_macro_f1;
        }
        return entry;
      })
    : [];

  const subData = summary.error_analysis.subreddit_breakdown;

  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <h2 className="font-serif text-3xl font-semibold text-slate-900">Research Findings</h2>
        <p className="text-sm text-slate-600">
          Verified experimental outputs generated strictly from executed runs on the untouched
          Dreaddit test partition.
        </p>
      </header>

      {/* Exp 2: Traditional ML vs Deep Learning */}
      <div className="grid md:grid-cols-2 gap-5">
        <div className="card-research p-6 space-y-2">
          <p className="text-xs uppercase tracking-wider font-semibold text-slate-500">
            Traditional ML (n = {summary.trad_vs_dl.traditional_ml.count})
          </p>
          <p className="font-mono text-2xl font-semibold text-slate-900">
            Mean Macro-F1: {summary.trad_vs_dl.traditional_ml.mean_macro_f1.toFixed(4)}
          </p>
          <p className="text-sm text-slate-600">
            Mean Acc: {summary.trad_vs_dl.traditional_ml.mean_accuracy.toFixed(4)} · Mean ROC-AUC:{' '}
            {summary.trad_vs_dl.traditional_ml.mean_roc_auc.toFixed(4)}
          </p>
          <p className="text-xs text-teal-800 font-medium">
            Best: {summary.trad_vs_dl.traditional_ml.best_model} (
            {summary.trad_vs_dl.traditional_ml.best_macro_f1.toFixed(4)})
          </p>
        </div>

        <div className="card-research p-6 space-y-2">
          <p className="text-xs uppercase tracking-wider font-semibold text-slate-500">
            Deep Learning (n = {summary.trad_vs_dl.deep_learning.count})
          </p>
          <p className="font-mono text-2xl font-semibold text-teal-700">
            Mean Macro-F1: {summary.trad_vs_dl.deep_learning.mean_macro_f1.toFixed(4)}
          </p>
          <p className="text-sm text-slate-600">
            Mean Acc: {summary.trad_vs_dl.deep_learning.mean_accuracy.toFixed(4)} · Mean ROC-AUC:{' '}
            {summary.trad_vs_dl.deep_learning.mean_roc_auc.toFixed(4)}
          </p>
          <p className="text-xs text-teal-800 font-medium">
            Best: {summary.trad_vs_dl.deep_learning.best_model} (
            {summary.trad_vs_dl.deep_learning.best_macro_f1.toFixed(4)})
          </p>
        </div>
      </div>

      {/* Exp 3: Preprocessing Ablation */}
      {ablation && (
        <div className="card-research p-6">
          <h3 className="font-serif text-lg font-semibold text-slate-900 mb-3">
            Experiment 3: Preprocessing Ablation Study (Test Macro-F1)
          </h3>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={ablationByModel}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="model" tick={{ fontSize: 12 }} />
                <YAxis domain={[0.6, 0.85]} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend />
                <Bar dataKey="raw" fill="#94A3B8" name="Raw" radius={[4, 4, 0, 0]} />
                <Bar dataKey="minimal" fill="#0D9488" name="Minimal" radius={[4, 4, 0, 0]} />
                <Bar dataKey="full" fill="#6366F1" name="Full" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* Exp 4: Subreddit Error Analysis */}
      <div className="card-research p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="font-serif text-lg font-semibold text-slate-900">
            Experiment 4: Error Breakdown by Subreddit ({summary.error_analysis.analyzed_model})
          </h3>
          <span className="badge-subtle bg-slate-100 text-slate-700 font-mono">
            Total Errors: {summary.error_analysis.total_errors} (FP:{' '}
            {summary.error_analysis.false_positives}, FN: {summary.error_analysis.false_negatives}) ·
            All-6 Unanimous Errors: {summary.error_analysis.unanimous_errors_across_all_6_models}
          </span>
        </div>
        <div className="h-80">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={subData} layout="vertical" margin={{ left: 30, right: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
              <XAxis type="number" domain={[0.4, 1.0]} tick={{ fontSize: 11 }} />
              <YAxis type="category" dataKey="subreddit" width={115} tick={{ fontSize: 11 }} />
              <Tooltip formatter={(v: number) => [v.toFixed(4), 'Accuracy']} />
              <Bar dataKey="accuracy" fill="#0284C7" radius={[0, 4, 4, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
