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
import type { XaiReport } from '../types';

interface Props {
  xai: XaiReport | null;
}

export default function XaiPage({ xai }: Props) {
  const [selectedIdx, setSelectedIdx] = useState(0);

  if (!xai) {
    return (
      <div className="card-research p-8 text-sm text-slate-500">
        Loading Explainable AI audit results...
      </div>
    );
  }

  const globalData = [
    ...xai.global_linear_features.top_no_stress_terms.slice(0, 10),
    ...xai.global_linear_features.top_stress_terms.slice(0, 10).reverse(),
  ];

  const sample = xai.sample_explanations[selectedIdx];

  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <h2 className="font-serif text-3xl font-semibold text-slate-900">
          Explainable AI Dashboard
        </h2>
        <p className="text-sm text-slate-600">
          Cross-method consistency, perturbation stability, and deletion faithfulness evaluation
          comparing LIME and SHAP on correct and misclassified test instances.
        </p>
      </header>

      {/* Audit Metrics Table */}
      <div className="card-research overflow-hidden">
        <div className="p-5 border-b border-slate-100">
          <h3 className="font-serif text-lg font-semibold text-slate-900">
            LIME vs. SHAP Quantitative Audit
          </h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-50 text-slate-600 uppercase">
              <tr>
                <th className="px-4 py-3">Model</th>
                <th className="px-4 py-3">Audited</th>
                <th className="px-4 py-3">Jaccard@5 (LIME↔SHAP)</th>
                <th className="px-4 py-3">Spearman</th>
                <th className="px-4 py-3">LIME Seed Stability</th>
                <th className="px-4 py-3">LIME Comprehensiveness</th>
                <th className="px-4 py-3">SHAP Comprehensiveness</th>
                <th className="px-4 py-3">Avg Time (LIME / SHAP)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono">
              {Object.entries(xai.summary_by_model).map(([mid, s]) => (
                <tr key={mid}>
                  <td className="px-4 py-3 font-sans font-medium text-slate-900">{mid}</td>
                  <td className="px-4 py-3">{s.n_audited}</td>
                  <td className="px-4 py-3 font-semibold text-teal-800">
                    {s.lime_vs_shap_jaccard_top5_mean.toFixed(3)} ±{' '}
                    {s.lime_vs_shap_jaccard_top5_std.toFixed(3)}
                  </td>
                  <td className="px-4 py-3">
                    {s.lime_vs_shap_spearman_mean !== null
                      ? s.lime_vs_shap_spearman_mean.toFixed(3)
                      : 'n/a'}
                  </td>
                  <td className="px-4 py-3">{s.lime_seed_stability_jaccard5_mean.toFixed(3)}</td>
                  <td className="px-4 py-3">{s.lime_comprehensiveness_mean.toFixed(4)}</td>
                  <td className="px-4 py-3">{s.shap_comprehensiveness_mean.toFixed(4)}</td>
                  <td className="px-4 py-3">
                    {s.lime_avg_sec.toFixed(2)}s / {s.shap_avg_sec.toFixed(2)}s
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Global Features */}
      <div className="card-research p-6">
        <h3 className="font-serif text-lg font-semibold text-slate-900 mb-1">
          Global TF-IDF Logistic Regression Indicators
        </h3>
        <p className="text-xs text-slate-500 mb-4">
          Positive coefficients push predictions toward Stress; negative coefficients push toward
          No Stress.
        </p>
        <div className="h-96">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={globalData} layout="vertical" margin={{ left: 20, right: 20 }}>
              <XAxis type="number" tick={{ fontSize: 11 }} />
              <YAxis type="category" dataKey="term" width={110} tick={{ fontSize: 11 }} />
              <Tooltip formatter={(v: number) => [v.toFixed(4), 'Coefficient']} />
              <ReferenceLine x={0} stroke="#64748B" />
              <Bar dataKey="coef" radius={[3, 3, 3, 3]}>
                {globalData.map((d, i) => (
                  <Cell key={i} fill={d.coef >= 0 ? '#E11D48' : '#0D9488'} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Audited Sample Explorer */}
      {sample && (
        <div className="card-research p-6 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h3 className="font-serif text-lg font-semibold text-slate-900">
              Audited DistilBERT Test Instances
            </h3>
            <div className="flex flex-wrap gap-1.5">
              {xai.sample_explanations.map((s, idx) => (
                <button
                  key={idx}
                  onClick={() => setSelectedIdx(idx)}
                  className={`px-2.5 py-1 rounded-lg text-xs font-medium border ${
                    selectedIdx === idx
                      ? 'bg-slate-900 text-white border-slate-900'
                      : s.is_correct
                      ? 'bg-teal-50 text-teal-800 border-teal-200'
                      : 'bg-rose-50 text-rose-800 border-rose-200'
                  }`}
                >
                  #{idx + 1} {s.is_correct ? '✓' : '✗'}
                </button>
              ))}
            </div>
          </div>

          <div className="p-4 rounded-xl bg-slate-50 border border-slate-200 text-sm text-slate-700 space-y-2">
            <div className="flex flex-wrap gap-2 text-xs">
              <span className="badge-subtle bg-white border border-slate-200">
                r/{sample.subreddit}
              </span>
              <span className="badge-subtle bg-white border border-slate-200">
                True: {sample.true_label === 1 ? 'Stress' : 'No Stress'}
              </span>
              <span className="badge-subtle bg-white border border-slate-200">
                Pred: {sample.pred_label === 1 ? 'Stress' : 'No Stress'} (
                {(sample.prob_stress * 100).toFixed(1)}%)
              </span>
              <span className="badge-subtle bg-white border border-slate-200 font-mono">
                Jaccard@5: {sample.jaccard_top5.toFixed(2)}
              </span>
            </div>
            <p className="italic">"{sample.excerpt}"</p>
          </div>

          <div className="grid md:grid-cols-2 gap-4">
            <div className="p-4 rounded-xl border border-slate-200">
              <h4 className="font-medium text-sm text-slate-900 mb-2">
                LIME (drop: {sample.lime_faithfulness_drop.toFixed(4)})
              </h4>
              <div className="space-y-1.5 font-mono text-xs">
                {sample.lime.map((item, i) => (
                  <div key={i} className="flex justify-between">
                    <span>{item.token}</span>
                    <span className={item.weight >= 0 ? 'text-rose-700' : 'text-teal-700'}>
                      {item.weight >= 0 ? '+' : ''}
                      {item.weight.toFixed(4)}
                    </span>
                  </div>
                ))}
              </div>
            </div>
            <div className="p-4 rounded-xl border border-slate-200">
              <h4 className="font-medium text-sm text-slate-900 mb-2">
                SHAP (drop: {sample.shap_faithfulness_drop.toFixed(4)})
              </h4>
              <div className="space-y-1.5 font-mono text-xs">
                {sample.shap.map((item, i) => (
                  <div key={i} className="flex justify-between">
                    <span>{item.token}</span>
                    <span className={item.weight >= 0 ? 'text-rose-700' : 'text-teal-700'}>
                      {item.weight >= 0 ? '+' : ''}
                      {item.weight.toFixed(4)}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
