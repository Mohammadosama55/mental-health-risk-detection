import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Legend,
  ScatterChart,
  Scatter,
  ZAxis,
  CartesianGrid,
} from 'recharts';
import type { EvaluationReport } from '../types';

interface Props {
  summary: EvaluationReport | null;
}

export default function ComparisonPage({ summary }: Props) {
  if (!summary) {
    return (
      <div className="card-research p-8 text-sm text-slate-500">
        Loading verified model comparison results...
      </div>
    );
  }

  const chartData = summary.models.map((m) => ({
    name: m.display_name.replace('Logistic Regression', 'LogReg').replace('Support Vector Machine', 'SVM').replace('Multinomial Naive Bayes', 'MultinomialNB').replace('Random Forest', 'RandomForest'),
    Accuracy: m.accuracy,
    'Macro-F1': m.macro_f1,
    'ROC-AUC': m.roc_auc,
    'PR-AUC': m.pr_auc,
  }));

  const scatterData = summary.models.map((m) => ({
    name: m.display_name,
    latency: m.single_inference_ms,
    f1: m.macro_f1,
    sizeMb: Math.max(m.model_size_mb, 2),
  }));

  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <h2 className="font-serif text-3xl font-semibold text-slate-900">
          Model Comparison Dashboard
        </h2>
        <p className="text-sm text-slate-600">
          All six models evaluated on the identical untouched test split ({summary.test_samples}{' '}
          samples) with 1,000-resample bootstrap 95% confidence intervals.
        </p>
      </header>

      {/* Main Bar Chart */}
      <div className="card-research p-6">
        <h3 className="font-serif text-lg font-semibold text-slate-900 mb-4">
          Test Performance Across All Six Models
        </h3>
        <div className="h-80">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
              <XAxis dataKey="name" tick={{ fontSize: 12, fill: '#334155' }} />
              <YAxis domain={[0.5, 0.95]} tick={{ fontSize: 12, fill: '#64748B' }} />
              <Tooltip contentStyle={{ borderRadius: 10, fontSize: 12 }} />
              <Legend />
              <Bar dataKey="Accuracy" fill="#3B82F6" radius={[4, 4, 0, 0]} />
              <Bar dataKey="Macro-F1" fill="#0D9488" radius={[4, 4, 0, 0]} />
              <Bar dataKey="ROC-AUC" fill="#6366F1" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Metrics Table */}
      <div className="card-research overflow-hidden">
        <div className="p-5 border-b border-slate-100">
          <h3 className="font-serif text-lg font-semibold text-slate-900">
            Full Evaluation Matrix (Untouched Test Split)
          </h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-sm text-left">
            <thead className="bg-slate-50 text-slate-600 text-xs uppercase tracking-wider">
              <tr>
                <th className="px-4 py-3">Model</th>
                <th className="px-4 py-3">Family</th>
                <th className="px-4 py-3">Acc</th>
                <th className="px-4 py-3">Prec</th>
                <th className="px-4 py-3">Rec</th>
                <th className="px-4 py-3">Macro-F1 (95% CI)</th>
                <th className="px-4 py-3">ROC-AUC</th>
                <th className="px-4 py-3">PR-AUC</th>
                <th className="px-4 py-3">Train (s)</th>
                <th className="px-4 py-3">Latency (ms)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono text-xs">
              {summary.models.map((m) => (
                <tr key={m.model_id} className="hover:bg-slate-50/60">
                  <td className="px-4 py-3 font-sans font-medium text-slate-900">{m.display_name}</td>
                  <td className="px-4 py-3 font-sans text-slate-500">{m.family}</td>
                  <td className="px-4 py-3">{m.accuracy.toFixed(4)}</td>
                  <td className="px-4 py-3">{m.precision.toFixed(4)}</td>
                  <td className="px-4 py-3">{m.recall.toFixed(4)}</td>
                  <td className="px-4 py-3 font-semibold text-teal-800">
                    {m.macro_f1.toFixed(4)}{' '}
                    <span className="font-normal text-slate-400">
                      [{m.macro_f1_ci95[0].toFixed(3)}, {m.macro_f1_ci95[1].toFixed(3)}]
                    </span>
                  </td>
                  <td className="px-4 py-3">{m.roc_auc.toFixed(4)}</td>
                  <td className="px-4 py-3">{m.pr_auc.toFixed(4)}</td>
                  <td className="px-4 py-3">{m.train_time_sec.toFixed(2)}</td>
                  <td className="px-4 py-3">{m.single_inference_ms.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Confusion matrices */}
      <div className="space-y-3">
        <h3 className="font-serif text-lg font-semibold text-slate-900">Confusion Matrices</h3>
        <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-4">
          {summary.models.map((m) => {
            const [[tn, fp], [fn, tp]] = m.confusion_matrix;
            return (
              <div key={m.model_id} className="card-research p-4 space-y-3">
                <div className="flex items-center justify-between">
                  <span className="font-medium text-sm text-slate-900">{m.display_name}</span>
                  <span className="font-mono text-xs text-teal-700">
                    F1 {m.macro_f1.toFixed(3)}
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-1.5 text-center font-mono text-xs">
                  <div className="p-3 rounded-lg bg-teal-50 border border-teal-100">
                    <div className="text-[10px] font-sans text-teal-700">TN (No Stress)</div>
                    <div className="text-lg font-semibold text-slate-900">{tn}</div>
                  </div>
                  <div className="p-3 rounded-lg bg-rose-50 border border-rose-100">
                    <div className="text-[10px] font-sans text-rose-700">FP</div>
                    <div className="text-lg font-semibold text-slate-900">{fp}</div>
                  </div>
                  <div className="p-3 rounded-lg bg-amber-50 border border-amber-100">
                    <div className="text-[10px] font-sans text-amber-800">FN</div>
                    <div className="text-lg font-semibold text-slate-900">{fn}</div>
                  </div>
                  <div className="p-3 rounded-lg bg-teal-100/70 border border-teal-200">
                    <div className="text-[10px] font-sans text-teal-800">TP (Stress)</div>
                    <div className="text-lg font-semibold text-slate-900">{tp}</div>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Efficiency scatter + McNemar */}
      <div className="grid lg:grid-cols-2 gap-5">
        <div className="card-research p-6">
          <h3 className="font-serif text-lg font-semibold text-slate-900 mb-3">
            Macro-F1 vs. Single-Sample Latency
          </h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis
                  type="number"
                  dataKey="latency"
                  name="Latency (ms)"
                  tick={{ fontSize: 11 }}
                />
                <YAxis
                  type="number"
                  dataKey="f1"
                  name="Macro-F1"
                  domain={['auto', 'auto']}
                  tick={{ fontSize: 11 }}
                />
                <ZAxis type="number" dataKey="sizeMb" range={[80, 320]} />
                <Tooltip
                  cursor={{ strokeDasharray: '3 3' }}
                  formatter={(value: number, name: string) => [
                    typeof value === 'number' ? value.toFixed(3) : value,
                    name,
                  ]}
                  labelFormatter={(_, payload) => payload?.[0]?.payload?.name ?? ''}
                />
                <Scatter data={scatterData} fill="#0D9488" />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card-research p-6">
          <h3 className="font-serif text-lg font-semibold text-slate-900 mb-3">
            McNemar Exact Paired Significance Tests
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead className="bg-slate-50 text-slate-600 uppercase">
                <tr>
                  <th className="px-3 py-2">Comparison</th>
                  <th className="px-3 py-2">A only</th>
                  <th className="px-3 py-2">B only</th>
                  <th className="px-3 py-2">p-value</th>
                  <th className="px-3 py-2">Sig (0.05)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono">
                {Object.entries(summary.mcnemar_tests).map(([key, v]) => (
                  <tr key={key}>
                    <td className="px-3 py-2 font-sans text-slate-800">
                      {key.replace(/_vs_/g, ' vs. ').replace(/_/g, ' ')}
                    </td>
                    <td className="px-3 py-2">{v.b_only_a}</td>
                    <td className="px-3 py-2">{v.c_only_b}</td>
                    <td className="px-3 py-2">{v.p_value.toFixed(4)}</td>
                    <td className="px-3 py-2 font-sans">
                      <span
                        className={`badge-subtle ${
                          v.significant_0_05
                            ? 'bg-teal-50 text-teal-800'
                            : 'bg-slate-100 text-slate-600'
                        }`}
                      >
                        {v.significant_0_05 ? 'Significant' : 'Not sig.'}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
