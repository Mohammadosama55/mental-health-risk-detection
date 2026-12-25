import type { DatasetManifest } from '../types';

interface Props {
  dataset: DatasetManifest | null;
}

export default function MethodologyPage({ dataset }: Props) {
  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <h2 className="font-serif text-3xl font-semibold text-slate-900">Research Methodology</h2>
        <p className="text-sm text-slate-600">
          Dataset provenance, leakage-resistant partitioning, text preprocessing pipelines, and
          architecture specifications across all six models.
        </p>
      </header>

      {/* Dataset Card */}
      <div className="card-research p-6 space-y-4">
        <h3 className="font-serif text-xl font-semibold text-slate-900">
          Dataset &amp; Leakage-Resistant Splitting
        </h3>
        {dataset ? (
          <>
            <div className="grid sm:grid-cols-3 gap-4">
              {(['train', 'val', 'test'] as const).map((split) => {
                const s = dataset.splits[split];
                return (
                  <div key={split} className="p-4 rounded-xl bg-slate-50 border border-slate-200">
                    <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                      {split} Partition
                    </div>
                    <div className="mt-1 font-mono text-2xl font-semibold text-slate-900">
                      {s.n_samples.toLocaleString()}
                    </div>
                    <div className="mt-1 text-xs text-slate-600">
                      Stress rate: {(s.stress_rate * 100).toFixed(1)}% · Mean len:{' '}
                      {s.word_len_mean} words
                    </div>
                    <div className="text-xs text-slate-500">
                      Unique post IDs: {s.unique_post_ids.toLocaleString()}
                    </div>
                  </div>
                );
              })}
            </div>
            <div className="text-xs text-slate-600 space-y-1 font-mono bg-slate-50 p-4 rounded-xl border border-slate-200">
              <div>Source: {dataset.source_identifier}</div>
              <div>Split Method: {dataset.split_method}</div>
              <div>
                Zero-leakage verified:{' '}
                {String(dataset.leakage_audit.post_split_zero_leakage_verified)}
              </div>
              <div>
                Cross-split overlaps removed from test:{' '}
                {String(dataset.leakage_audit.cross_split_rows_removed_from_test)}
              </div>
              <div>
                Duplicates removed (train / test):{' '}
                {String(dataset.leakage_audit.duplicates_removed_within_train)} /{' '}
                {String(dataset.leakage_audit.duplicates_removed_within_test)}
              </div>
            </div>
          </>
        ) : (
          <p className="text-sm text-slate-500">Loading dataset manifest...</p>
        )}
      </div>

      {/* Six Models */}
      <div className="card-research p-6 space-y-4">
        <h3 className="font-serif text-xl font-semibold text-slate-900">
          Six Independently Implemented Models
        </h3>
        <div className="grid md:grid-cols-2 gap-4 text-sm">
          {[
            {
              title: '1. Logistic Regression (TF-IDF)',
              desc: 'Sublinear TF-IDF (1–2 n-grams, max 15k features) with L2-regularized Logistic Regression. Regularization C tuned on validation Macro-F1.',
            },
            {
              title: '2. Support Vector Machine (Calibrated LinearSVC)',
              desc: 'LinearSVC wrapped in 5-fold sigmoid CalibratedClassifierCV for well-calibrated probabilities, ROC-AUC/PR-AUC, and LIME/SHAP explanations.',
            },
            {
              title: '3. Multinomial Naive Bayes (TF-IDF)',
              desc: 'Fast probabilistic baseline over TF-IDF n-gram counts with Laplace/Lidstone smoothing alpha tuned on validation Macro-F1.',
            },
            {
              title: '4. Random Forest (TF-IDF)',
              desc: 'Ensemble of 300 decision trees tuned over max_depth and min_samples_leaf, evaluated across 3 random seeds for variance reporting.',
            },
            {
              title: '5. BiLSTM (PyTorch + Attention Pooling)',
              desc: '2-layer Bidirectional LSTM (embed=128, hidden=128, dropout=0.35) with combined additive attention and masked max pooling, trained with AdamW across 3 seeds.',
            },
            {
              title: '6. DistilBERT (Hugging Face Transformer)',
              desc: 'Pretrained distilbert-base-uncased fine-tuned with linear warmup, AdamW, gradient clipping, and mixed-precision (FP16) on CUDA across 3 seeds.',
            },
          ].map((m) => (
            <div key={m.title} className="p-4 rounded-xl border border-slate-200 bg-white space-y-1">
              <div className="font-semibold text-slate-900">{m.title}</div>
              <p className="text-xs text-slate-600 leading-relaxed">{m.desc}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Preprocessing */}
      <div className="card-research p-6 space-y-3">
        <h3 className="font-serif text-xl font-semibold text-slate-900">
          Preprocessing Pipelines (Ablation Design)
        </h3>
        <ul className="text-sm text-slate-600 space-y-2 list-disc pl-5">
          <li>
            <strong>Raw:</strong> Whitespace normalization only; preserves punctuation, casing,
            URLs, and handles.
          </li>
          <li>
            <strong>Minimal (Primary):</strong> Strips HTML entities, URLs, user handles, and
            subreddit tags (reducing shortcut leakage) while lowercasing and preserving negations
            and punctuation cues.
          </li>
          <li>
            <strong>Full:</strong> Minimal cleaning plus non-alphanumeric removal and
            negation-preserving stopword filtering.
          </li>
        </ul>
      </div>
    </div>
  );
}
