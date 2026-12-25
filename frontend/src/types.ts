export type ModelId =
  | 'logistic_regression'
  | 'svm'
  | 'multinomial_nb'
  | 'random_forest'
  | 'bilstm'
  | 'distilbert';

export interface ModelMeta {
  model_id: ModelId;
  display_name: string;
  family: string;
  loaded: boolean;
}

export interface AttributionItem {
  token: string;
  weight: number;
}

export interface PredictionResult {
  model_id: string;
  display_name: string;
  family: string;
  predicted_label: number;
  predicted_class: string;
  probability_stress: number;
  probability_no_stress: number;
  confidence: number;
  uncertainty_entropy: number;
  uncertainty_band: string;
  latency_ms: number;
  preprocessing_applied: string;
  cleaned_preview: string;
  lime_attributions: AttributionItem[] | null;
  shap_attributions: AttributionItem[] | null;
  disclaimer: string;
  privacy_notice: string;
}

export interface ModelEvalRow {
  model_id: ModelId;
  display_name: string;
  family: string;
  accuracy: number;
  precision: number;
  recall: number;
  macro_f1: number;
  weighted_f1: number;
  roc_auc: number;
  pr_auc: number;
  confusion_matrix: [[number, number], [number, number]];
  accuracy_ci95: [number, number];
  macro_f1_ci95: [number, number];
  roc_auc_ci95: [number, number];
  train_time_sec: number;
  single_inference_ms: number;
  batch_per_sample_ms: number;
  model_size_mb: number;
}

export interface EvaluationReport {
  test_samples: number;
  models: ModelEvalRow[];
  trad_vs_dl: {
    traditional_ml: {
      count: number;
      mean_accuracy: number;
      mean_macro_f1: number;
      mean_roc_auc: number;
      best_model: string;
      best_macro_f1: number;
    };
    deep_learning: {
      count: number;
      mean_accuracy: number;
      mean_macro_f1: number;
      mean_roc_auc: number;
      best_model: string;
      best_macro_f1: number;
    };
  };
  mcnemar_tests: Record<
    string,
    { b_only_a: number; c_only_b: number; p_value: number; significant_0_05: boolean }
  >;
  error_analysis: {
    analyzed_model: string;
    total_test_samples: number;
    total_errors: number;
    false_positives: number;
    false_negatives: number;
    unanimous_errors_across_all_6_models: number;
    subreddit_breakdown: Array<{
      subreddit: string;
      n_samples: number;
      accuracy: number;
      macro_f1: number;
      false_positives: number;
      false_negatives: number;
    }>;
    length_bucket_breakdown: Array<{
      word_len_bucket: string;
      n_samples: number;
      accuracy: number;
    }>;
    high_confidence_false_positives: Array<{
      subreddit: string;
      word_len: number;
      true_label: number;
      pred_prob: number;
      excerpt: string;
    }>;
    high_confidence_false_negatives: Array<{
      subreddit: string;
      word_len: number;
      true_label: number;
      pred_prob: number;
      excerpt: string;
    }>;
  };
}

export interface AblationReport {
  ablation_results: Array<{
    preprocessing_mode: string;
    model_id: string;
    val_macro_f1: number;
    test_accuracy: number;
    test_macro_f1: number;
    test_roc_auc: number;
  }>;
}

export interface XaiReport {
  summary_by_model: Record<
    string,
    {
      n_audited: number;
      lime_vs_shap_jaccard_top5_mean: number;
      lime_vs_shap_jaccard_top5_std: number;
      lime_vs_shap_spearman_mean: number | null;
      n_spearman_pairs: number;
      lime_seed_stability_jaccard5_mean: number;
      lime_comprehensiveness_mean: number;
      shap_comprehensiveness_mean: number;
      lime_avg_sec: number;
      shap_avg_sec: number;
    }
  >;
  global_linear_features: {
    top_stress_terms: Array<{ term: string; coef: number }>;
    top_no_stress_terms: Array<{ term: string; coef: number }>;
  };
  sample_explanations: Array<{
    model_id: string;
    subreddit: string;
    true_label: number;
    pred_label: number;
    prob_stress: number;
    is_correct: boolean;
    excerpt: string;
    lime: AttributionItem[];
    shap: AttributionItem[];
    jaccard_top5: number;
    lime_faithfulness_drop: number;
    shap_faithfulness_drop: number;
  }>;
}

export interface DatasetManifest {
  dataset_name: string;
  source_identifier: string;
  split_method: string;
  raw_counts: { train: number; test: number };
  leakage_audit: Record<string, number | boolean>;
  splits: Record<
    string,
    {
      n_samples: number;
      label_counts: Record<string, number>;
      stress_rate: number;
      unique_post_ids: number;
      word_len_mean: number;
      word_len_median: number;
      word_len_p95: number;
      subreddit_counts: Record<string, number>;
    }
  >;
  sha256: Record<string, string>;
}
