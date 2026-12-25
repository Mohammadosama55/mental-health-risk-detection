import { ShieldCheck, AlertTriangle, BookOpen } from 'lucide-react';

export default function EthicsPage() {
  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <h2 className="font-serif text-3xl font-semibold text-slate-900">About &amp; Ethics</h2>
        <p className="text-sm text-slate-600">
          Responsible AI safeguards, privacy protections, known limitations, and recent 2024–2026
          research context.
        </p>
      </header>

      <div className="grid md:grid-cols-2 gap-5">
        <div className="card-research p-6 space-y-3">
          <div className="flex items-center gap-2 text-teal-800 font-semibold">
            <ShieldCheck className="w-5 h-5" /> Privacy &amp; Data Safeguards
          </div>
          <ul className="text-sm text-slate-600 space-y-2 list-disc pl-5">
            <li>Zero-retention inference: user text is processed strictly in memory and never saved or logged.</li>
            <li>No user accounts, tracking cookies, or personal identifiers are collected.</li>
            <li>Training uses only the publicly published Dreaddit benchmark dataset (no unauthorized scraping).</li>
            <li>Handles and URLs are stripped prior to training to mitigate shortcut leakage and exposure.</li>
          </ul>
        </div>

        <div className="card-research p-6 space-y-3">
          <div className="flex items-center gap-2 text-amber-800 font-semibold">
            <AlertTriangle className="w-5 h-5" /> Limitations &amp; Prohibited Uses
          </div>
          <ul className="text-sm text-slate-600 space-y-2 list-disc pl-5">
            <li><strong>Not a clinical tool:</strong> Predictions indicate stress-related language patterns, never psychiatric diagnoses.</li>
            <li><strong>Domain shift:</strong> Trained on English Reddit segments; performance may drop on other platforms, dialects, or cultures.</li>
            <li><strong>Explanation caveats:</strong> LIME/SHAP reflect local model sensitivity, not clinical causality or ground-truth intent.</li>
            <li><strong>Prohibited:</strong> Must not be used for employment screening, surveillance, insurance, or eligibility decisions.</li>
          </ul>
        </div>
      </div>

      <div className="card-research p-6 space-y-3">
        <div className="flex items-center gap-2 text-slate-900 font-semibold">
          <BookOpen className="w-5 h-5 text-teal-700" /> Recent References (2024–2026)
        </div>
        <ol className="text-xs text-slate-600 space-y-2 list-decimal pl-5 leading-relaxed">
          <li>
            H.-Y. Phan Nguyen, P.-L. Ly, D.-M. Le, and T.-H. Do, &ldquo;Real-time stress detection on social network posts using big data technology,&rdquo; <em>arXiv:2411.04532</em>, 2024.
          </li>
          <li>
            N. Oryngozha, P. Shamoi, and A. Igali, &ldquo;Detection and Analysis of Stress-Related Posts in Reddit&rsquo;s Academic Communities,&rdquo; <em>IEEE Access</em>, vol. 12, 2024 (arXiv:2312.01050 rev. Mar 2024).
          </li>
          <li>
            &ldquo;Explainable AI for Mental Disorder Detection on Social Media: A Survey and Outlook,&rdquo; <em>IEEE Trans. Artificial Intelligence</em> / <em>arXiv:2406.05984</em>, 2024.
          </li>
          <li>
            &ldquo;Explainable Depression Detection Using Large Language Models on Social Media Data,&rdquo; <em>Proc. CLPsych 2024</em>, ACL Anthology <code>2024.clpsych-1.8</code>.
          </li>
          <li>
            &ldquo;Explainable AI for Mental Health Emergency Returns: Integrating LLMs with Predictive Modeling,&rdquo; <em>arXiv:2502.00025</em>, 2025.
          </li>
          <li>
            &ldquo;Explainable Depression Detection in Clinical Interviews with Personalized Retrieval-Augmented Generation (RED),&rdquo; <em>Findings of ACL 2025</em>, <code>2025.findings-acl.517</code>.
          </li>
          <li>
            &ldquo;MentalGLM Series: Explainable Large Language Models for Mental Health Analysis on Chinese Social Media,&rdquo; <em>EMNLP 2025</em>, <code>2025.emnlp-main.686</code>.
          </li>
          <li>
            &ldquo;StressRoBERTa: Cross-Condition Transfer Learning from Depression, Anxiety, and PTSD to Stress Detection,&rdquo; <em>Proc. HeaLing 2026</em>, <code>2026.healing-1.27</code>.
          </li>
        </ol>
      </div>
    </div>
  );
}
