import { useEffect, useState } from 'react';
import {
  Home,
  SearchCheck,
  BarChart3,
  Eye,
  BookMarked,
  FlaskConical,
  ShieldCheck,
  Menu,
  X,
} from 'lucide-react';
import { api } from './api';
import type {
  AblationReport,
  DatasetManifest,
  EvaluationReport,
  ModelMeta,
  XaiReport,
} from './types';
import HomePage from './pages/HomePage';
import AnalyzePage from './pages/AnalyzePage';
import ComparisonPage from './pages/ComparisonPage';
import XaiPage from './pages/XaiPage';
import MethodologyPage from './pages/MethodologyPage';
import FindingsPage from './pages/FindingsPage';
import EthicsPage from './pages/EthicsPage';

const NAV_ITEMS = [
  { id: 'home', label: 'Home', icon: Home },
  { id: 'analyze', label: 'AI Text Analysis', icon: SearchCheck },
  { id: 'comparison', label: 'Model Comparison', icon: BarChart3 },
  { id: 'xai', label: 'Explainable AI', icon: Eye },
  { id: 'methodology', label: 'Methodology', icon: BookMarked },
  { id: 'findings', label: 'Research Findings', icon: FlaskConical },
  { id: 'ethics', label: 'About & Ethics', icon: ShieldCheck },
];

export default function App() {
  const [activePage, setActivePage] = useState('home');
  const [menuOpen, setMenuOpen] = useState(false);
  const [models, setModels] = useState<ModelMeta[]>([]);
  const [summary, setSummary] = useState<EvaluationReport | null>(null);
  const [ablation, setAblation] = useState<AblationReport | null>(null);
  const [xai, setXai] = useState<XaiReport | null>(null);
  const [dataset, setDataset] = useState<DatasetManifest | null>(null);
  const [apiStatus, setApiStatus] = useState<'loading' | 'online' | 'offline'>('loading');

  useEffect(() => {
    Promise.allSettled([
      api.health(),
      api.models(),
      api.summary(),
      api.ablation(),
      api.xai(),
      api.dataset(),
    ]).then(([healthRes, modelsRes, sumRes, ablRes, xaiRes, dsRes]) => {
      if (healthRes.status === 'fulfilled') setApiStatus('online');
      else setApiStatus('offline');
      if (modelsRes.status === 'fulfilled') setModels(modelsRes.value.models);
      if (sumRes.status === 'fulfilled') setSummary(sumRes.value);
      if (ablRes.status === 'fulfilled') setAblation(ablRes.value);
      if (xaiRes.status === 'fulfilled') setXai(xaiRes.value);
      if (dsRes.status === 'fulfilled') setDataset(dsRes.value);
    });
  }, []);

  const navigate = (page: string) => {
    setActivePage(page);
    setMenuOpen(false);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  return (
    <div className="min-h-screen flex flex-col">
      {/* Top Navbar */}
      <header className="sticky top-0 z-30 bg-white/90 backdrop-blur-md border-b border-slate-200/80">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
          <button
            onClick={() => navigate('home')}
            className="flex items-center gap-2.5 text-left shrink-0"
          >
            <div className="w-8 h-8 rounded-lg bg-teal-700 text-white flex items-center justify-center font-serif font-semibold text-lg">
              S
            </div>
            <div>
              <div className="font-serif font-semibold text-slate-900 leading-none">StressLens</div>
              <div className="text-[10px] text-slate-500 mt-0.5">XAI Capstone Research</div>
            </div>
          </button>

          <nav className="hidden lg:flex items-center gap-1">
            {NAV_ITEMS.map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                onClick={() => navigate(id)}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
                  activePage === id
                    ? 'bg-teal-50 text-teal-800'
                    : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                {label}
              </button>
            ))}
          </nav>

          <div className="flex items-center gap-3">
            <span
              className={`badge-subtle ${
                apiStatus === 'online'
                  ? 'bg-teal-50 text-teal-800 border border-teal-200'
                  : apiStatus === 'offline'
                  ? 'bg-rose-50 text-rose-800 border border-rose-200'
                  : 'bg-slate-100 text-slate-600'
              }`}
            >
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  apiStatus === 'online'
                    ? 'bg-teal-600'
                    : apiStatus === 'offline'
                    ? 'bg-rose-500'
                    : 'bg-slate-400'
                }`}
              />
              {apiStatus === 'online'
                ? 'API Online'
                : apiStatus === 'offline'
                ? 'API Offline'
                : 'Connecting'}
            </span>
            <button
              onClick={() => setMenuOpen((o) => !o)}
              className="lg:hidden p-2 rounded-lg text-slate-600 hover:bg-slate-100"
              aria-label="Toggle menu"
            >
              {menuOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
            </button>
          </div>
        </div>

        {/* Mobile Nav */}
        {menuOpen && (
          <div className="lg:hidden border-t border-slate-200 bg-white px-4 py-3 space-y-1">
            {NAV_ITEMS.map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                onClick={() => navigate(id)}
                className={`w-full flex items-center gap-2 px-3 py-2 rounded-lg text-sm font-medium ${
                  activePage === id
                    ? 'bg-teal-50 text-teal-800'
                    : 'text-slate-700 hover:bg-slate-100'
                }`}
              >
                <Icon className="w-4 h-4" />
                {label}
              </button>
            ))}
          </div>
        )}
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-8">
        {activePage === 'home' && (
          <HomePage summary={summary} dataset={dataset} onNavigate={navigate} />
        )}
        {activePage === 'analyze' && <AnalyzePage models={models} />}
        {activePage === 'comparison' && <ComparisonPage summary={summary} />}
        {activePage === 'xai' && <XaiPage xai={xai} />}
        {activePage === 'methodology' && <MethodologyPage dataset={dataset} />}
        {activePage === 'findings' && <FindingsPage summary={summary} ablation={ablation} />}
        {activePage === 'ethics' && <EthicsPage />}
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-200 bg-white mt-12">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-6 flex flex-col sm:flex-row items-center justify-between gap-2 text-xs text-slate-500">
          <span>
            StressLens Capstone · Original Research Implementation · Non-Diagnostic Tool
          </span>
          <span>6 Trained Models · LIME &amp; SHAP · Zero-Retention Inference</span>
        </div>
      </footer>
    </div>
  );
}
