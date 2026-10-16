import React, { useEffect, useState } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  History,
  RefreshCw,
  Scale,
} from 'lucide-react';
import { api } from '../api/client';
import type { ModelDetailsResponse, ModelVersion } from '../api/types';

export const ModelPage: React.FC = () => {
  const [modelData, setModelData] = useState<ModelDetailsResponse | null>(null);
  const [versions, setVersions] = useState<ModelVersion[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const fetchModel = async () => {
    setLoading(true);
    setError(null);
    try {
      const [data, vers] = await Promise.all([
        api.getModelDetails(),
        api.getModelVersions().catch(() => []),
      ]);
      setModelData(data);
      setVersions(vers);
    } catch (err: unknown) {
      if (err instanceof Error) {
        setError(err.message);
      } else {
        setError('Failed to load active model details.');
      }
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchModel();
  }, []);

  if (loading) {
    return (
      <div className="p-8 max-w-7xl mx-auto space-y-6">
        <div className="h-8 bg-slate-200 rounded w-1/4 animate-pulse" />
        <div className="h-24 bg-slate-100 rounded-xl animate-pulse" />
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          {[1, 2, 3, 4].map((i) => (
            <div key={i} className="h-28 bg-slate-100 rounded-xl animate-pulse" />
          ))}
        </div>
      </div>
    );
  }

  if (error || !modelData || !modelData.metrics || !modelData.metadata) {
    return (
      <div className="p-8 max-w-7xl mx-auto">
        <div className="bg-rose-50 border border-rose-200 rounded-xl p-6 text-rose-800 flex items-start gap-3">
          <AlertCircle className="w-5 h-5 text-rose-600 mt-0.5 shrink-0" />
          <div>
            <h3 className="text-base font-semibold">Model Artifacts Unavailable</h3>
            <p className="text-sm mt-1">
              {error ||
                'Active model metadata.json or metrics.json could not be loaded from backend/models/active.'}
            </p>
            <button
              onClick={fetchModel}
              className="mt-3 inline-flex items-center gap-2 px-3 py-1.5 bg-rose-600 text-white text-xs font-medium rounded-md hover:bg-rose-700 transition"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              Retry
            </button>
          </div>
        </div>
      </div>
    );
  }

  const { metadata, metrics } = modelData;
  const activeMetrics = metrics.active_model;
  const comparison = metrics.comparison_model;
  const labels = activeMetrics.labels || Object.keys(activeMetrics.per_category);

  return (
    <div className="p-6 md:p-8 max-w-7xl mx-auto space-y-8">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <span className="text-xs font-mono font-semibold text-slate-400">ACTIVE ARTIFACT</span>
            <span className="px-2 py-0.5 bg-emerald-100 text-emerald-800 text-xs font-bold rounded font-mono">
              v{metadata.version.replace(/^v/, '')}
            </span>
          </div>
          <h1 className="text-2xl font-bold text-slate-900 tracking-tight mt-0.5">
            Model Evaluation & Architecture
          </h1>
          <p className="text-sm text-slate-500 mt-1">
            Exact empirical test metrics, confusion matrix, and comparative baseline benchmarks.
          </p>
        </div>
        <button
          onClick={fetchModel}
          title="Refresh model metrics"
          className="p-2 text-slate-600 hover:text-slate-900 hover:bg-slate-100 rounded-lg border border-slate-200 transition self-start sm:self-auto"
        >
          <RefreshCw className="w-4 h-4" />
        </button>
      </div>

      {/* SYNTHETIC DATA MANDATORY BANNER */}
      <div className="bg-amber-50 border-2 border-amber-300 rounded-xl p-5 text-amber-900 space-y-1.5 shadow-xs">
        <div className="flex items-center gap-2 font-bold text-sm tracking-wide text-amber-950">
          <AlertTriangle className="w-5 h-5 text-amber-700 shrink-0" />
          <span>SYNTHETIC DATA; NOT REAL-WORLD PERFORMANCE</span>
        </div>
        <p className="text-xs text-amber-800 leading-relaxed pl-7">
          This model was trained on 1,328 compositional synthetic tickets and evaluated on 360 held-out test tickets (with near-duplicate pruning at cosine similarity ≥ 0.85).
          These figures demonstrate model calibration, baseline pipelines, and anti-leakage guards for portfolio review, not production enterprise operations.
        </p>
      </div>

      {/* Primary KPI Metrics Grid */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-xs">
          <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider block">
            Test Accuracy
          </span>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-3xl font-extrabold text-slate-900 font-mono">
              {(activeMetrics.accuracy * 100).toFixed(2)}%
            </span>
          </div>
          <span className="text-2xs text-slate-400 mt-1 block">
            Evaluated on {metadata.n_test} held-out test rows
          </span>
        </div>

        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-xs">
          <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider block">
            Macro F1-Score
          </span>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-3xl font-extrabold text-blue-600 font-mono">
              {activeMetrics.macro_f1.toFixed(4)}
            </span>
          </div>
          <span className="text-2xs text-slate-400 mt-1 block">
            Unweighted mean across all 6 classes
          </span>
        </div>

        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-xs">
          <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider block">
            Macro Precision
          </span>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-3xl font-extrabold text-slate-900 font-mono">
              {(activeMetrics.macro_precision * 100).toFixed(2)}%
            </span>
          </div>
          <span className="text-2xs text-slate-400 mt-1 block">
            Average precision per category
          </span>
        </div>

        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-xs">
          <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider block">
            Macro Recall
          </span>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-3xl font-extrabold text-slate-900 font-mono">
              {(activeMetrics.macro_recall * 100).toFixed(2)}%
            </span>
          </div>
          <span className="text-2xs text-slate-400 mt-1 block">
            Average recall per category
          </span>
        </div>
      </div>

      {/* Model Rationale & Algorithm Comparison */}
      <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-xs space-y-4">
        <div className="flex items-center gap-2 border-b border-slate-100 pb-3">
          <Scale className="w-5 h-5 text-blue-600" />
          <h2 className="text-base font-bold text-slate-900">
            Model Selection & Comparison
          </h2>
        </div>

        <div className="p-4 bg-slate-50 rounded-lg border border-slate-200 text-xs text-slate-700 space-y-1">
          <span className="font-semibold text-slate-900 block">Pre-Determined Architectural Decision:</span>
          <p className="leading-relaxed">
            {metadata.selection_rationale}
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr className="bg-slate-50 text-slate-600 font-semibold border-b border-slate-200">
                <th className="py-2.5 px-4">Algorithm Role</th>
                <th className="py-2.5 px-4">Model Class</th>
                <th className="py-2.5 px-4">Accuracy</th>
                <th className="py-2.5 px-4">Macro F1</th>
                <th className="py-2.5 px-4">Macro Precision</th>
                <th className="py-2.5 px-4">Macro Recall</th>
                <th className="py-2.5 px-4">Confidence Output</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              <tr className="bg-blue-50/40">
                <td className="py-3 px-4 font-semibold text-blue-900">
                  <span className="px-2 py-0.5 bg-blue-600 text-white rounded text-2xs uppercase">Active Model</span>
                </td>
                <td className="py-3 px-4 font-mono font-medium text-slate-800">LogisticRegression</td>
                <td className="py-3 px-4 font-mono">{(activeMetrics.accuracy * 100).toFixed(2)}%</td>
                <td className="py-3 px-4 font-mono font-bold text-blue-700">{activeMetrics.macro_f1.toFixed(4)}</td>
                <td className="py-3 px-4 font-mono">{(activeMetrics.macro_precision * 100).toFixed(2)}%</td>
                <td className="py-3 px-4 font-mono">{(activeMetrics.macro_recall * 100).toFixed(2)}%</td>
                <td className="py-3 px-4 text-emerald-700 font-semibold">Calibrated Probabilities (predict_proba)</td>
              </tr>
              {comparison && (
                <tr>
                  <td className="py-3 px-4 font-medium text-slate-500">
                    <span className="px-2 py-0.5 bg-slate-200 text-slate-700 rounded text-2xs uppercase">Comparison Only</span>
                  </td>
                  <td className="py-3 px-4 font-mono font-medium text-slate-700">{comparison.algorithm}</td>
                  <td className="py-3 px-4 font-mono">{(comparison.accuracy * 100).toFixed(2)}%</td>
                  <td className="py-3 px-4 font-mono">{comparison.macro_f1.toFixed(4)}</td>
                  <td className="py-3 px-4 font-mono">{(comparison.macro_precision * 100).toFixed(2)}%</td>
                  <td className="py-3 px-4 font-mono">{(comparison.macro_recall * 100).toFixed(2)}%</td>
                  <td className="py-3 px-4 text-slate-400 italic">Uncalibrated Margin (decision_function)</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Per-Category Performance Breakdown */}
      <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-xs space-y-4">
        <h2 className="text-base font-bold text-slate-900">Per-Category Performance Breakdown</h2>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr className="bg-slate-50 text-slate-600 font-semibold border-b border-slate-200">
                <th className="py-2.5 px-4">Category Name</th>
                <th className="py-2.5 px-4">Precision</th>
                <th className="py-2.5 px-4">Recall</th>
                <th className="py-2.5 px-4">F1-Score</th>
                <th className="py-2.5 px-4">Test Support</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {labels.map((cat) => {
                const metric = activeMetrics.per_category[cat];
                if (!metric) return null;
                return (
                  <tr key={cat} className="hover:bg-slate-50 transition">
                    <td className="py-3 px-4 font-medium text-slate-800">{cat}</td>
                    <td className="py-3 px-4 font-mono">{(metric.precision * 100).toFixed(2)}%</td>
                    <td className="py-3 px-4 font-mono">{(metric.recall * 100).toFixed(2)}%</td>
                    <td className="py-3 px-4 font-mono font-semibold text-blue-600">
                      {metric.f1.toFixed(4)}
                    </td>
                    <td className="py-3 px-4 font-mono text-slate-500">{metric.support}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Confusion Matrix */}
      {activeMetrics.confusion_matrix && (
        <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-xs space-y-4">
          <div>
            <h2 className="text-base font-bold text-slate-900">Empirical Confusion Matrix</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Rows represent Ground Truth category labels; columns represent Active Model predictions.
            </p>
          </div>

          <div className="overflow-x-auto pt-2">
            <table className="text-center text-xs border-collapse mx-auto">
              <thead>
                <tr>
                  <th className="p-2"></th>
                  <th
                    colSpan={labels.length}
                    className="p-2 text-xs font-semibold text-slate-500 uppercase tracking-wider bg-slate-50 border border-slate-200"
                  >
                    Predicted Category
                  </th>
                </tr>
                <tr>
                  <th className="p-2 text-xs font-semibold text-slate-500 uppercase tracking-wider bg-slate-50 border border-slate-200 text-left">
                    True Category
                  </th>
                  {labels.map((l, i) => (
                    <th
                      key={i}
                      className="p-2 font-mono text-2xs font-semibold text-slate-700 bg-slate-50 border border-slate-200 max-w-28 truncate"
                      title={l}
                    >
                      {l.split(' ')[0]}...
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {activeMetrics.confusion_matrix.map((row, rowIdx) => (
                  <tr key={rowIdx}>
                    <td
                      className="p-2 font-medium text-slate-800 text-left bg-slate-50 border border-slate-200 text-xs whitespace-nowrap"
                    >
                      {labels[rowIdx]}
                    </td>
                    {row.map((val, colIdx) => {
                      const isDiagonal = rowIdx === colIdx;
                      return (
                        <td
                          key={colIdx}
                          className={`p-2 border border-slate-200 font-mono text-xs ${
                            isDiagonal
                              ? 'bg-blue-50 font-bold text-blue-800'
                              : val > 0
                              ? 'bg-amber-50/70 text-amber-900 font-medium'
                              : 'text-slate-300'
                          }`}
                        >
                          {val}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Pipeline & System Metadata */}
      <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-xs space-y-4">
        <h2 className="text-base font-bold text-slate-900">Pipeline & Serialization Metadata</h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4 text-xs">
          <div className="p-3 bg-slate-50 rounded-lg border border-slate-200 space-y-1">
            <span className="font-semibold text-slate-600 uppercase tracking-wider block text-2xs">
              Training Timestamp
            </span>
            <span className="font-mono text-slate-800 block">
              {new Date(metadata.trained_at).toLocaleString()}
            </span>
          </div>

          <div className="p-3 bg-slate-50 rounded-lg border border-slate-200 space-y-1">
            <span className="font-semibold text-slate-600 uppercase tracking-wider block text-2xs">
              Dataset Splits
            </span>
            <span className="font-mono text-slate-800 block">
              Train: {metadata.n_train} | Test: {metadata.n_test} | Feedback: {metadata.n_feedback}
            </span>
          </div>

          <div className="p-3 bg-slate-50 rounded-lg border border-slate-200 space-y-1">
            <span className="font-semibold text-slate-600 uppercase tracking-wider block text-2xs">
              Vectorization
            </span>
            <span className="font-mono text-slate-800 block truncate" title="TfidfVectorizer(ngram=(1,2), sublinear_tf=True)">
              TfidfVectorizer(ngram=(1,2), min_df=2)
            </span>
          </div>
        </div>

        {/* Library Versions */}
        <div className="border-t border-slate-100 pt-3">
          <span className="text-2xs font-semibold text-slate-500 uppercase tracking-wider block mb-2">
            Environment Dependencies & Versions
          </span>
          <div className="flex flex-wrap gap-2 text-2xs font-mono">
            {Object.entries(metadata.library_versions).map(([lib, ver]) => (
              <span key={lib} className="px-2 py-1 bg-slate-100 text-slate-700 rounded border border-slate-200">
                {lib}: {ver}
              </span>
            ))}
          </div>
        </div>
      </div>

      {/* Version History & Governance Table */}
      <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-xs space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 border-b border-slate-100 pb-3">
          <div className="flex items-center gap-2">
            <History className="w-5 h-5 text-indigo-600 shrink-0" />
            <div>
              <h2 className="text-base font-bold text-slate-900">
                Model Governance & Version History
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Audit trail of retraining iterations, candidate promotion decisions, rollback states, and data provenance.
              </p>
            </div>
          </div>
          <span className="text-xs font-mono px-2.5 py-1 bg-slate-100 text-slate-600 rounded-full border border-slate-200 self-start sm:self-auto">
            {versions.length} recorded {versions.length === 1 ? 'version' : 'versions'}
          </span>
        </div>

        {versions.length === 0 ? (
          <div className="p-8 text-center text-slate-400 text-xs">
            No historical model versions recorded in governance database yet.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs border-collapse">
              <thead>
                <tr className="bg-slate-50 text-slate-600 font-semibold border-b border-slate-200">
                  <th className="py-2.5 px-4">Version</th>
                  <th className="py-2.5 px-4">Status</th>
                  <th className="py-2.5 px-4">Trained Date</th>
                  <th className="py-2.5 px-4">Data Provenance</th>
                  <th className="py-2.5 px-4">Macro F1</th>
                  <th className="py-2.5 px-4">Accuracy</th>
                  <th className="py-2.5 px-4">Governance Decision Rationale</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {versions.map((ver) => {
                  const m = ver.metrics as Record<string, number | undefined> | undefined;
                  const f1 = typeof m?.macro_f1 === 'number' ? m.macro_f1.toFixed(4) : '-';
                  const acc =
                    typeof m?.accuracy === 'number' ? (m.accuracy * 100).toFixed(2) + '%' : '-';
                  return (
                    <tr key={ver.id} className="hover:bg-slate-50/70 transition">
                      <td className="py-3 px-4 font-mono font-bold text-slate-900">
                        {ver.version}
                      </td>
                      <td className="py-3 px-4">
                        {ver.status === 'active' && (
                          <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-2xs font-bold uppercase tracking-wider bg-emerald-100 text-emerald-800 border border-emerald-300">
                            Active
                          </span>
                        )}
                        {ver.status === 'archived' && (
                          <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-2xs font-medium uppercase tracking-wider bg-slate-100 text-slate-600 border border-slate-300">
                            Archived
                          </span>
                        )}
                        {ver.status === 'rejected' && (
                          <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-2xs font-semibold uppercase tracking-wider bg-rose-100 text-rose-800 border border-rose-300">
                            Rejected
                          </span>
                        )}
                        {ver.status === 'rolled_back' && (
                          <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-2xs font-semibold uppercase tracking-wider bg-amber-100 text-amber-800 border border-amber-300">
                            Rolled Back
                          </span>
                        )}
                        {!['active', 'archived', 'rejected', 'rolled_back'].includes(ver.status) && (
                          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-2xs font-mono bg-slate-100 text-slate-600 border border-slate-200">
                            {ver.status}
                          </span>
                        )}
                      </td>
                      <td className="py-3 px-4 font-mono text-slate-600 whitespace-nowrap">
                        {new Date(ver.trained_at).toLocaleString()}
                      </td>
                      <td className="py-3 px-4 font-mono text-2xs text-slate-600 whitespace-nowrap">
                        Train: {ver.n_train} | Feedback: {ver.n_feedback} | Test: {ver.n_test}
                      </td>
                      <td className="py-3 px-4 font-mono font-bold text-blue-700">
                        {f1}
                      </td>
                      <td className="py-3 px-4 font-mono text-slate-700">
                        {acc}
                      </td>
                      <td className="py-3 px-4 text-slate-600 max-w-xs break-words leading-relaxed text-xs">
                        {ver.decision_reason}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
