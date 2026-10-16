import React, { useEffect, useState, useCallback } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  ArrowLeft,
  Check,
  CheckCircle,
  Clock,
  Edit3,
  HelpCircle,
  Layers,
  RefreshCw,
  RotateCcw,
  Shield,
  Sparkles,
  Tag,
  X,
} from 'lucide-react';
import { api, ApiError } from '../api/client';
import type { Ticket } from '../api/types';
import { StatusBadge } from '../components/StatusBadge';

interface TicketDetailPageProps {
  ticketId: number;
  onBack: () => void;
}

export const TicketDetailPage: React.FC<TicketDetailPageProps> = ({
  ticketId,
  onBack,
}) => {
  const [ticket, setTicket] = useState<Ticket | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Review states
  const [isEditing, setIsEditing] = useState(false);
  const [editedResponse, setEditedResponse] = useState('');
  const [reviewerNote, setReviewerNote] = useState('');
  const [actionLoading, setActionLoading] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [actionSuccess, setActionSuccess] = useState<string | null>(null);

  // Verified Feedback states (Phase 7)
  const [categories, setCategories] = useState<string[]>([]);
  const [selectedCategory, setSelectedCategory] = useState<string>('');
  const [feedbackNote, setFeedbackNote] = useState<string>('');
  const [trainable, setTrainable] = useState<boolean>(true);
  const [feedbackLoading, setFeedbackLoading] = useState<boolean>(false);
  const [feedbackError, setFeedbackError] = useState<string | null>(null);
  const [feedbackSuccess, setFeedbackSuccess] = useState<string | null>(null);
  const [isEditingFeedback, setIsEditingFeedback] = useState<boolean>(false);

  // Load categories for verification dropdown
  useEffect(() => {
    const loadCategories = async () => {
      try {
        const cats = await api.getCategories();
        setCategories(cats);
        if (cats.length > 0 && !selectedCategory) {
          setSelectedCategory(cats[0]);
        }
      } catch {
        const fallback = [
          'Access and Authentication',
          'Application Errors',
          'Database',
          'Network',
          'Performance Issues',
          'Server and Infrastructure',
        ];
        setCategories(fallback);
        setSelectedCategory(fallback[0]);
      }
    };
    loadCategories();
  }, []);

  const fetchTicket = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.getTicket(ticketId);
      setTicket(data);
      if (data.suggestion?.content?.suggested_response) {
        setEditedResponse(
          data.suggestion.edited_response || data.suggestion.content.suggested_response
        );
      }
      if (data.feedback) {
        setSelectedCategory(data.feedback.corrected_category);
        setFeedbackNote(data.feedback.note || '');
        setTrainable(data.feedback.trainable);
      } else if (data.prediction?.category) {
        setSelectedCategory(data.prediction.category);
      }
    } catch (err: unknown) {
      if (err instanceof Error) {
        setError(err.message);
      } else {
        setError('Failed to load ticket details.');
      }
    } finally {
      setLoading(false);
    }
  }, [ticketId]);

  useEffect(() => {
    fetchTicket();
  }, [fetchTicket]);

  const handleFeedbackSubmit = async (overrideCategory?: string, isCorrectExplicit?: boolean) => {
    setFeedbackError(null);
    setFeedbackSuccess(null);
    const targetCategory = overrideCategory || selectedCategory;

    if (!targetCategory) {
      setFeedbackError('Please select a valid category.');
      return;
    }

    setFeedbackLoading(true);
    try {
      const fb = await api.submitFeedback(ticketId, {
        corrected_category: targetCategory,
        is_correct: isCorrectExplicit,
        note: feedbackNote.trim() || undefined,
        trainable,
      });
      setTicket((prev) => (prev ? { ...prev, feedback: fb } : null));
      setIsEditingFeedback(false);
      setFeedbackSuccess('Verified ground-truth category feedback recorded.');
    } catch (err: unknown) {
      if (err instanceof Error) {
        setFeedbackError(err.message);
      } else {
        setFeedbackError('Failed to record category feedback.');
      }
    } finally {
      setFeedbackLoading(false);
    }
  };


  const handleReviewAction = async (action: 'approve' | 'edit' | 'reject') => {
    setActionError(null);
    setActionSuccess(null);

    if (action === 'edit' && editedResponse.trim().length < 10) {
      setActionError('Edited response must contain at least 10 non-whitespace characters.');
      return;
    }

    setActionLoading(true);
    try {
      const updated = await api.reviewSuggestion(ticketId, {
        action,
        edited_response: action === 'edit' ? editedResponse.trim() : undefined,
        reviewer_note: reviewerNote.trim() || undefined,
      });

      setTicket((prev) => (prev ? { ...prev, suggestion: updated, status: 'reviewed' } : null));
      setIsEditing(false);
      setActionSuccess(`Suggestion successfully ${action}d.`);
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setActionError(err.message);
      } else if (err instanceof Error) {
        setActionError(err.message);
      } else {
        setActionError(`Failed to ${action} suggestion.`);
      }
    } finally {
      setActionLoading(false);
    }
  };

  const handleRegenerate = async () => {
    setActionError(null);
    setActionSuccess(null);
    setActionLoading(true);
    try {
      const updated = await api.generateSuggestion(ticketId);
      setTicket((prev) => (prev ? { ...prev, suggestion: updated, status: 'suggested' } : null));
      if (updated.content?.suggested_response) {
        setEditedResponse(updated.content.suggested_response);
      }
      setActionSuccess('New grounded suggestion generated.');
    } catch (err: unknown) {
      if (err instanceof ApiError) {
        setActionError(err.message);
      } else if (err instanceof Error) {
        setActionError(err.message);
      } else {
        setActionError('Failed to regenerate suggestion.');
      }
    } finally {
      setActionLoading(false);
    }
  };

  if (loading) {
    return (
      <div className="p-8 max-w-7xl mx-auto space-y-6">
        <div className="h-6 bg-slate-200 rounded w-1/6 animate-pulse" />
        <div className="h-10 bg-slate-200 rounded w-1/3 animate-pulse" />
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          <div className="lg:col-span-2 h-96 bg-slate-100 rounded-xl animate-pulse" />
          <div className="h-96 bg-slate-100 rounded-xl animate-pulse" />
        </div>
      </div>
    );
  }

  if (error || !ticket) {
    return (
      <div className="p-8 max-w-7xl mx-auto space-y-4">
        <button
          onClick={onBack}
          className="inline-flex items-center gap-2 text-sm text-slate-600 hover:text-slate-900"
        >
          <ArrowLeft className="w-4 h-4" /> Back to tickets
        </button>
        <div className="bg-rose-50 border border-rose-200 rounded-xl p-6 text-rose-800 flex items-start gap-3">
          <AlertCircle className="w-5 h-5 text-rose-600 mt-0.5 shrink-0" />
          <div>
            <h3 className="text-base font-semibold">Error Loading Ticket</h3>
            <p className="text-sm mt-1">{error || 'Ticket not found.'}</p>
          </div>
        </div>
      </div>
    );
  }

  const prediction = ticket.prediction;
  const suggestion = ticket.suggestion;
  const isPendingReview = suggestion && suggestion.status === 'pending';

  return (
    <div className="p-6 md:p-8 max-w-7xl mx-auto space-y-8">
      {/* Top Breadcrumb & Action bar */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div className="flex items-center gap-3">
          <button
            onClick={onBack}
            className="p-2 text-slate-500 hover:text-slate-900 hover:bg-slate-100 rounded-lg transition"
            aria-label="Back to tickets list"
          >
            <ArrowLeft className="w-5 h-5" />
          </button>
          <div>
            <div className="flex items-center gap-2">
              <span className="text-xs font-mono font-semibold text-slate-400">TICKET #{ticket.id}</span>
              <StatusBadge status={ticket.status} type="ticket" />
            </div>
            <h1 className="text-xl sm:text-2xl font-bold text-slate-900 tracking-tight mt-0.5">
              {ticket.title}
            </h1>
          </div>
        </div>

        <div className="flex items-center gap-2 self-start sm:self-auto">
          <button
            onClick={fetchTicket}
            title="Refresh ticket data"
            className="p-2 text-slate-600 hover:text-slate-900 hover:bg-slate-100 rounded-lg border border-slate-200 transition"
          >
            <RefreshCw className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* Notifications */}
      {actionError && (
        <div className="bg-rose-50 border border-rose-200 rounded-lg p-4 text-xs text-rose-800 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <AlertCircle className="w-4 h-4 text-rose-600 shrink-0" />
            <span>{actionError}</span>
          </div>
          <button onClick={() => setActionError(null)} className="text-rose-500 hover:text-rose-700">
            <X className="w-4 h-4" />
          </button>
        </div>
      )}

      {actionSuccess && (
        <div className="bg-emerald-50 border border-emerald-200 rounded-lg p-4 text-xs text-emerald-800 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <CheckCircle className="w-4 h-4 text-emerald-600 shrink-0" />
            <span>{actionSuccess}</span>
          </div>
          <button onClick={() => setActionSuccess(null)} className="text-emerald-500 hover:text-emerald-700">
            <X className="w-4 h-4" />
          </button>
        </div>
      )}

      {/* Two Column Layout */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Left Column: Ticket Details & Retrieved Sources */}
        <div className="lg:col-span-2 space-y-6">
          {/* Ticket Description Card */}
          <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-xs space-y-4">
            <div className="flex items-center justify-between border-b border-slate-100 pb-3">
              <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider">
                Ticket Submission Details
              </span>
              <span className="text-xs text-slate-400">
                Submitted {new Date(ticket.created_at).toLocaleString()}
              </span>
            </div>

            <div className="space-y-3">
              <div>
                <h4 className="text-xs font-semibold text-slate-600 uppercase">Symptom Description</h4>
                <p className="text-sm text-slate-800 mt-1 whitespace-pre-wrap leading-relaxed">
                  {ticket.description}
                </p>
              </div>

              {ticket.error_message && (
                <div>
                  <h4 className="text-xs font-semibold text-slate-600 uppercase">Error Trace / Log</h4>
                  <pre className="mt-1 p-3 bg-slate-900 text-slate-200 text-xs rounded-lg overflow-x-auto font-mono">
                    <code>{ticket.error_message}</code>
                  </pre>
                </div>
              )}
            </div>
          </div>

          {/* Retrieved Knowledge Base Passages (RAG Sources) */}
          <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-xs space-y-4">
            <div className="flex items-center justify-between border-b border-slate-100 pb-3">
              <div className="flex items-center gap-2">
                <Layers className="w-4 h-4 text-blue-600" />
                <h3 className="text-sm font-bold text-slate-900">
                  Retrieved Knowledge Base Passages ({ticket.sources?.length || 0})
                </h3>
              </div>
              <span className="text-xs text-slate-500">Vector Cosine Top-k</span>
            </div>

            {!ticket.sources || ticket.sources.length === 0 ? (
              <p className="text-xs text-slate-400 py-4 text-center">
                No matching runbook passages were retrieved for this ticket query.
              </p>
            ) : (
              <div className="space-y-3">
                {ticket.sources.map((src) => (
                  <div
                    key={src.source_id}
                    className="p-3.5 rounded-lg border border-slate-200 bg-slate-50/60 space-y-1.5"
                  >
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-2">
                        <span className="px-2 py-0.5 bg-blue-100 text-blue-800 font-mono text-xs font-bold rounded">
                          {src.source_id}
                        </span>
                        <span className="text-xs font-semibold text-slate-800 truncate max-w-xs sm:max-w-md">
                          {src.document_title || 'Runbook Document'}
                        </span>
                      </div>
                      <div className="text-right">
                        <span className="text-xs font-mono font-medium text-emerald-700 bg-emerald-50 px-1.5 py-0.5 rounded border border-emerald-200">
                          Score: {src.score.toFixed(3)}
                        </span>
                      </div>
                    </div>
                    {src.excerpt && (
                      <p className="text-xs text-slate-600 leading-relaxed italic border-l-2 border-blue-400 pl-2.5">
                        "{src.excerpt}"
                      </p>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* Right Column: ML Classification & Grounded Suggestion Panel */}
        <div className="space-y-6">
          {/* Statistical ML Prediction Card */}
          <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-xs space-y-4">
            <div className="flex items-center justify-between border-b border-slate-100 pb-3">
              <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider">
                ML Triage Guess
              </span>
              <span className="text-xs font-mono text-slate-400">
                {prediction ? `v${prediction.model_version.replace(/^v/, '')}` : 'Unclassified'}
              </span>
            </div>

            {/* MANDATORY DISCLAIMER LABEL */}
            <div className="p-2.5 bg-amber-50 border border-amber-200 rounded-lg flex items-start gap-2 text-xs text-amber-800">
              <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
              <span>
                <strong>A model guess, not a verified fact.</strong> Statistical inference generated by the active Logistic Regression pipeline.
              </span>
            </div>

            {prediction ? (
              <div className="space-y-4 pt-1">
                <div>
                  <div className="text-xs text-slate-500">Predicted Category</div>
                  <div className="text-base font-bold text-slate-900 mt-0.5">
                    {prediction.category}
                  </div>
                  <div className="mt-2">
                    <div className="flex justify-between text-xs text-slate-600 mb-1">
                      <span>Calibrated Confidence</span>
                      <span className="font-mono font-semibold">
                        {(prediction.confidence * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="w-full bg-slate-100 rounded-full h-2 overflow-hidden">
                      <div
                        className="bg-blue-600 h-2 rounded-full transition-all duration-500"
                        style={{ width: `${Math.round(prediction.confidence * 100)}%` }}
                      />
                    </div>
                  </div>
                </div>

                {/* Top 3 Probabilities */}
                <div className="border-t border-slate-100 pt-3 space-y-2">
                  <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider block">
                    Top 3 Category Probabilities
                  </span>
                  <div className="space-y-2">
                    {prediction.top3.map((item) => (
                      <div key={item.category} className="space-y-1">
                        <div className="flex justify-between text-xs text-slate-700">
                          <span className="truncate pr-2">{item.category}</span>
                          <span className="font-mono font-medium shrink-0">
                            {(item.probability * 100).toFixed(1)}%
                          </span>
                        </div>
                        <div className="w-full bg-slate-100 rounded-full h-1.5 overflow-hidden">
                          <div
                            className={`h-1.5 rounded-full ${
                              item.category === prediction.category ? 'bg-blue-600' : 'bg-slate-400'
                            }`}
                            style={{ width: `${Math.max(2, Math.round(item.probability * 100))}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            ) : (
              <p className="text-xs text-slate-400 italic">No prediction available.</p>
            )}
          </div>

          {/* Verified Category Feedback Card (Phase 7) */}
          <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-xs space-y-4">
            <div className="flex items-center justify-between border-b border-slate-100 pb-3">
              <div className="flex items-center gap-2">
                <Tag className="w-4 h-4 text-emerald-600" />
                <h3 className="text-sm font-bold text-slate-900">Verified Category Feedback</h3>
              </div>
              {ticket.feedback && (
                <span
                  className={`px-2 py-0.5 rounded text-2xs font-semibold ${
                    ticket.feedback.is_correct
                      ? 'bg-emerald-100 text-emerald-800'
                      : 'bg-purple-100 text-purple-800'
                  }`}
                >
                  {ticket.feedback.is_correct ? 'Prediction Verified' : 'Category Corrected'}
                </span>
              )}
            </div>

            {feedbackError && (
              <div className="p-3 bg-rose-50 border border-rose-200 rounded-lg text-xs text-rose-800">
                {feedbackError}
              </div>
            )}

            {feedbackSuccess && (
              <div className="p-3 bg-emerald-50 border border-emerald-200 rounded-lg text-xs text-emerald-800">
                {feedbackSuccess}
              </div>
            )}

            {ticket.feedback && !isEditingFeedback ? (
              <div className="space-y-3">
                <div className="grid grid-cols-2 gap-2 text-xs">
                  <div className="p-2.5 bg-slate-50 rounded border border-slate-200 space-y-0.5">
                    <span className="text-2xs text-slate-400 uppercase font-semibold">Model Guess</span>
                    <div className="font-semibold text-slate-700 truncate">{ticket.feedback.predicted_category}</div>
                  </div>
                  <div className="p-2.5 bg-emerald-50/60 rounded border border-emerald-200 space-y-0.5">
                    <span className="text-2xs text-emerald-600 uppercase font-semibold">Verified Ground Truth</span>
                    <div className="font-bold text-emerald-900 truncate">{ticket.feedback.corrected_category}</div>
                  </div>
                </div>

                {ticket.feedback.note && (
                  <div className="p-2.5 bg-slate-50 rounded text-xs text-slate-600 border border-slate-100 italic">
                    "{ticket.feedback.note}"
                  </div>
                )}

                <div className="flex items-center justify-between text-2xs text-slate-400 pt-1">
                  <span>{ticket.feedback.trainable ? 'Approved for retraining (Phase 8)' : 'Flagged non-trainable'}</span>
                  <button
                    type="button"
                    onClick={() => setIsEditingFeedback(true)}
                    className="text-blue-600 hover:text-blue-800 font-semibold cursor-pointer"
                  >
                    Change Feedback
                  </button>
                </div>
              </div>
            ) : (
              <div className="space-y-3">
                <p className="text-xs text-slate-500 leading-relaxed">
                  Verify or correct the domain category to contribute ground truth into the retraining pipeline.
                </p>

                {/* Quick Confirm button if prediction exists */}
                {prediction && (
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      disabled={feedbackLoading}
                      onClick={() => handleFeedbackSubmit(prediction.category, true)}
                      className="flex-1 inline-flex items-center justify-center gap-1.5 py-2 px-3 bg-emerald-600 text-white text-xs font-semibold rounded-lg hover:bg-emerald-700 disabled:opacity-50 transition shadow-2xs cursor-pointer"
                    >
                      <Check className="w-3.5 h-3.5" />
                      Confirm Correct ({prediction.category})
                    </button>
                  </div>
                )}

                {/* Manual Correction Form */}
                <div className="pt-2 border-t border-slate-100 space-y-2">
                  <label className="text-2xs font-semibold text-slate-600 uppercase tracking-wider block">
                    Or Select Correct Category:
                  </label>
                  <select
                    value={selectedCategory}
                    onChange={(e) => setSelectedCategory(e.target.value)}
                    className="w-full p-2 border border-slate-300 rounded-lg text-xs bg-white text-slate-800 focus:ring-2 focus:ring-blue-500 focus:outline-none"
                  >
                    {categories.map((cat) => (
                      <option key={cat} value={cat}>
                        {cat}
                      </option>
                    ))}
                  </select>

                  <input
                    type="text"
                    value={feedbackNote}
                    onChange={(e) => setFeedbackNote(e.target.value)}
                    placeholder="Operator justification note (optional)..."
                    className="w-full px-2.5 py-1.5 border border-slate-300 rounded-lg text-xs focus:ring-2 focus:ring-blue-500 focus:outline-none"
                  />

                  <div className="flex items-center justify-between pt-1">
                    <label className="flex items-center gap-1.5 text-xs text-slate-600 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={trainable}
                        onChange={(e) => setTrainable(e.target.checked)}
                        className="rounded border-slate-300 text-blue-600 focus:ring-blue-500"
                      />
                      <span className="text-2xs">Eligible for retraining (trainable)</span>
                    </label>

                    <div className="flex items-center gap-2">
                      {isEditingFeedback && (
                        <button
                          type="button"
                          onClick={() => setIsEditingFeedback(false)}
                          className="text-xs text-slate-500 hover:text-slate-700 cursor-pointer"
                        >
                          Cancel
                        </button>
                      )}
                      <button
                        type="button"
                        disabled={feedbackLoading || !selectedCategory}
                        onClick={() => handleFeedbackSubmit()}
                        className="px-3 py-1.5 bg-blue-600 text-white text-xs font-semibold rounded-lg hover:bg-blue-700 disabled:opacity-50 transition shadow-2xs cursor-pointer"
                      >
                        {feedbackLoading ? 'Saving...' : 'Save Feedback'}
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Grounded Copilot Suggestion & Review Panel */}
          <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-xs space-y-4">
            <div className="flex items-center justify-between border-b border-slate-100 pb-3">
              <div className="flex items-center gap-2">
                <Sparkles className="w-4 h-4 text-indigo-600" />
                <h3 className="text-sm font-bold text-slate-900">Grounded AI Suggestion</h3>
              </div>
              {suggestion && <StatusBadge status={suggestion.status} type="suggestion" />}
            </div>

            {!suggestion ? (
              <div className="py-6 text-center text-slate-500 space-y-3">
                <p className="text-xs text-slate-500">No suggestion has been drafted yet.</p>
                <button
                  onClick={handleRegenerate}
                  disabled={actionLoading}
                  className="inline-flex items-center gap-2 px-3.5 py-1.5 bg-blue-600 text-white text-xs font-semibold rounded-lg hover:bg-blue-700 transition"
                >
                  <Sparkles className="w-3.5 h-3.5" />
                  Generate Grounded Draft
                </button>
              </div>
            ) : (
              <div className="space-y-4">
                {/* Mode & Governance Badges */}
                <div className="flex items-center justify-between text-xs">
                  <div className="flex items-center gap-1.5">
                    <span className="text-slate-500 font-medium">Mode:</span>
                    <StatusBadge status={suggestion.mode} type="mode" />
                  </div>
                  {suggestion.latency_ms !== null && suggestion.latency_ms !== undefined && (
                    <span className="text-slate-400 font-mono text-2xs">
                      {suggestion.latency_ms} ms
                    </span>
                  )}
                </div>

                {/* Mode Notices */}
                {suggestion.mode === 'offline' && (
                  <div className="p-3 bg-amber-50 border border-amber-200 rounded-lg text-xs text-amber-800 space-y-1">
                    <div className="font-semibold flex items-center gap-1">
                      <Clock className="w-3.5 h-3.5 text-amber-600" />
                      Offline Mode Notice
                    </div>
                    <p className="text-2xs">
                      {suggestion.content.offline_notice ||
                        'No LLM provider configured or rate-limited. Presenting deterministic fallback procedures from retrieved runbooks.'}
                    </p>
                  </div>
                )}

                {suggestion.mode === 'insufficient_evidence' && (
                  <div className="p-3 bg-slate-100 border border-slate-200 rounded-lg text-xs text-slate-700 space-y-1">
                    <div className="font-semibold flex items-center gap-1">
                      <HelpCircle className="w-3.5 h-3.5 text-slate-500" />
                      Insufficient Evidence
                    </div>
                    <p className="text-2xs">
                      Retrieved passages scored below the minimum similarity threshold (0.25). No LLM call was executed to avoid hallucination.
                    </p>
                  </div>
                )}

                {/* Grounded Recommended Steps */}
                {suggestion.content.steps && suggestion.content.steps.length > 0 && (
                  <div className="space-y-2">
                    <span className="text-xs font-semibold text-slate-600 uppercase tracking-wider block">
                      Investigation & Remediation Steps
                    </span>
                    <ol className="list-decimal list-inside space-y-2 text-xs text-slate-800">
                      {suggestion.content.steps.map((step, idx) => (
                        <li key={idx} className="leading-relaxed bg-slate-50 p-2 rounded border border-slate-100">
                          <span>{step.text}</span>
                          <div className="mt-1 flex flex-wrap gap-1">
                            {step.sources.map((srcId) => (
                              <span
                                key={srcId}
                                className="px-1.5 py-0.2 bg-blue-100 text-blue-800 font-mono text-2xs rounded border border-blue-200"
                              >
                                {srcId}
                              </span>
                            ))}
                          </div>
                        </li>
                      ))}
                    </ol>
                  </div>
                )}

                {/* Suggested Response (Draft or Final) */}
                <div className="space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-slate-600 uppercase tracking-wider">
                      {suggestion.status === 'edited' ? 'Edited Agent Response' : 'Draft Customer Response'}
                    </span>
                  </div>

                  {isEditing ? (
                    <div className="space-y-2">
                      <textarea
                        rows={5}
                        value={editedResponse}
                        onChange={(e) => setEditedResponse(e.target.value)}
                        placeholder="Edit the proposed support response (minimum 10 characters)..."
                        className="w-full p-2.5 border border-slate-300 rounded-lg text-xs focus:ring-2 focus:ring-blue-500 focus:outline-none"
                      />
                      <input
                        type="text"
                        value={reviewerNote}
                        onChange={(e) => setReviewerNote(e.target.value)}
                        placeholder="Reviewer note (optional explanation)..."
                        className="w-full px-2.5 py-1.5 border border-slate-300 rounded-lg text-xs focus:ring-2 focus:ring-blue-500 focus:outline-none"
                      />
                      <div className="flex items-center justify-end gap-2">
                        <button
                          type="button"
                          onClick={() => setIsEditing(false)}
                          className="px-2.5 py-1 text-xs text-slate-600 hover:text-slate-800"
                        >
                          Cancel
                        </button>
                        <button
                          type="button"
                          disabled={actionLoading || editedResponse.trim().length < 10}
                          onClick={() => handleReviewAction('edit')}
                          className="px-3 py-1 bg-purple-600 text-white text-xs font-medium rounded hover:bg-purple-700 disabled:opacity-50 transition"
                        >
                          Save & Approve Edit
                        </button>
                      </div>
                    </div>
                  ) : (
                    <div className="p-3 bg-slate-50 border border-slate-200 rounded-lg text-xs text-slate-800 leading-relaxed whitespace-pre-wrap">
                      {suggestion.edited_response || suggestion.content.suggested_response || 'No text drafted.'}
                    </div>
                  )}

                  {suggestion.reviewer_note && (
                    <p className="text-2xs text-slate-500 italic mt-1">
                      Reviewer Note: "{suggestion.reviewer_note}"
                    </p>
                  )}
                </div>

                {/* Validation Telemetry Notes */}
                {suggestion.content.validation_notes && (
                  <div className="p-2.5 bg-slate-50 rounded border border-slate-100 text-2xs text-slate-500 space-y-1">
                    <span className="font-semibold block text-slate-600">Safety & Validation Telemetry:</span>
                    <div>Dropped Hallucinated Citations: {suggestion.content.validation_notes.dropped_citations_count}</div>
                    <div>Dropped Destructive Steps: {suggestion.content.validation_notes.dropped_destructive_steps_count}</div>
                  </div>
                )}

                {/* Mandatory Human Review Action Controls */}
                <div className="pt-3 border-t border-slate-100">
                  {isPendingReview ? (
                    <div className="space-y-2">
                      <span className="text-2xs font-semibold text-amber-800 uppercase tracking-wider block">
                        Mandatory Human Decision Required
                      </span>
                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          disabled={actionLoading}
                          onClick={() => handleReviewAction('approve')}
                          className="flex-1 inline-flex items-center justify-center gap-1.5 py-2 px-3 bg-emerald-600 text-white text-xs font-semibold rounded-lg hover:bg-emerald-700 disabled:opacity-50 transition shadow-2xs"
                        >
                          <Check className="w-3.5 h-3.5" />
                          Approve
                        </button>
                        <button
                          type="button"
                          disabled={actionLoading}
                          onClick={() => setIsEditing(true)}
                          className="flex-1 inline-flex items-center justify-center gap-1.5 py-2 px-3 bg-purple-600 text-white text-xs font-semibold rounded-lg hover:bg-purple-700 disabled:opacity-50 transition shadow-2xs"
                        >
                          <Edit3 className="w-3.5 h-3.5" />
                          Edit
                        </button>
                        <button
                          type="button"
                          disabled={actionLoading}
                          onClick={() => handleReviewAction('reject')}
                          className="flex-1 inline-flex items-center justify-center gap-1.5 py-2 px-3 bg-rose-600 text-white text-xs font-semibold rounded-lg hover:bg-rose-700 disabled:opacity-50 transition shadow-2xs"
                        >
                          <X className="w-3.5 h-3.5" />
                          Reject
                        </button>
                      </div>
                    </div>
                  ) : (
                    <div className="flex items-center justify-between text-xs">
                      <div className="flex items-center gap-1 text-slate-500">
                        <Shield className="w-4 h-4 text-emerald-600" />
                        <span>Decided by human reviewer</span>
                      </div>
                      <button
                        onClick={handleRegenerate}
                        disabled={actionLoading}
                        className="inline-flex items-center gap-1 text-blue-600 hover:text-blue-800 text-xs font-medium"
                      >
                        <RotateCcw className="w-3.5 h-3.5" />
                        Regenerate
                      </button>
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
