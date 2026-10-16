/**
 * Strict TypeScript types for the AI Support Copilot frontend.
 * Accurately models backend schemas, ML predictions, and human review states.
 */

export interface PredictionTop3Item {
  category: string;
  probability: number;
}

export interface Prediction {
  category: string;
  confidence: number;
  top3: PredictionTop3Item[];
  model_version: string;
  is_guess: boolean;
}

export interface Source {
  source_id: string;
  rank: number;
  score: number;
  excerpt?: string | null;
  document_title?: string | null;
}

export interface SuggestionStep {
  text: string;
  sources: string[];
}

export interface ValidationNotes {
  dropped_citations_count: number;
  dropped_destructive_steps_count: number;
  dropped_uncited_steps_count: number;
  reconciliation_note: string;
}

export interface SuggestionContent {
  summary?: string;
  category_explanation?: string;
  steps?: SuggestionStep[];
  suggested_response?: string;
  evidence_sufficient?: boolean;
  offline_notice?: string;
  validation_notes?: ValidationNotes;
  [key: string]: unknown;
}

export type SuggestionMode = 'llm' | 'offline' | 'insufficient_evidence';
export type SuggestionStatus = 'pending' | 'approved' | 'edited' | 'rejected' | 'superseded';

export interface Suggestion {
  id: number;
  ticket_id: number;
  mode: SuggestionMode | string;
  status: SuggestionStatus | string;
  content: SuggestionContent;
  edited_response?: string | null;
  reviewer_note?: string | null;
  provider_model?: string | null;
  latency_ms?: number | null;
  created_at: string;
  reviewed_at?: string | null;
}

export interface Feedback {
  id: number;
  ticket_id: number;
  predicted_category: string;
  corrected_category: string;
  is_correct: boolean;
  note?: string | null;
  trainable: boolean;
  created_at: string;
  updated_at: string;
}

export interface FeedbackInput {
  corrected_category: string;
  is_correct?: boolean;
  note?: string;
  trainable?: boolean;
}

export interface Ticket {
  id: number;
  title: string;
  description: string;
  error_message?: string | null;
  status: string;
  created_at: string;
  prediction?: Prediction | null;
  sources?: Source[];
  suggestion?: Suggestion | null;
  feedback?: Feedback | null;
}

export interface TicketCreateInput {
  title: string;
  description: string;
  error_message?: string | null;
}


export interface TicketListResponse {
  items: Ticket[];
  total: number;
  limit: number;
  offset: number;
}

export interface CategoryCount {
  category: string;
  count: number;
}

export interface StatsResponse {
  total_tickets: number;
  awaiting_review: number;
  active_model_version: string | null;
  category_distribution: CategoryCount[];
}

export interface CategoryMetric {
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface ModelMetricsActive {
  accuracy: number;
  macro_precision: number;
  macro_recall: number;
  macro_f1: number;
  labels: string[];
  per_category: Record<string, CategoryMetric>;
  confusion_matrix: number[][];
}

export interface ComparisonModelMetrics {
  algorithm: string;
  accuracy: number;
  macro_precision: number;
  macro_recall: number;
  macro_f1: number;
  per_category: Record<string, CategoryMetric>;
}

export interface ModelMetricsData {
  disclaimer: string;
  version: string;
  evaluated_at: string;
  active_model: ModelMetricsActive;
  comparison_model?: ComparisonModelMetrics;
}

export interface ModelMetadataData {
  version: string;
  trained_at: string;
  n_train: number;
  n_test: number;
  n_feedback: number;
  active_algorithm: string;
  comparison_algorithm: string;
  selection_rationale: string;
  library_versions: Record<string, string>;
}

export interface ModelDetailsResponse {
  status: string;
  version: string | null;
  metadata: ModelMetadataData | null;
  metrics: ModelMetricsData | null;
}

export interface ModelVersion {
  id: number;
  version: string;
  status: 'active' | 'archived' | 'rejected' | 'rolled_back' | string;
  trained_at: string;
  n_train: number;
  n_feedback: number;
  n_test: number;
  metrics: Record<string, unknown>;
  decision_reason: string;
  created_at: string;
}

export interface SuggestionReviewInput {
  action: 'approve' | 'edit' | 'reject';
  edited_response?: string;
  reviewer_note?: string;
}

export interface ApiErrorDetail {
  message: string;
  status: number;
  details?: unknown;
}
