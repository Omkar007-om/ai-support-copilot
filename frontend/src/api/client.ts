/**
 * Typed HTTP API client for the AI Support Copilot backend.
 *
 * SECURITY & ARCHITECTURAL NOTE:
 * When VITE_API_KEY is set in frontend/.env, it is forwarded in the 'X-API-Key'
 * header. Note that all VITE_* environment variables are bundled into public client-side
 * JavaScript and visible via browser developer tools. This is strictly designed for local
 * prototyping and demo gates, not production authentication.
 */

import type {
  Feedback,
  FeedbackInput,
  ModelDetailsResponse,
  ModelVersion,
  StatsResponse,
  Suggestion,
  SuggestionReviewInput,
  Ticket,
  TicketCreateInput,
  TicketListResponse,
} from './types';

export class ApiError extends Error {
  status: number;
  details?: unknown;

  constructor(message: string, status: number, details?: unknown) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.details = details;
  }
}

const API_KEY = import.meta.env.VITE_API_KEY || '';

async function request<T>(endpoint: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers || {});
  headers.set('Accept', 'application/json');

  if (API_KEY) {
    headers.set('X-API-Key', API_KEY);
  }

  if (options.body && !(options.body instanceof FormData)) {
    headers.set('Content-Type', 'application/json');
  }

  const response = await fetch(endpoint, {
    ...options,
    headers,
  });

  if (!response.ok) {
    let errorDetail = 'An unexpected error occurred.';
    let details: unknown = undefined;
    try {
      const errJson = await response.json();
      if (errJson && typeof errJson === 'object') {
        if ('detail' in errJson && typeof errJson.detail === 'string') {
          errorDetail = errJson.detail;
        } else if ('message' in errJson && typeof errJson.message === 'string') {
          errorDetail = errJson.message;
        } else {
          details = errJson;
          errorDetail = JSON.stringify(errJson);
        }
      }
    } catch {
      errorDetail = response.statusText || `HTTP Error ${response.status}`;
    }

    throw new ApiError(errorDetail, response.status, details);
  }

  if (response.status === 204) {
    return {} as T;
  }

  return response.json() as Promise<T>;
}

export const api = {
  /** Retrieve overview statistics and category counts */
  async getStats(): Promise<StatsResponse> {
    return request<StatsResponse>('/api/stats');
  },

  /** Retrieve active ML model metadata and evaluation metrics */
  async getModelDetails(): Promise<ModelDetailsResponse> {
    return request<ModelDetailsResponse>('/api/model');
  },

  /** List support tickets with optional search query and category filter */
  async listTickets(params?: {
    q?: string;
    category?: string;
    limit?: number;
    offset?: number;
  }): Promise<TicketListResponse> {
    const query = new URLSearchParams();
    if (params?.q) query.set('q', params.q);
    if (params?.category) query.set('category', params.category);
    if (params?.limit !== undefined) query.set('limit', params.limit.toString());
    if (params?.offset !== undefined) query.set('offset', params.offset.toString());

    const qs = query.toString();
    return request<TicketListResponse>(`/api/tickets${qs ? `?${qs}` : ''}`);
  },

  /** Retrieve full details of a single ticket including prediction and sources */
  async getTicket(id: number): Promise<Ticket> {
    return request<Ticket>(`/api/tickets/${id}`);
  },

  /** Submit a new support ticket */
  async createTicket(input: TicketCreateInput): Promise<Ticket> {
    return request<Ticket>('/api/tickets', {
      method: 'POST',
      body: JSON.stringify(input),
    });
  },

  /** Regenerate copilot suggestion for a ticket */
  async generateSuggestion(ticketId: number): Promise<Suggestion> {
    return request<Suggestion>(`/api/tickets/${ticketId}/suggestion`, {
      method: 'POST',
    });
  },

  /** Submit a human review decision (approve, edit, reject) on a pending suggestion */
  async reviewSuggestion(ticketId: number, input: SuggestionReviewInput): Promise<Suggestion> {
    return request<Suggestion>(`/api/tickets/${ticketId}/suggestion/review`, {
      method: 'POST',
      body: JSON.stringify(input),
    });
  },

  /** Retrieve valid category classes from active model pipeline */
  async getCategories(): Promise<string[]> {
    return request<string[]>('/api/categories');
  },

  /** Submit or update verified ground truth feedback for a ticket */
  async submitFeedback(ticketId: number, input: FeedbackInput): Promise<Feedback> {
    return request<Feedback>(`/api/tickets/${ticketId}/feedback`, {
      method: 'POST',
      body: JSON.stringify(input),
    });
  },

  /** Retrieve model version history and governance records */
  async getModelVersions(): Promise<ModelVersion[]> {
    return request<ModelVersion[]>('/api/model/versions');
  },
};

