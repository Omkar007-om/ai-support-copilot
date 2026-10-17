import React, { useState } from 'react';
import { AlertCircle, Sparkles, Send, ArrowLeft } from 'lucide-react';
import { api } from '../api/client';
import type { TicketCreateInput } from '../api/types';

interface NewTicketPageProps {
  onBack: () => void;
  onTicketCreated: (id: number) => void;
}

interface IncidentTemplate {
  label: string;
  category: string;
  title: string;
  description: string;
  errorMessage?: string;
}

const COMMON_INCIDENT_TEMPLATES: IncidentTemplate[] = [
  {
    label: 'Database Connection Pool Exhausted',
    category: 'Database',
    title: 'PostgreSQL connection pool exhausted during payment batch processing',
    description:
      'Backend workers are timing out when attempting to acquire database connections during the 02:00 UTC reconciliation job. Several concurrent tasks report maximum connection pool limit reached.',
    errorMessage: 'FATAL: remaining connection slots are reserved for non-replication superuser connections (psycopg2.OperationalError)',
  },
  {
    label: 'Office VPN Tunnel Flapping',
    category: 'Network',
    title: 'Corporate VPN tunnel dropping connection every 15 minutes',
    description:
      'Multiple remote staff in the APAC zone report the corporate IPSec VPN gateway disconnects repeatedly during video conference calls. Tracert reveals packet drops near the edge router.',
    errorMessage: 'IPSec SA negotiation timed out; peer gateway 198.51.100.1 unreachable on UDP 500',
  },
  {
    label: 'OAuth SSO Token Expired',
    category: 'Access and Authentication',
    title: 'Single Sign-On login loop for marketing team users',
    description:
      'Users navigating to the internal metrics portal are redirected back to the identity provider sign-in page in an infinite loop. JWT claims appear rejected due to clock skew or missing group attributes.',
    errorMessage: 'HTTP 401 Unauthorized: JWT validation failed (Signature has expired or issuer mismatch)',
  },
  {
    label: 'Application 500 NullPointer',
    category: 'Application Errors',
    title: 'Unhandled 500 Internal Server Error on user profile avatar upload',
    description:
      'When users attempt to upload a PNG avatar larger than 2MB, the web client crashes with a generic 500 error page. The uploaded payload is partially processed before failing.',
    errorMessage: 'java.lang.NullPointerException: Cannot invoke "java.io.InputStream.read()" at com.corp.media.UploadHandler.process(UploadHandler.java:142)',
  },
  {
    label: 'Kubernetes Disk Pressure',
    category: 'Server and Infrastructure',
    title: 'Node eviction triggered by high disk utilization on cluster node-04',
    description:
      'Several pods were unexpectedly evicted on worker node-04 due to Kubelet reporting DiskPressure condition. Root volume /var/lib/docker/overlay2 is at 98% capacity.',
    errorMessage: 'KubeletHasDiskPressure: Eviction threshold reached for root filesystem /dev/sda1 (available: 1.2Gi / 100Gi)',
  },
  {
    label: 'Worker CPU Throttling Spike',
    category: 'Performance Issues',
    title: 'Severe latency degradation and 99th percentile spike on search service',
    description:
      'Search query latencies surged from 120ms to over 4200ms following the morning traffic surge. Grafana shows CPU throttling reaching 85% with continuous garbage collection pauses.',
    errorMessage: 'cgroups v2: cpu.stat nr_throttled=14201 throttled_usec=892300000',
  },
];

export const NewTicketPage: React.FC<NewTicketPageProps> = ({
  onBack,
  onTicketCreated,
}) => {
  const [title, setTitle] = useState('');
  const [description, setDescription] = useState('');
  const [errorMessage, setErrorMessage] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const applyTemplate = (tpl: IncidentTemplate) => {
    setTitle(tpl.title);
    setDescription(tpl.description);
    setErrorMessage(tpl.errorMessage || '');
    setError(null);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);

    const trimmedTitle = title.trim();
    const trimmedDesc = description.trim();
    const trimmedError = errorMessage.trim();

    if (trimmedTitle.length < 3 || trimmedTitle.length > 200) {
      setError('Title must be between 3 and 200 characters.');
      return;
    }

    if (trimmedDesc.length < 10 || trimmedDesc.length > 5000) {
      setError('Description must be between 10 and 5000 characters.');
      return;
    }

    if (trimmedError.length > 2000) {
      setError('Error message cannot exceed 2000 characters.');
      return;
    }

    setLoading(true);
    try {
      const payload: TicketCreateInput = {
        title: trimmedTitle,
        description: trimmedDesc,
        error_message: trimmedError || null,
      };

      const newTicket = await api.createTicket(payload);
      onTicketCreated(newTicket.id);
    } catch (err: unknown) {
      if (err instanceof Error) {
        setError(err.message);
      } else {
        setError('Failed to create ticket.');
      }
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="p-6 md:p-8 max-w-4xl mx-auto space-y-6">
      {/* Navigation and Header */}
      <div className="flex items-center gap-3">
        <button
          onClick={onBack}
          className="p-2 text-slate-500 hover:text-slate-900 hover:bg-slate-100 rounded-lg transition"
          aria-label="Back to tickets list"
        >
          <ArrowLeft className="w-5 h-5" />
        </button>
        <div>
          <h1 className="text-2xl font-bold text-slate-900 tracking-tight">Create Support Ticket</h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Log an incident to trigger automated AI classification, runbook retrieval, and recommended troubleshooting steps.
          </p>
        </div>
      </div>

      {/* Incident Template Quick-Fill */}
      <div className="bg-slate-50 border border-slate-200 rounded-xl p-5 space-y-3">
        <div className="flex items-center gap-2 text-slate-900 font-semibold text-sm">
          <Sparkles className="w-4 h-4 text-blue-600" />
          <span>Common Technical Incident Templates</span>
        </div>
        <p className="text-xs text-slate-600">
          Quickly pre-fill fields for standard recurring incidents, or type custom issue details directly below:
        </p>
        <div className="flex flex-wrap gap-2 pt-1">
          {COMMON_INCIDENT_TEMPLATES.map((tpl) => (
            <button
              key={tpl.label}
              type="button"
              onClick={() => applyTemplate(tpl)}
              className="text-xs font-medium bg-white hover:bg-blue-50 text-slate-700 hover:text-blue-700 border border-slate-200 px-3 py-1.5 rounded-md transition shadow-2xs hover:border-blue-300"
            >
              {tpl.label}
            </button>
          ))}
        </div>
      </div>

      {/* Error Notice */}
      {error && (
        <div className="bg-rose-50 border border-rose-200 rounded-lg p-4 text-xs text-rose-800 flex items-center gap-2">
          <AlertCircle className="w-4 h-4 text-rose-600 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Main Ticket Form */}
      <form onSubmit={handleSubmit} className="bg-white p-6 md:p-8 rounded-xl border border-slate-200 shadow-xs space-y-6">
        {/* Title */}
        <div className="space-y-1.5">
          <div className="flex justify-between items-center">
            <label htmlFor="ticket-title" className="text-xs font-semibold text-slate-700 uppercase tracking-wider">
              Ticket Title <span className="text-rose-500">*</span>
            </label>
            <span className="text-xs text-slate-400 font-mono">{title.length}/200</span>
          </div>
          <input
            id="ticket-title"
            type="text"
            required
            minLength={3}
            maxLength={200}
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            placeholder="e.g. PostgreSQL database query timeout during checkout"
            className="w-full px-3.5 py-2.5 border border-slate-300 rounded-lg text-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500"
          />
        </div>

        {/* Description */}
        <div className="space-y-1.5">
          <div className="flex justify-between items-center">
            <label htmlFor="ticket-description" className="text-xs font-semibold text-slate-700 uppercase tracking-wider">
              Issue Description & Symptoms <span className="text-rose-500">*</span>
            </label>
            <span className="text-xs text-slate-400 font-mono">{description.length}/5000</span>
          </div>
          <textarea
            id="ticket-description"
            required
            rows={5}
            minLength={10}
            maxLength={5000}
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            placeholder="Describe what occurred, impacted components, user observations, and system behavior..."
            className="w-full px-3.5 py-2.5 border border-slate-300 rounded-lg text-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500"
          />
        </div>

        {/* Error Message */}
        <div className="space-y-1.5">
          <div className="flex justify-between items-center">
            <label htmlFor="ticket-error" className="text-xs font-semibold text-slate-700 uppercase tracking-wider">
              Optional Error Log or Stack Trace
            </label>
            <span className="text-xs text-slate-400 font-mono">{errorMessage.length}/2000</span>
          </div>
          <textarea
            id="ticket-error"
            rows={3}
            maxLength={2000}
            value={errorMessage}
            onChange={(e) => setErrorMessage(e.target.value)}
            placeholder="Optional raw error string, stack trace, or terminal log excerpt..."
            className="w-full px-3.5 py-2.5 border border-slate-300 rounded-lg text-sm font-mono text-xs focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500"
          />
        </div>

        {/* Submit Actions */}
        <div className="pt-4 border-t border-slate-100 flex items-center justify-between">
          <button
            type="button"
            onClick={onBack}
            className="px-4 py-2 text-sm font-medium text-slate-600 hover:text-slate-900 transition"
          >
            Cancel
          </button>

          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center gap-2 px-5 py-2.5 bg-blue-600 text-white text-sm font-semibold rounded-lg hover:bg-blue-700 disabled:opacity-50 transition shadow-sm"
          >
            {loading ? (
              <>
                <div className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin" />
                <span>Processing Ticket...</span>
              </>
            ) : (
              <>
                <Send className="w-4 h-4" />
                <span>Submit Ticket</span>
              </>
            )}
          </button>
        </div>
      </form>
    </div>
  );
};
