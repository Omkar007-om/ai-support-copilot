import React from 'react';

interface StatusBadgeProps {
  status: string;
  type?: 'ticket' | 'suggestion' | 'mode';
}

export const StatusBadge: React.FC<StatusBadgeProps> = ({ status, type = 'ticket' }) => {
  let colorClass = 'bg-slate-100 text-slate-800 border-slate-300';

  if (type === 'ticket') {
    switch (status.toLowerCase()) {
      case 'new':
        colorClass = 'bg-blue-50 text-blue-700 border-blue-200';
        break;
      case 'suggested':
        colorClass = 'bg-indigo-50 text-indigo-700 border-indigo-200';
        break;
      case 'reviewed':
        colorClass = 'bg-emerald-50 text-emerald-700 border-emerald-200';
        break;
      case 'resolved':
      case 'closed':
        colorClass = 'bg-gray-100 text-gray-700 border-gray-300';
        break;
      default:
        colorClass = 'bg-slate-100 text-slate-700 border-slate-300';
    }
  } else if (type === 'suggestion') {
    switch (status.toLowerCase()) {
      case 'pending':
        colorClass = 'bg-amber-50 text-amber-700 border-amber-200';
        break;
      case 'approved':
        colorClass = 'bg-emerald-50 text-emerald-700 border-emerald-200';
        break;
      case 'edited':
        colorClass = 'bg-purple-50 text-purple-700 border-purple-200';
        break;
      case 'rejected':
        colorClass = 'bg-rose-50 text-rose-700 border-rose-200';
        break;
      case 'superseded':
        colorClass = 'bg-gray-100 text-gray-500 border-gray-200';
        break;
      default:
        colorClass = 'bg-slate-100 text-slate-700 border-slate-300';
    }
  } else if (type === 'mode') {
    switch (status.toLowerCase()) {
      case 'llm':
        colorClass = 'bg-emerald-50 text-emerald-700 border-emerald-300';
        break;
      case 'offline':
        colorClass = 'bg-amber-50 text-amber-800 border-amber-300';
        break;
      case 'insufficient_evidence':
        colorClass = 'bg-slate-100 text-slate-700 border-slate-300';
        break;
      default:
        colorClass = 'bg-gray-100 text-gray-700 border-gray-300';
    }
  }

  return (
    <span
      className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium border ${colorClass}`}
    >
      {status.replace(/_/g, ' ')}
    </span>
  );
};
