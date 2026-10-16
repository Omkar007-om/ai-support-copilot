import React from 'react';
import { BarChart3, Bot, FileText, PlusCircle, ShieldCheck } from 'lucide-react';

interface NavbarProps {
  currentTab: string;
  onSelectTab: (tab: string) => void;
  activeModelVersion?: string | null;
}

export const Navbar: React.FC<NavbarProps> = ({
  currentTab,
  onSelectTab,
  activeModelVersion,
}) => {
  const navItems = [
    { id: 'overview', label: 'Overview', icon: BarChart3 },
    { id: 'tickets', label: 'Tickets', icon: FileText },
    { id: 'new-ticket', label: 'New Ticket', icon: PlusCircle },
    { id: 'model', label: 'Model & Metrics', icon: ShieldCheck },
  ];

  return (
    <header className="bg-white border-b border-slate-200 sticky top-0 z-30">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between h-16">
          {/* Logo and Brand */}
          <div className="flex items-center gap-3">
            <button
              onClick={() => onSelectTab('overview')}
              className="flex items-center gap-2.5 text-left group focus:outline-none focus:ring-2 focus:ring-blue-500 rounded-lg p-1"
              aria-label="Navigate to Overview"
            >
              <div className="w-9 h-9 rounded-lg bg-blue-600 flex items-center justify-center text-white shadow-sm group-hover:bg-blue-700 transition">
                <Bot className="w-5 h-5" />
              </div>
              <div>
                <span className="text-base font-bold text-slate-900 tracking-tight block">
                  AI Support Copilot
                </span>
                <span className="text-xs text-slate-500 font-medium block">
                  Enterprise IT Prototype
                </span>
              </div>
            </button>
          </div>

          {/* Nav Items */}
          <nav className="flex items-center space-x-1 sm:space-x-2" aria-label="Main Navigation">
            {navItems.map((item) => {
              const Icon = item.icon;
              const isActive = currentTab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => onSelectTab(item.id)}
                  className={`flex items-center gap-2 px-3 py-2 rounded-md text-sm font-medium transition ${
                    isActive
                      ? 'bg-blue-50 text-blue-700'
                      : 'text-slate-600 hover:text-slate-900 hover:bg-slate-100'
                  }`}
                  aria-current={isActive ? 'page' : undefined}
                >
                  <Icon className="w-4 h-4" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>

          {/* Active Model Indicator */}
          <div className="hidden md:flex items-center gap-2">
            <div className="text-right">
              <span className="text-xs text-slate-400 block font-mono">ACTIVE MODEL</span>
              <span className="text-xs font-semibold text-slate-700 font-mono">
                {activeModelVersion ? `v${activeModelVersion.replace(/^v/, '')}` : 'Offline'}
              </span>
            </div>
            <span
              className={`w-2.5 h-2.5 rounded-full ${
                activeModelVersion ? 'bg-emerald-500' : 'bg-amber-400'
              }`}
              title={activeModelVersion ? 'Active Model Online' : 'No Model Loaded'}
            />
          </div>
        </div>
      </div>
    </header>
  );
};
