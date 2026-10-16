import React, { useEffect, useState } from 'react';
import { Navbar } from './components/Navbar';
import { OverviewPage } from './pages/OverviewPage';
import { TicketsPage } from './pages/TicketsPage';
import { NewTicketPage } from './pages/NewTicketPage';
import { TicketDetailPage } from './pages/TicketDetailPage';
import { ModelPage } from './pages/ModelPage';
import { api } from './api/client';

export const App: React.FC = () => {
  const [currentTab, setCurrentTab] = useState<'overview' | 'tickets' | 'new-ticket' | 'ticket-detail' | 'model'>('overview');
  const [selectedTicketId, setSelectedTicketId] = useState<number | null>(null);
  const [activeModelVersion, setActiveModelVersion] = useState<string | null>(null);

  // Sync with browser hash on load and hashchange
  useEffect(() => {
    const parseHash = () => {
      const hash = window.location.hash.replace(/^#\/?/, '');
      if (hash.startsWith('tickets/')) {
        const idStr = hash.replace('tickets/', '');
        const id = parseInt(idStr, 10);
        if (!isNaN(id)) {
          setSelectedTicketId(id);
          setCurrentTab('ticket-detail');
          return;
        }
      }

      switch (hash) {
        case 'tickets':
          setCurrentTab('tickets');
          break;
        case 'new-ticket':
          setCurrentTab('new-ticket');
          break;
        case 'model':
          setCurrentTab('model');
          break;
        case 'overview':
        default:
          setCurrentTab('overview');
          break;
      }
    };

    parseHash();
    window.addEventListener('hashchange', parseHash);
    return () => window.removeEventListener('hashchange', parseHash);
  }, []);

  // Fetch system status once on startup for navbar telemetry
  useEffect(() => {
    const fetchStatus = async () => {
      try {
        const stats = await api.getStats();
        setActiveModelVersion(stats.active_model_version);
      } catch {
        // Active model indicator falls back gracefully
      }
    };
    fetchStatus();
  }, []);

  const navigateTo = (tab: string, ticketId?: number) => {
    if (tab === 'ticket-detail' && ticketId !== undefined) {
      setSelectedTicketId(ticketId);
      setCurrentTab('ticket-detail');
      window.location.hash = `tickets/${ticketId}`;
      window.scrollTo(0, 0);
      return;
    }

    if (tab === 'new-ticket') {
      setCurrentTab('new-ticket');
      window.location.hash = 'new-ticket';
      window.scrollTo(0, 0);
      return;
    }

    if (tab === 'tickets') {
      setCurrentTab('tickets');
      window.location.hash = 'tickets';
      window.scrollTo(0, 0);
      return;
    }

    if (tab === 'model') {
      setCurrentTab('model');
      window.location.hash = 'model';
      window.scrollTo(0, 0);
      return;
    }

    setCurrentTab('overview');
    window.location.hash = 'overview';
    window.scrollTo(0, 0);
  };

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900 font-sans antialiased">
      {/* Top Navigation */}
      <Navbar
        currentTab={currentTab}
        onSelectTab={(tab) => navigateTo(tab)}
        activeModelVersion={activeModelVersion}
      />

      {/* Main View Area */}
      <main className="flex-1 pb-16">
        {currentTab === 'overview' && (
          <OverviewPage onNavigate={(tab, id) => navigateTo(tab, id)} />
        )}

        {currentTab === 'tickets' && (
          <TicketsPage
            onSelectTicket={(id) => navigateTo('ticket-detail', id)}
            onNavigateNew={() => navigateTo('new-ticket')}
          />
        )}

        {currentTab === 'new-ticket' && (
          <NewTicketPage
            onBack={() => navigateTo('tickets')}
            onTicketCreated={(id) => navigateTo('ticket-detail', id)}
          />
        )}

        {currentTab === 'ticket-detail' && selectedTicketId !== null && (
          <TicketDetailPage
            ticketId={selectedTicketId}
            onBack={() => navigateTo('tickets')}
          />
        )}

        {currentTab === 'model' && <ModelPage />}
      </main>

      {/* Footer */}
      <footer className="bg-white border-t border-slate-200 py-6 text-center text-xs text-slate-400">
        <div className="max-w-7xl mx-auto px-4 flex flex-col sm:flex-row items-center justify-between gap-2">
          <span>AI Support Copilot &bull; Independent Engineering Prototype</span>
          <span className="font-mono text-2xs">All data synthetic &bull; Non-production</span>
        </div>
      </footer>
    </div>
  );
};

export default App;
