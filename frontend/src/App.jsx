import { useState } from 'react';
import { BrowserRouter, Routes, Route } from 'react-router-dom';
import { ThemeProvider } from './context/ThemeContext';
import Nav from './components/Nav';
import Footer from './components/Footer';
import CopilotDrawer from './components/CopilotDrawer';
import ArchitectureDrawer from './components/ArchitectureDrawer';
import Home from './pages/Home';
import Terminal from './pages/Terminal';
import Markets from './pages/Markets';
import Research from './pages/Research';
import NotFound from './pages/NotFound';

function AppLayout() {
  const [copilotOpen, setCopilotOpen] = useState(false);
  const [copilotInitialQuery, setCopilotInitialQuery] = useState('');
  const [archOpen, setArchOpen] = useState(false);

  const handleOpenWithQuery = (queryText) => {
    setCopilotInitialQuery(queryText || '');
    setCopilotOpen(true);
  };

  return (
    <div className="flex flex-col min-h-screen bg-zinc-50 dark:bg-zinc-950 text-zinc-900 dark:text-zinc-50">
      <Nav onToggleCopilot={() => setCopilotOpen((prev) => !prev)} />

      <main className="flex-1 pt-14">
        <Routes>
          <Route
            path="/"
            element={
              <Home
                onOpenCopilot={() => handleOpenWithQuery('')}
                onOpenArchitecture={() => setArchOpen(true)}
                onAnalyzeStory={(story) =>
                  handleOpenWithQuery(
                    `Analyze this financial news story: "${story.title}". What is the market impact and implications for ${story.primary_ticker || 'related sector'}?`
                  )
                }
              />
            }
          />
          <Route path="/terminal" element={<Terminal />} />
          <Route path="/markets" element={<Markets onOpenCopilot={() => handleOpenWithQuery('')} />} />
          <Route path="/research" element={<Research onOpenCopilot={() => handleOpenWithQuery('')} />} />
          <Route path="*" element={<NotFound />} />
        </Routes>
      </main>

      <Footer onOpenArchitecture={() => setArchOpen(true)} />

      <CopilotDrawer
        isOpen={copilotOpen}
        onClose={() => {
          setCopilotOpen(false);
          setCopilotInitialQuery('');
        }}
        initialQuery={copilotInitialQuery}
      />

      <ArchitectureDrawer isOpen={archOpen} onClose={() => setArchOpen(false)} />
    </div>
  );
}

export default function App() {
  return (
    <ThemeProvider>
      <BrowserRouter>
        <AppLayout />
      </BrowserRouter>
    </ThemeProvider>
  );
}
