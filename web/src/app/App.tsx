import React, { Suspense, lazy } from 'react';
import { Navigate, Route, Routes } from 'react-router-dom';
import { AccountGate } from '@/features/auth/AccountGate';
import { ErrorBoundary } from '@/components/ErrorBoundary';
import { Shell } from './Shell';

const page = <K extends string>(load: () => Promise<Record<K, React.ComponentType>>, name: K) =>
  lazy(() => load().then(m => ({ default: m[name] })));

const CoachPage = page(() => import('@/features/coach/CoachPage'), 'CoachPage');
const PracticePage = page(() => import('@/features/rehearse/PracticePage'), 'PracticePage');
const StudioPage = page(() => import('@/features/rehearse/StudioPage'), 'StudioPage');
const HotSeatPage = page(() => import('@/features/hotseat/HotSeatPage'), 'HotSeatPage');
const HotSeatRoundPage = page(() => import('@/features/hotseat/HotSeatRoundPage'), 'HotSeatRoundPage');
const DecksPage = page(() => import('@/features/decks/DecksPage'), 'DecksPage');
const DeckEditorPage = page(() => import('@/features/decks/DeckEditorPage'), 'DeckEditorPage');
const ReportPage = page(() => import('@/features/report/ReportPage'), 'ReportPage');
const PrintReportPage = page(() => import('@/features/report/PrintReportPage'), 'PrintReportPage');
const HistoryPage = page(() => import('@/features/history/HistoryPage'), 'HistoryPage');
const ComparePage = page(() => import('@/features/history/ComparePage'), 'ComparePage');
const ArcadePage = page(() => import('@/features/arcade/ArcadePage'), 'ArcadePage');
const GamePage = page(() => import('@/features/arcade/GamePage'), 'GamePage');
const SettingsPage = page(() => import('@/features/settings/SettingsPage'), 'SettingsPage');
const ConsentPage = page(() => import('@/features/connect/ConsentPage'), 'ConsentPage');

export default function App() {
  return (
    <AccountGate>
      <ErrorBoundary>
      <Suspense fallback={<p className="p-6 text-neutral-400" role="status">Loading…</p>}>
        <Routes>
          <Route path="/report/:rehearsalId/print" element={<PrintReportPage />} />
          <Route path="/connect/authorize" element={<ConsentPage />} />
          <Route element={<Shell />}>
            <Route index element={<Navigate to="/coach" replace />} />
            <Route path="/coach" element={<CoachPage />} />
            <Route path="/practice" element={<PracticePage />} />
            <Route path="/rehearse" element={<StudioPage />} />
            <Route path="/hot-seat" element={<HotSeatPage />} />
            <Route path="/hot-seat/:seatId" element={<HotSeatRoundPage />} />
            <Route path="/decks" element={<DecksPage />} />
            <Route path="/decks/:deckId" element={<DeckEditorPage />} />
            <Route path="/report/:rehearsalId" element={<ReportPage />} />
            <Route path="/history" element={<HistoryPage />} />
            <Route path="/history/compare" element={<ComparePage />} />
            <Route path="/arcade" element={<ArcadePage />} />
            <Route path="/arcade/:gameId" element={<GamePage />} />
            <Route path="/settings/:section?" element={<SettingsPage />} />
            <Route path="*" element={<Navigate to="/coach" replace />} />
          </Route>
        </Routes>
      </Suspense>
      </ErrorBoundary>
    </AccountGate>
  );
}
