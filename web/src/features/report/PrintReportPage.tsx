import { useEffect } from 'react';
import { Link, useParams } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { errorText } from '@/lib/format';
import { rehearsalsApi } from '@/lib/rehearsals';
import { Report } from './ReportPage';

/** The report on white paper. "Save as PDF" in the print dialog makes the file. */
export function PrintReportPage() {
  const { rehearsalId = '' } = useParams();
  const { data: r, error } = useQuery({ queryKey: ['rehearsal', rehearsalId], queryFn: () => rehearsalsApi.get(rehearsalId) });

  // Paper is white, whatever the theme on screen.
  useEffect(() => {
    const { theme } = document.documentElement.dataset;
    document.documentElement.dataset.theme = 'light';
    return () => void (document.documentElement.dataset.theme = theme);
  }, []);

  useEffect(() => {
    if (r) document.title = `${r.title}, pitch report`;
    return () => void (document.title = 'AI Pitch Coach');
  }, [r]);

  if (error) return <p className="p-6" role="alert">{errorText(error)}</p>;
  if (!r) return <p className="p-6" role="status">Loading…</p>;
  if (r.status !== 'done') return <p className="p-6">This report is not ready yet.</p>;
  return (
    <div className="min-h-screen bg-app px-6 py-4">
      <div className="no-print mx-auto mb-6 flex max-w-4xl items-center justify-between">
        <Link to={`/report/${r.id}`} className="btn">
          Back to the report
        </Link>
        <button onClick={() => window.print()} className="btn btn-primary" data-testid="print">
          Print or save as PDF
        </button>
      </div>
      <div className="mx-auto max-w-4xl">
        <Report r={r} print />
      </div>
    </div>
  );
}
