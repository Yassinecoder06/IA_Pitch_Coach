import { useEffect } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { rehearsalsApi } from '@/lib/rehearsals';

/** One take, refreshed while it is analysed, then slowly so that feedback saved from a chat shows up by itself. */
export function useRehearsal(id: string | undefined) {
  const qc = useQueryClient();
  const query = useQuery({
    queryKey: ['rehearsal', id],
    queryFn: () => rehearsalsApi.get(id!),
    enabled: !!id,
    refetchInterval: q => (q.state.data?.status === 'processing' ? 1500 : q.state.data?.status === 'done' && !q.state.data.feedback ? 10_000 : false),
  });
  const status = query.data?.status;
  useEffect(() => {
    if (status === 'done') void qc.invalidateQueries({ queryKey: ['rehearsals'] });
  }, [status, qc]);
  return query;
}
