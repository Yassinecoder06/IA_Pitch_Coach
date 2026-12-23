import { Link } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { AudioLines, Flame, Pause, Play, Trophy } from 'lucide-react';
import { PageHeader } from '@/components/PageHeader';
import { arcadeApi } from '@/lib/arcade';
import { count, errorText } from '@/lib/format';
import { GAMES, type GameId } from './games';

const ICONS: Record<GameId, typeof Pause> = { pitch_surfer: AudioLines, pause_power: Pause };

export function ArcadePage() {
  const { data, error } = useQuery({ queryKey: ['arcade'], queryFn: arcadeApi.summary });
  const queue = data?.queue ?? [];
  // Today's drills first, in the order they matter.
  const order = [...queue.map(q => GAMES[q.game]), ...Object.values(GAMES).filter(g => !queue.some(q => q.game === g.id))];

  return (
    <div className="page">
      <PageHeader title="Training arcade" hint="One-minute games that build the habits your takes are scored on.">
        {data && (
          <p className="card flex items-center gap-2 !px-4 !py-2.5 text-sm" data-testid="streak">
            <Flame className={`h-5 w-5 ${data.streak_days ? 'text-amber-400' : 'text-neutral-600'}`} aria-hidden />
            {data.streak_days ? (
              <span>
                <strong>{count(data.streak_days, 'day')} in a row</strong>
                {!data.played_today && <span className="text-neutral-400">, play today to keep it</span>}
              </span>
            ) : (
              'Play today to start a streak'
            )}
          </p>
        )}
      </PageHeader>
      {error && <p role="alert" className="text-rose-300">{errorText(error)}</p>}
      <ul className="grid gap-5 sm:grid-cols-2" data-testid="games">
        {order.map(g => {
          const Icon = ICONS[g.id];
          const why = queue.find(q => q.game === g.id)?.reason;
          const best = Math.max(0, ...Object.values(data?.games.find(x => x.id === g.id)?.bests ?? {}).map(Number));
          return (
            <li key={g.id}>
              <Link to={`/arcade/${g.id}`} className={`card lift flex h-full gap-4 hover:border-purple-500/60 ${why ? 'border-purple-500/40' : ''}`}>
                <span className="flex h-14 w-14 shrink-0 items-center justify-center rounded-2xl bg-purple-600/20 text-purple-300">
                  <Icon className="h-7 w-7" aria-hidden />
                </span>
                <span className="flex min-w-0 flex-1 flex-col gap-1">
                  <span className="text-lg font-bold leading-tight">{g.title}</span>
                  <span className="text-sm font-medium text-purple-300">{g.skill}</span>
                  <span className="text-sm leading-relaxed text-neutral-300">{g.how}</span>
                  {why && <span className="text-sm text-amber-300">Pick this today: {why}.</span>}
                  <span className="mt-auto flex flex-wrap items-center gap-2 pt-3">
                    <span className="chip bg-purple-600 text-[#fff]">
                      <Play className="h-3 w-3" aria-hidden /> Play
                    </span>
                    {best > 0 && (
                      <span className="chip bg-amber-500/15 text-amber-300">
                        <Trophy className="h-3 w-3" aria-hidden /> Best {Math.round(best)}
                      </span>
                    )}
                  </span>
                </span>
              </Link>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
