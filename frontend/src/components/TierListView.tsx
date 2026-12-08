import React, { useMemo } from 'react';
import { Award, Layers } from 'lucide-react';
import { CharacterSummary, GameMeta } from '../types';

interface TierListViewProps {
  game: GameMeta;
  characters: CharacterSummary[];
  loading: boolean;
  onSelectCharacter: (char: CharacterSummary) => void;
}

const TIER_DEFINITIONS: {
  tier: string;
  label: string;
  badgeClass: string;
  borderClass: string;
  glowClass: string;
}[] = [
  {
    tier: 'T0',
    label: 'Apex / Meta Defining',
    badgeClass: 'bg-gradient-to-br from-rose-500 to-red-600 text-white',
    borderClass: 'border-rose-500/40',
    glowClass: 'shadow-[0_0_24px_rgba(244,63,94,0.12)]',
  },
  {
    tier: 'T0.5',
    label: 'Premier / Top Contenders',
    badgeClass: 'bg-gradient-to-br from-orange-500 to-amber-600 text-white',
    borderClass: 'border-orange-500/35',
    glowClass: 'shadow-[0_0_20px_rgba(249,115,22,0.10)]',
  },
  {
    tier: 'T1',
    label: 'Strong / Meta Reliable',
    badgeClass: 'bg-gradient-to-br from-amber-400 to-yellow-500 text-slate-950',
    borderClass: 'border-amber-400/30',
    glowClass: '',
  },
  {
    tier: 'T1.5',
    label: 'Solid / Situational Value',
    badgeClass: 'bg-gradient-to-br from-emerald-400 to-teal-500 text-slate-950',
    borderClass: 'border-emerald-400/30',
    glowClass: '',
  },
  {
    tier: 'T2',
    label: 'Niche / Comfort Picks',
    badgeClass: 'bg-gradient-to-br from-sky-400 to-cyan-500 text-slate-950',
    borderClass: 'border-sky-400/30',
    glowClass: '',
  },
  {
    tier: 'T3',
    label: 'Specialized / Early Roster',
    badgeClass: 'bg-slate-600 text-slate-100',
    borderClass: 'border-slate-600/40',
    glowClass: '',
  },
];

export const TierListView: React.FC<TierListViewProps> = ({
  game,
  characters,
  loading,
  onSelectCharacter,
}) => {
  const grouped = useMemo(() => {
    const map: Record<string, CharacterSummary[]> = {};
    TIER_DEFINITIONS.forEach((t) => {
      map[t.tier] = [];
    });
    characters.forEach((c) => {
      const key = map[c.tier] ? c.tier : 'T2';
      map[key].push(c);
    });
    return map;
  }, [characters]);

  if (loading) {
    return (
      <div className="space-y-4">
        {Array.from({ length: 5 }).map((_, i) => (
          <div
            key={i}
            className="h-32 rounded-xl bg-[#10131C] border border-slate-800 animate-pulse"
          />
        ))}
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div className="rounded-xl bg-[#10131C]/38 backdrop-blur-md border border-white/15 shadow-[0_8px_32px_rgba(0,0,0,0.35)] p-5 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <Layers className="w-5 h-5 text-[#A855F7]" />
            <h1 className="text-2xl font-bold tracking-tight text-white">
              {game.name} Tier List
            </h1>
          </div>
          <p className="text-sm text-slate-300 mt-1">
            Endgame meta rankings across {characters.length} {game.short_name} characters. Click any portrait to open their full build guide.
          </p>
        </div>
        <div className="flex items-center gap-2 text-xs px-3 py-1.5 rounded-lg bg-[#131722]/40 backdrop-blur-md border border-white/10 text-slate-200">
          <Award className="w-4 h-4 text-[#00F0FF]" />
          Synced with GameSense.gg Meta
        </div>
      </div>

      <div className="space-y-3">
        {TIER_DEFINITIONS.map((def) => {
          const list = grouped[def.tier] || [];
          if (def.tier === 'T3' && list.length === 0) return null;

          return (
            <div
              key={def.tier}
              className={`rounded-xl overflow-hidden bg-[#10131C]/35 backdrop-blur-md border ${def.borderClass} ${def.glowClass} flex flex-col md:flex-row`}
            >
              {/* Tier Rank Column */}
              <div className="md:w-36 shrink-0 bg-[#131722]/40 backdrop-blur-md border-b md:border-b-0 md:border-r border-white/10 p-4 flex md:flex-col items-center justify-between md:justify-center gap-2 text-center">
                <span
                  className={`text-xl font-black tracking-tight px-3.5 py-1.5 rounded-lg shadow ${def.badgeClass}`}
                >
                  {def.tier}
                </span>
                <div>
                  <div className="text-[11px] font-semibold text-slate-300 leading-tight">
                    {def.label}
                  </div>
                  <div className="text-[10px] text-slate-500 mt-0.5 font-mono">
                    {list.length} units
                  </div>
                </div>
              </div>

              {/* Character Tiles */}
              <div className="flex-1 p-3.5 flex flex-wrap gap-2.5 items-start">
                {list.length === 0 ? (
                  <div className="text-xs text-slate-500 py-4 px-2">
                    No units currently placed in {def.tier}.
                  </div>
                ) : (
                  list.map((char) => {
                    const isFive = char.rarity >= 5;
                    return (
                      <button
                        key={char.id}
                        onClick={() => onSelectCharacter(char)}
                        title={`${char.name} (${char.element || 'Unit'} • ${char.role || char.weapon_type})`}
                        className="group w-20 sm:w-22 rounded-lg overflow-hidden bg-[#131722]/40 backdrop-blur-md border border-white/10 hover:border-[#00F0FF] transition-all hover:-translate-y-0.5 hover:shadow-[0_6px_18px_rgba(0,240,255,0.2)] cursor-pointer text-left"
                      >
                        <div
                          className={`relative aspect-square w-full overflow-hidden ${
                            isFive
                              ? 'bg-gradient-to-b from-amber-500/35 to-[#131722]/60'
                              : 'bg-gradient-to-b from-[#A855F7]/35 to-[#131722]/60'
                          }`}
                        >
                          {char.avatar_url ? (
                            <img
                              src={char.avatar_url}
                              alt={char.name}
                              loading="lazy"
                              className="w-full h-full object-cover object-top group-hover:scale-105 transition-transform duration-200"
                            />
                          ) : (
                            <div className="w-full h-full flex items-center justify-center text-xs font-bold text-slate-500">
                              {char.name.slice(0, 2)}
                            </div>
                          )}
                          {char.element && (
                            <span className="absolute top-1 left-1 text-[9px] font-semibold px-1.5 py-0.2 rounded bg-black/70 text-slate-100 border border-white/10">
                              {char.element}
                            </span>
                          )}
                        </div>
                        <div className="px-1.5 py-1.5 bg-[#0E1119]/45 backdrop-blur-md">
                          <div className="text-[11px] font-semibold text-slate-100 group-hover:text-[#00F0FF] truncate">
                            {char.name}
                          </div>
                          <div className="text-[9px] text-slate-400 truncate">
                            {char.role || char.weapon_type}
                          </div>
                        </div>
                      </button>
                    );
                  })
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
