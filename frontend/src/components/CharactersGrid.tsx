import React, { useMemo, useState } from 'react';
import { Filter, Search, Star } from 'lucide-react';
import { CharacterSummary, GameMeta } from '../types';

interface CharactersGridProps {
  game: GameMeta;
  characters: CharacterSummary[];
  loading: boolean;
  onSelectCharacter: (char: CharacterSummary) => void;
}

const TIER_STYLES: Record<string, string> = {
  T0: 'bg-rose-500/90 text-white border-rose-300/60 shadow-[0_0_12px_rgba(244,63,94,0.45)]',
  'T0.5': 'bg-orange-500/90 text-white border-orange-300/60 shadow-[0_0_10px_rgba(249,115,22,0.4)]',
  T1: 'bg-amber-500/90 text-slate-950 border-amber-200/70',
  'T1.5': 'bg-emerald-500/90 text-slate-950 border-emerald-200/60',
  T2: 'bg-sky-500/90 text-slate-950 border-sky-200/60',
  T3: 'bg-slate-600/90 text-slate-100 border-slate-400/50',
};

const ELEMENT_COLORS: Record<string, string> = {
  Spectro: 'text-amber-300 bg-amber-500/15 border-amber-400/40',
  Havoc: 'text-fuchsia-300 bg-fuchsia-500/15 border-fuchsia-400/40',
  Aero: 'text-emerald-300 bg-emerald-500/15 border-emerald-400/40',
  Glacio: 'text-cyan-300 bg-cyan-500/15 border-cyan-400/40',
  Fusion: 'text-orange-300 bg-orange-500/15 border-orange-400/40',
  Electro: 'text-violet-300 bg-violet-500/15 border-violet-400/40',
  Lightning: 'text-violet-300 bg-violet-500/15 border-violet-400/40',
  Electric: 'text-cyan-300 bg-cyan-500/15 border-cyan-400/40',
  Fire: 'text-orange-300 bg-orange-500/15 border-orange-400/40',
  Pyro: 'text-orange-300 bg-orange-500/15 border-orange-400/40',
  Ice: 'text-sky-300 bg-sky-500/15 border-sky-400/40',
  Cryo: 'text-sky-300 bg-sky-500/15 border-sky-400/40',
  Frost: 'text-cyan-200 bg-cyan-500/20 border-cyan-300/50',
  Hydro: 'text-blue-300 bg-blue-500/15 border-blue-400/40',
  Wind: 'text-emerald-300 bg-emerald-500/15 border-emerald-400/40',
  Anemo: 'text-emerald-300 bg-emerald-500/15 border-emerald-400/40',
  Quantum: 'text-indigo-300 bg-indigo-500/15 border-indigo-400/40',
  Imaginary: 'text-yellow-300 bg-yellow-500/15 border-yellow-400/40',
  Physical: 'text-slate-200 bg-slate-500/20 border-slate-400/40',
  Ether: 'text-pink-300 bg-pink-500/15 border-pink-400/40',
  Geo: 'text-amber-300 bg-amber-500/15 border-amber-400/40',
  Dendro: 'text-lime-300 bg-lime-500/15 border-lime-400/40',
};

export const CharactersGrid: React.FC<CharactersGridProps> = ({
  game,
  characters,
  loading,
  onSelectCharacter,
}) => {
  const [search, setSearch] = useState('');
  const [rarityFilter, setRarityFilter] = useState<'all' | 5 | 4>('all');
  const [elementFilter, setElementFilter] = useState<string>('All');

  const elements = useMemo(() => {
    const set = new Set<string>();
    characters.forEach((c) => {
      if (c.element) set.add(c.element);
    });
    return ['All', ...Array.from(set).sort()];
  }, [characters]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return characters.filter((c) => {
      if (rarityFilter !== 'all' && c.rarity !== rarityFilter) return false;
      if (elementFilter !== 'All' && c.element !== elementFilter) return false;
      if (q) {
        const hay = `${c.name} ${c.element} ${c.weapon_type} ${c.role}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [characters, rarityFilter, elementFilter, search]);

  return (
    <div className="space-y-5">
      {/* Header Banner */}
      <div className="rounded-xl bg-[#10131C]/38 backdrop-blur-md border border-white/15 shadow-[0_8px_32px_rgba(0,0,0,0.35)] p-5 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div>
          <div className="flex items-center gap-2.5">
            <h1 className="text-2xl font-bold tracking-tight text-white">
              {game.name} Characters
            </h1>
            <span className="text-xs font-mono px-2.5 py-0.5 rounded-full bg-[#00F0FF]/15 text-[#00F0FF] border border-[#00F0FF]/35">
              {filtered.length} / {characters.length}
            </span>
          </div>
          <p className="text-sm text-slate-300 mt-1">{game.description}</p>
        </div>

        {/* Search Input */}
        <div className="relative w-full lg:w-80">
          <Search className="w-4 h-4 text-slate-400 absolute left-3.5 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder={`Search ${game.short_name} roster, role, weapon...`}
            className="w-full pl-10 pr-4 py-2.5 rounded-lg bg-[#0B0D13]/55 backdrop-blur-md border border-white/10 text-sm text-slate-100 placeholder:text-slate-400 focus:outline-none focus:border-[#00F0FF] focus:ring-1 focus:ring-[#00F0FF]/40"
          />
        </div>
      </div>

      {/* Filter Bar */}
      <div className="rounded-xl bg-[#10131C]/38 backdrop-blur-md border border-white/15 p-3.5 flex flex-wrap items-center gap-3">
        <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-300 pr-2 border-r border-white/10">
          <Filter className="w-3.5 h-3.5 text-[#00F0FF]" />
          Filters
        </div>

        {/* Rarity Pills */}
        <div className="flex items-center gap-1.5">
          {(['all', 5, 4] as const).map((r) => {
            const active = rarityFilter === r;
            return (
              <button
                key={String(r)}
                onClick={() => setRarityFilter(r)}
                className={`px-3 py-1 rounded-md text-xs font-semibold flex items-center gap-1 transition-all cursor-pointer ${
                  active
                    ? r === 5
                      ? 'bg-amber-500/20 text-amber-300 border border-amber-400/60'
                      : r === 4
                      ? 'bg-[#A855F7]/20 text-purple-300 border border-[#A855F7]/60'
                      : 'bg-[#00F0FF]/15 text-[#00F0FF] border border-[#00F0FF]/50'
                    : 'bg-[#131722]/55 text-slate-300 border border-white/10 hover:text-white hover:bg-white/10'
                }`}
              >
                {r === 'all' ? (
                  'All'
                ) : (
                  <>
                    {r}
                    <Star className="w-3 h-3 fill-current" />
                  </>
                )}
              </button>
            );
          })}
        </div>

        <div className="h-4 w-px bg-slate-800 hidden sm:block" />

        {/* Element / Attribute Pills */}
        <div className="flex flex-wrap items-center gap-1.5">
          {elements.map((el) => {
            const active = elementFilter === el;
            return (
              <button
                key={el}
                onClick={() => setElementFilter(el)}
                className={`px-2.5 py-1 rounded-md text-xs font-medium transition-all cursor-pointer ${
                  active
                    ? 'bg-[#00F0FF]/20 text-[#00F0FF] border border-[#00F0FF]/60 shadow-[0_0_10px_rgba(0,240,255,0.18)]'
                    : 'bg-[#131722]/55 text-slate-300 border border-white/10 hover:text-white hover:bg-white/10'
                }`}
              >
                {el}
              </button>
            );
          })}
        </div>
      </div>

      {/* Roster Grid */}
      {loading ? (
        <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 xl:grid-cols-5 2xl:grid-cols-6 gap-4">
          {Array.from({ length: 12 }).map((_, i) => (
            <div
              key={i}
              className="aspect-[3/4] rounded-xl bg-[#131722]/50 backdrop-blur-md border border-white/10 animate-pulse"
            />
          ))}
        </div>
      ) : filtered.length === 0 ? (
        <div className="rounded-xl bg-[#10131C]/38 backdrop-blur-md border border-white/15 p-12 text-center text-slate-300">
          No characters match your current filter criteria.
        </div>
      ) : (
        <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 xl:grid-cols-5 2xl:grid-cols-6 gap-4">
          {filtered.map((char) => {
            const isFive = char.rarity >= 5;
            const elStyle =
              ELEMENT_COLORS[char.element] ||
              'text-slate-200 bg-slate-700/60 border-slate-500/40';
            const tierStyle =
              TIER_STYLES[char.tier] ||
              'bg-slate-700 text-slate-200 border-slate-500/50';

            return (
              <button
                key={char.id}
                onClick={() => onSelectCharacter(char)}
                className="group relative rounded-xl overflow-hidden bg-[#131722]/40 backdrop-blur-md border border-white/15 hover:border-[#00F0FF]/70 transition-all duration-200 hover:-translate-y-1 hover:shadow-[0_10px_28px_rgba(0,240,255,0.2)] text-left cursor-pointer flex flex-col"
              >
                {/* Rarity Gradient Backdrop */}
                <div
                  className={`relative aspect-[4/5] w-full overflow-hidden ${
                    isFive
                      ? 'bg-gradient-to-b from-amber-500/35 via-amber-900/20 to-[#131722]/60'
                      : 'bg-gradient-to-b from-[#A855F7]/35 via-purple-950/20 to-[#131722]/60'
                  }`}
                >
                  {char.avatar_url ? (
                    <img
                      src={char.avatar_url}
                      alt={char.name}
                      loading="lazy"
                      className="w-full h-full object-cover object-top group-hover:scale-105 transition-transform duration-300"
                    />
                  ) : (
                    <div className="w-full h-full flex items-center justify-center text-2xl font-bold text-slate-600">
                      {char.name.slice(0, 2)}
                    </div>
                  )}

                  {/* Top Overlay Pills */}
                  <div className="absolute inset-x-2 top-2 flex items-start justify-between gap-1">
                    {char.element ? (
                      <span
                        className={`text-[10px] font-semibold px-2 py-0.5 rounded-md border backdrop-blur-md ${elStyle}`}
                      >
                        {char.element}
                      </span>
                    ) : (
                      <span />
                    )}

                    <span
                      className={`text-[10px] font-extrabold px-2 py-0.5 rounded-md border backdrop-blur-md ${tierStyle}`}
                    >
                      {char.tier || 'T1'}
                    </span>
                  </div>

                  {/* Bottom Rarity Bar */}
                  <div
                    className={`absolute inset-x-0 bottom-0 h-1 ${
                      isFive
                        ? 'bg-gradient-to-r from-amber-400 via-yellow-300 to-amber-500'
                        : 'bg-gradient-to-r from-purple-400 via-fuchsia-400 to-purple-500'
                    }`}
                  />
                </div>

                {/* Name & Role Plate */}
                <div className="p-2.5 bg-[#0E1119]/45 backdrop-blur-md flex-1 flex flex-col justify-between">
                  <div className="font-semibold text-sm text-white group-hover:text-[#00F0FF] transition-colors truncate">
                    {char.name}
                  </div>
                  <div className="flex items-center justify-between text-[11px] text-slate-400 mt-1 gap-1">
                    <span className="truncate">{char.role || char.weapon_type || 'Combatant'}</span>
                    <span className={isFive ? 'text-amber-400 shrink-0' : 'text-purple-400 shrink-0'}>
                      {char.rarity}★
                    </span>
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
};
