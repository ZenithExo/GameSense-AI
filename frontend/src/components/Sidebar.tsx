import React from 'react';
import { Layers, Sparkles, Users, Zap } from 'lucide-react';
import { GameId, GameMeta, ViewMode } from '../types';

interface SidebarProps {
  games: GameMeta[];
  activeGameId: GameId;
  hoveredGameId: GameId | null;
  activeView: ViewMode;
  characterCount: number;
  onSelectGame: (gameId: GameId) => void;
  onHoverGame: (gameId: GameId | null) => void;
  onSelectView: (view: ViewMode) => void;
}

const GAME_BADGES: Record<GameId, { tag: string; gradient: string }> = {
  wuwa: { tag: 'WW', gradient: 'from-[#00F0FF] to-cyan-500' },
  zzz: { tag: 'ZZZ', gradient: 'from-yellow-400 to-amber-500' },
  hsr: { tag: 'HSR', gradient: 'from-[#A855F7] to-fuchsia-500' },
  gi: { tag: 'GI', gradient: 'from-sky-400 to-indigo-500' },
};

export const Sidebar: React.FC<SidebarProps> = ({
  games,
  activeGameId,
  hoveredGameId,
  activeView,
  characterCount,
  onSelectGame,
  onHoverGame,
  onSelectView,
}) => {
  return (
    <aside className="w-64 shrink-0 border-r border-white/15 bg-[#0E1119]/38 backdrop-blur-md flex flex-col justify-between select-none shadow-[4px_0_32px_rgba(0,0,0,0.3)]">
      <div>
        {/* Brand Header */}
        <div className="px-5 py-5 border-b border-white/10 flex items-center gap-3">
          <div className="w-9 h-9 rounded-lg bg-gradient-to-br from-[#00F0FF] to-[#A855F7] flex items-center justify-center shadow-[0_0_16px_rgba(0,240,255,0.35)]">
            <Zap className="w-5 h-5 text-[#0B0D13] fill-[#0B0D13]" />
          </div>
          <div>
            <div className="font-bold tracking-tight text-white text-base leading-none flex items-center gap-1.5">
              GameSense<span className="text-[#00F0FF]"> AI</span>
            </div>
            <div className="text-[11px] text-slate-400 mt-1 tracking-wide">
              GameSense.gg
            </div>
          </div>
        </div>

        {/* 4-Game Isolated Switcher */}
        <div className="px-3 pt-4 pb-3 border-b border-white/10">
          <div className="px-2 pb-2 text-[10px] font-semibold uppercase tracking-widest text-slate-400">
            Active Game
          </div>
          <div className="space-y-1">
            {games.map((game) => {
              const isActive = game.id === activeGameId;
              const isHovered = game.id === hoveredGameId;
              const badge = GAME_BADGES[game.id];
              return (
                <button
                  key={game.id}
                  onClick={() => onSelectGame(game.id)}
                  onMouseEnter={() => onHoverGame(game.id)}
                  onMouseLeave={() => onHoverGame(null)}
                  onFocus={() => onHoverGame(game.id)}
                  onBlur={() => onHoverGame(null)}
                  className={`w-full flex items-center justify-between px-2.5 py-2 rounded-lg text-left transition-all cursor-pointer backdrop-blur-md ${
                    isActive
                      ? 'bg-[#151B28]/70 text-white border border-[#00F0FF]/45 shadow-[0_0_18px_rgba(0,240,255,0.18)]'
                      : isHovered
                      ? 'bg-white/10 text-white border border-white/25'
                      : 'text-slate-300 hover:text-white hover:bg-white/5 border border-transparent'
                  }`}
                >
                  <div className="flex items-center gap-2.5 min-w-0">
                    <span
                      className={`w-7 h-7 rounded-md bg-gradient-to-br ${badge.gradient} text-[#0B0D13] font-extrabold text-[10px] flex items-center justify-center shrink-0`}
                    >
                      {badge.tag}
                    </span>
                    <span className="text-xs font-semibold truncate">
                      {game.name}
                    </span>
                  </div>
                  <span
                    className={`text-[10px] px-1.5 py-0.5 rounded font-mono ${
                      isActive
                        ? 'bg-[#00F0FF]/15 text-[#00F0FF]'
                        : 'bg-slate-800/80 text-slate-500'
                    }`}
                  >
                    {game.character_count}
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        {/* Prydwen Sections */}
        <div className="px-3 pt-4 space-y-1">
          <div className="px-2 pb-2 text-[10px] font-semibold uppercase tracking-widest text-slate-500">
            Database & Tools
          </div>

          <button
            onClick={() => onSelectView('characters')}
            className={`w-full flex items-center justify-between px-3 py-2.5 rounded-lg text-sm font-medium transition-all cursor-pointer ${
              activeView === 'characters' || activeView === 'detail'
                ? 'bg-[#00F0FF]/10 text-[#00F0FF] border border-[#00F0FF]/35'
                : 'text-slate-300 hover:bg-slate-800/50 border border-transparent'
            }`}
          >
            <span className="flex items-center gap-2.5">
              <Users className="w-4 h-4" />
              Characters
            </span>
            <span className="text-xs font-mono px-2 py-0.5 rounded-full bg-[#131722] border border-slate-700/80 text-slate-300">
              {characterCount}
            </span>
          </button>

          <button
            onClick={() => onSelectView('tierlist')}
            className={`w-full flex items-center justify-between px-3 py-2.5 rounded-lg text-sm font-medium transition-all cursor-pointer ${
              activeView === 'tierlist'
                ? 'bg-[#A855F7]/15 text-[#D8B4FE] border border-[#A855F7]/40'
                : 'text-slate-300 hover:bg-slate-800/50 border border-transparent'
            }`}
          >
            <span className="flex items-center gap-2.5">
              <Layers className="w-4 h-4" />
              Tier List
            </span>
            <span className="text-[10px] uppercase tracking-wider px-1.5 py-0.5 rounded bg-[#A855F7]/20 text-[#D8B4FE]">
              Meta
            </span>
          </button>
        </div>
      </div>

      {/* Footer Info */}
      <div className="p-4 border-t border-white/10">
        <div className="rounded-lg bg-[#131722]/38 backdrop-blur-md border border-white/15 p-3 text-xs text-slate-200 space-y-1">
          <div className="flex items-center gap-1.5 text-slate-200 font-semibold">
            <Sparkles className="w-3.5 h-3.5 text-[#00F0FF]" />
            Game Isolation Active
          </div>
          <p className="text-[11px] leading-relaxed text-slate-400">
            Weapons, gear sets, and teams are strictly scoped per game.
          </p>
        </div>
      </div>
    </aside>
  );
};
