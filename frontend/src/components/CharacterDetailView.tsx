import React from 'react';
import {
  ArrowLeft,
  Bot,
  Flame,
  Shield,
  Sparkles,
  Star,
  Sword,
  Target,
  Users,
  Zap,
} from 'lucide-react';
import { CharacterDetail, GameMeta } from '../types';

interface CharacterDetailViewProps {
  game: GameMeta;
  character: CharacterDetail;
  loading: boolean;
  onBack: () => void;
  onAskAboutCharacter: (question: string) => void;
  onSelectTeammateByName: (name: string) => void;
}

export const CharacterDetailView: React.FC<CharacterDetailViewProps> = ({
  game,
  character,
  loading,
  onBack,
  onAskAboutCharacter,
  onSelectTeammateByName,
}) => {
  if (loading) {
    return (
      <div className="space-y-4">
        <div className="h-64 rounded-2xl bg-[#10131C] border border-slate-800 animate-pulse" />
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="h-56 rounded-xl bg-[#10131C] border border-slate-800 animate-pulse" />
          <div className="h-56 rounded-xl bg-[#10131C] border border-slate-800 animate-pulse" />
        </div>
      </div>
    );
  }

  const isFive = character.rarity >= 5;
  const build = character.build || {};
  const bisWeapons = build.bis_weapons || [];
  const f2pWeapons = build.f2p_weapons || [];
  const gearSets = build.gear_sets || [];
  const planarSets = build.planar_sets || [];
  const mainStats = build.main_stats || {};
  const substats = build.substats || [];
  const endgameTargets =
    Object.keys(build.endgame_targets || {}).length > 0
      ? build.endgame_targets!
      : character.stats || {};
  const skillPriority = build.skill_priority || [];
  const teams = character.teams || [];

  return (
    <div className="space-y-5">
      {/* Top Action Bar */}
      <div className="flex items-center justify-between gap-3">
        <button
          onClick={onBack}
          className="inline-flex items-center gap-2 px-3 py-1.5 rounded-lg bg-[#10131C]/60 backdrop-blur-md border border-white/10 hover:border-[#00F0FF]/50 text-xs font-semibold text-slate-200 hover:text-white transition-colors cursor-pointer"
        >
          <ArrowLeft className="w-3.5 h-3.5 text-[#00F0FF]" />
          Back to {game.short_name} Roster
        </button>

        <button
          onClick={() =>
            onAskAboutCharacter(
              `Give me the optimal endgame build, weapons, and team rotation for ${character.name}.`
            )
          }
          className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-lg bg-[#00F0FF]/15 hover:bg-[#00F0FF]/25 border border-[#00F0FF]/40 text-xs font-semibold text-[#00F0FF] transition-all cursor-pointer"
        >
          <Bot className="w-3.5 h-3.5" />
          Ask AI Advisor about {character.name}
        </button>
      </div>

      {/* Hero Banner + Endgame Stat Benchmarks */}
      <div className="rounded-2xl overflow-hidden bg-[#10131C]/38 backdrop-blur-md border border-white/15 shadow-[0_8px_32px_rgba(0,0,0,0.4)] relative">
        <div
          className={`absolute inset-0 opacity-25 pointer-events-none ${
            isFive
              ? 'bg-gradient-to-r from-amber-500/20 via-transparent to-[#00F0FF]/15'
              : 'bg-gradient-to-r from-[#A855F7]/25 via-transparent to-[#00F0FF]/15'
          }`}
        />

        <div className="relative p-5 md:p-6 flex flex-col lg:flex-row gap-6 items-start lg:items-center">
          {/* Portrait */}
          <div
            className={`w-32 sm:w-40 aspect-[3/4] rounded-xl overflow-hidden shrink-0 border-2 shadow-2xl ${
              isFive
                ? 'border-amber-400/60 bg-gradient-to-b from-amber-500/30 to-[#131722]'
                : 'border-[#A855F7]/60 bg-gradient-to-b from-[#A855F7]/30 to-[#131722]'
            }`}
          >
            {character.avatar_url ? (
              <img
                src={character.avatar_url}
                alt={character.name}
                className="w-full h-full object-cover object-top"
              />
            ) : (
              <div className="w-full h-full flex items-center justify-center text-3xl font-bold text-slate-600">
                {character.name.slice(0, 2)}
              </div>
            )}
          </div>

          {/* Identity + Stat Benchmarks */}
          <div className="flex-1 min-w-0 space-y-4 w-full">
            <div className="flex flex-wrap items-center gap-2.5">
              <span className="text-xs font-extrabold px-2.5 py-1 rounded-md bg-rose-500/90 text-white shadow-[0_0_12px_rgba(244,63,94,0.4)]">
                {character.tier || 'T1'}
              </span>
              <span
                className={`inline-flex items-center gap-0.5 text-xs font-bold px-2.5 py-1 rounded-md border ${
                  isFive
                    ? 'bg-amber-500/15 text-amber-300 border-amber-400/40'
                    : 'bg-[#A855F7]/15 text-purple-300 border-[#A855F7]/40'
                }`}
              >
                {Array.from({ length: character.rarity }).map((_, i) => (
                  <Star key={i} className="w-3 h-3 fill-current" />
                ))}
              </span>
              {character.element && (
                <span className="text-xs font-semibold px-2.5 py-1 rounded-md bg-[#00F0FF]/15 text-[#00F0FF] border border-[#00F0FF]/35">
                  {character.element}
                </span>
              )}
              {character.weapon_type && (
                <span className="text-xs font-semibold px-2.5 py-1 rounded-md bg-slate-800 text-slate-200 border border-slate-700">
                  {character.weapon_type}
                </span>
              )}
              {character.role && (
                <span className="text-xs font-semibold px-2.5 py-1 rounded-md bg-[#A855F7]/15 text-purple-200 border border-[#A855F7]/35">
                  {character.role}
                </span>
              )}
            </div>

            <div>
              <h1 className="text-3xl font-extrabold tracking-tight text-white">
                {character.name}
              </h1>
              <p className="text-xs text-slate-400 mt-1">
                {game.name} · GameSense AI Verified Endgame Build & Synergy Guide
              </p>
            </div>

            {/* Endgame Stat Benchmarks Grid */}
            <div>
              <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400 mb-2">
                <Target className="w-3.5 h-3.5 text-[#00F0FF]" />
                Endgame Stat Benchmarks
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-4 gap-2.5">
                {Object.entries(endgameTargets).slice(0, 8).map(([stat, val]) => (
                  <div
                    key={stat}
                    className="rounded-lg bg-[#0B0D13]/40 backdrop-blur-md border border-white/15 px-3 py-2"
                  >
                    <div className="text-[10px] uppercase tracking-wider text-slate-400 truncate">
                      {stat}
                    </div>
                    <div className="text-sm font-bold text-[#00F0FF] font-mono mt-0.5 truncate">
                      {String(val)}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Two-Column Weapons & Gear/Substats */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
        {/* Best Weapons Card */}
        <div className="rounded-xl bg-[#10131C]/38 backdrop-blur-md border border-white/15 p-5 space-y-4">
          <div className="flex items-center justify-between border-b border-white/10 pb-3">
            <h2 className="text-base font-bold text-white flex items-center gap-2">
              <Sword className="w-4 h-4 text-[#00F0FF]" />
              Best {game.weapon_label}s
            </h2>
            <span className="text-[11px] text-slate-400">BiS vs F2P</span>
          </div>

          <div className="space-y-3">
            <div>
              <div className="text-[11px] font-semibold uppercase tracking-wider text-amber-300 mb-2">
                Best-in-Slot / Signature Options
              </div>
              <div className="space-y-2">
                {bisWeapons.length === 0 ? (
                  <div className="text-xs text-slate-500">No BiS weapons recorded.</div>
                ) : (
                  bisWeapons.map((w, idx) => (
                    <div
                      key={`${w.name}-${idx}`}
                      className="rounded-lg bg-[#131722]/40 backdrop-blur-md border border-amber-500/25 px-3 py-2 flex items-center justify-between gap-3"
                    >
                      <div className="flex items-center gap-3 min-w-0">
                        <div className="w-11 h-11 rounded-lg bg-[#0B0D13]/70 border border-amber-400/35 flex items-center justify-center overflow-hidden shrink-0">
                          {w.icon_url ? (
                            <img
                              src={w.icon_url}
                              alt={w.name}
                              loading="lazy"
                              className="w-full h-full object-contain p-0.5"
                            />
                          ) : (
                            <Sword className="w-5 h-5 text-amber-300/80" />
                          )}
                        </div>
                        <div className="min-w-0">
                          <div className="text-sm font-semibold text-white truncate">
                            {idx + 1}. {w.name}
                          </div>
                          {w.note && (
                            <div className="text-[11px] text-slate-300 truncate mt-0.5">
                              {w.note}
                            </div>
                          )}
                        </div>
                      </div>
                      <span className="text-[10px] font-bold px-2 py-0.5 rounded bg-amber-500/15 text-amber-300 border border-amber-400/30 shrink-0">
                        {w.tier || 'BiS'}
                      </span>
                    </div>
                  ))
                )}
              </div>
            </div>

            <div>
              <div className="text-[11px] font-semibold uppercase tracking-wider text-[#00F0FF] mb-2">
                F2P / Accessible Alternatives
              </div>
              <div className="space-y-2">
                {f2pWeapons.length === 0 ? (
                  <div className="text-xs text-slate-500">
                    Use highest CRIT / ATK 4★ {game.weapon_label} available.
                  </div>
                ) : (
                  f2pWeapons.map((w, idx) => (
                    <div
                      key={`${w.name}-${idx}`}
                      className="rounded-lg bg-[#131722]/40 backdrop-blur-md border border-white/15 px-3 py-2 flex items-center justify-between gap-3"
                    >
                      <div className="flex items-center gap-3 min-w-0">
                        <div className="w-11 h-11 rounded-lg bg-[#0B0D13]/70 border border-[#00F0FF]/30 flex items-center justify-center overflow-hidden shrink-0">
                          {w.icon_url ? (
                            <img
                              src={w.icon_url}
                              alt={w.name}
                              loading="lazy"
                              className="w-full h-full object-contain p-0.5"
                            />
                          ) : (
                            <Sword className="w-5 h-5 text-[#00F0FF]/80" />
                          )}
                        </div>
                        <div className="min-w-0">
                          <div className="text-sm font-semibold text-slate-100 truncate">
                            {w.name}
                          </div>
                          {w.note && (
                            <div className="text-[11px] text-slate-300 truncate mt-0.5">
                              {w.note}
                            </div>
                          )}
                        </div>
                      </div>
                      <span className="text-[10px] font-bold px-2 py-0.5 rounded bg-[#00F0FF]/10 text-[#00F0FF] border border-[#00F0FF]/30 shrink-0">
                        {w.tier || 'F2P'}
                      </span>
                    </div>
                  ))
                )}
              </div>
            </div>
          </div>
        </div>

        {/* Gear Sets & Main/Substats Card */}
        <div className="rounded-xl bg-[#10131C]/38 backdrop-blur-md border border-white/15 p-5 space-y-4">
          <div className="flex items-center justify-between border-b border-white/10 pb-3">
            <h2 className="text-base font-bold text-white flex items-center gap-2">
              <Shield className="w-4 h-4 text-[#A855F7]" />
              {game.gear_label} & Stats
            </h2>
            <span className="text-[11px] text-slate-400">Optimal Loadout</span>
          </div>

          {/* Gear Sets */}
          <div className="space-y-2">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-purple-300">
              Recommended Sets
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              {gearSets.map((g, i) => (
                <div
                  key={`${g.name}-${i}`}
                  className="rounded-lg bg-[#131722]/40 backdrop-blur-md border border-[#A855F7]/30 px-3 py-2 flex items-center gap-2.5"
                >
                  <div className="w-9 h-9 rounded-lg bg-[#0B0D13]/70 border border-[#A855F7]/35 flex items-center justify-center overflow-hidden shrink-0">
                    {g.icon_url ? (
                      <img
                        src={g.icon_url}
                        alt={g.name}
                        loading="lazy"
                        className="w-full h-full object-contain p-0.5"
                      />
                    ) : (
                      <Shield className="w-4 h-4 text-purple-300/80" />
                    )}
                  </div>
                  <div className="min-w-0">
                    <div className="text-xs font-bold text-white truncate">{g.name}</div>
                    <div className="text-[11px] text-slate-300 mt-0.5">
                      {g.pieces || 'Optimal Set'}
                    </div>
                  </div>
                </div>
              ))}
              {planarSets.map((p, i) => (
                <div
                  key={`${p.name}-${i}`}
                  className="rounded-lg bg-[#131722]/40 backdrop-blur-md border border-[#00F0FF]/30 px-3 py-2 flex items-center gap-2.5"
                >
                  <div className="w-9 h-9 rounded-lg bg-[#0B0D13]/70 border border-[#00F0FF]/35 flex items-center justify-center overflow-hidden shrink-0">
                    {p.icon_url ? (
                      <img
                        src={p.icon_url}
                        alt={p.name}
                        loading="lazy"
                        className="w-full h-full object-contain p-0.5"
                      />
                    ) : (
                      <Sparkles className="w-4 h-4 text-[#00F0FF]/80" />
                    )}
                  </div>
                  <div className="min-w-0">
                    <div className="text-xs font-bold text-[#00F0FF] truncate">{p.name}</div>
                    <div className="text-[11px] text-slate-300 mt-0.5">
                      {p.pieces || '2-Pc Planar'}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Main Stats */}
          {Object.keys(mainStats).length > 0 && (
            <div className="space-y-2">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                Main Stat Priority
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                {Object.entries(mainStats).map(([slot, stat]) => (
                  <div
                    key={slot}
                    className="rounded-lg bg-[#0B0D13]/40 backdrop-blur-md border border-white/15 px-3 py-2"
                  >
                    <div className="text-[10px] uppercase tracking-wider text-slate-500">
                      {slot}
                    </div>
                    <div className="text-xs font-semibold text-slate-100 mt-0.5">
                      {stat}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Substats */}
          {substats.length > 0 && (
            <div className="space-y-2">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                Substat Priority
              </div>
              <div className="flex flex-wrap items-center gap-1.5">
                {substats.map((sub, i) => (
                  <React.Fragment key={`${sub}-${i}`}>
                    <span className="text-xs font-semibold px-2.5 py-1 rounded-md bg-[#131722] border border-slate-700 text-[#00F0FF]">
                      {sub}
                    </span>
                    {i < substats.length - 1 && (
                      <span className="text-slate-500 text-xs font-bold">&gt;</span>
                    )}
                  </React.Fragment>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Skill Upgrade Priority + Combat Rotation */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
        {/* Skill Priority */}
        <div className="rounded-xl bg-[#10131C]/38 backdrop-blur-md border border-white/15 p-5 space-y-3">
          <h2 className="text-base font-bold text-white flex items-center gap-2 border-b border-white/10 pb-3">
            <Zap className="w-4 h-4 text-[#00F0FF]" />
            Skill Upgrade Priority
          </h2>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
            {skillPriority.map((sp, i) => (
              <div
                key={`${sp.skill}-${i}`}
                className="rounded-lg bg-[#131722]/40 backdrop-blur-md border border-white/15 px-3.5 py-2.5 flex items-center justify-between gap-2"
              >
                <span className="text-sm font-semibold text-slate-100 truncate">
                  {sp.skill}
                </span>
                <span
                  className={`text-[10px] font-extrabold px-2 py-0.5 rounded shrink-0 ${
                    i === 0
                      ? 'bg-[#00F0FF]/20 text-[#00F0FF] border border-[#00F0FF]/40'
                      : i === 1
                      ? 'bg-[#A855F7]/20 text-purple-300 border border-[#A855F7]/40'
                      : 'bg-slate-800 text-slate-300'
                  }`}
                >
                  {sp.priority}
                </span>
              </div>
            ))}
          </div>
        </div>

        {/* Combat Rotation */}
        <div className="rounded-xl bg-[#10131C]/38 backdrop-blur-md border border-white/15 p-5 space-y-3">
          <h2 className="text-base font-bold text-white flex items-center gap-2 border-b border-white/10 pb-3">
            <Flame className="w-4 h-4 text-orange-400" />
            Combat Rotation & Playstyle
          </h2>
          <div className="rounded-lg bg-[#0B0D13]/40 backdrop-blur-md border border-white/15 p-4 text-sm leading-relaxed text-slate-200">
            {build.rotation ||
              `Lead with team buffs, build ${character.name}'s core resource gauge, unleash primary burst window, and cycle supports to maintain uptime.`}
          </div>
        </div>
      </div>

      {/* Recommended Sequences / Eidolons / Constellations / Mindscapes */}
      {(build.dupe_recommendations?.length || build.dupes?.length) ? (
        <div className="rounded-xl bg-[#10131C]/38 backdrop-blur-md border border-white/15 p-5 space-y-4">
          <div className="flex items-center justify-between border-b border-white/10 pb-3">
            <h2 className="text-base font-bold text-white flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-[#00F0FF]" />
              Recommended{' '}
              {game.id === 'wuwa'
                ? 'Sequences (Resonance Chain)'
                : game.id === 'hsr'
                ? 'Eidolons'
                : game.id === 'zzz'
                ? 'Mindscapes'
                : 'Constellations'}
            </h2>
            <span className="text-[11px] text-slate-400">Meta Pull Stopping Points</span>
          </div>

          {build.dupe_recommendations && build.dupe_recommendations.length > 0 && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              {build.dupe_recommendations.map((rec, idx) => (
                <div
                  key={`${rec.node}-${idx}`}
                  className="rounded-lg bg-gradient-to-br from-[#00F0FF]/12 via-[#131722]/60 to-[#A855F7]/12 border border-[#00F0FF]/35 p-3.5 space-y-1.5"
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="text-sm font-bold text-white flex items-center gap-2">
                      <span className="px-2 py-0.5 rounded bg-[#00F0FF]/20 text-[#00F0FF] font-mono text-xs border border-[#00F0FF]/40">
                        {rec.node}
                      </span>
                      <span className="truncate">{rec.name}</span>
                    </div>
                    <span className="text-[10px] font-bold px-2 py-0.5 rounded-full bg-[#A855F7]/20 text-purple-200 border border-[#A855F7]/40 shrink-0">
                      {rec.priority}
                    </span>
                  </div>
                  <p className="text-xs text-slate-200 leading-relaxed">{rec.reason}</p>
                </div>
              ))}
            </div>
          )}

          {build.dupes && build.dupes.length > 0 && (
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5 pt-1">
              {build.dupes.map((d, idx) => (
                <div
                  key={`${d.node}-${idx}`}
                  className="rounded-lg bg-[#0B0D13]/45 border border-white/10 p-2.5 space-y-1"
                >
                  <div className="flex items-center gap-1.5 text-xs font-semibold text-white">
                    <span className="text-[#00F0FF] font-mono">{d.node}</span>
                    <span className="truncate">{d.name}</span>
                  </div>
                  {d.effect && (
                    <p className="text-[11px] text-slate-300 leading-snug line-clamp-3">{d.effect}</p>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      ) : null}

      {/* Best Team Compositions */}
      <div className="rounded-xl bg-[#10131C]/38 backdrop-blur-md border border-white/15 p-5 space-y-4">
        <div className="flex items-center justify-between border-b border-white/10 pb-3">
          <h2 className="text-base font-bold text-white flex items-center gap-2">
            <Users className="w-4 h-4 text-[#00F0FF]" />
            Best Team Compositions ({game.name} Only)
          </h2>
          <span className="text-[11px] text-slate-400 flex items-center gap-1">
            <Sparkles className="w-3 h-3 text-[#A855F7]" />
            Click any teammate to view guide
          </span>
        </div>

        {teams.length === 0 ? (
          <div className="text-xs text-slate-400">
            Pair {character.name} with matching {game.short_name} supports and sustain units.
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
            {teams.map((team, idx) => (
              <div
                key={`${team.name}-${idx}`}
                className="rounded-xl bg-[#131722]/40 backdrop-blur-md border border-white/15 p-4 space-y-2.5"
              >
                <div className="flex items-center justify-between">
                  <div className="text-sm font-bold text-white">{team.name}</div>
                  {team.role_notes && (
                    <span className="text-[10px] text-slate-400">{team.role_notes}</span>
                  )}
                </div>
                <div className="flex flex-wrap gap-2">
                  {team.members.map((mem, mIdx) => {
                    const isSelf = mem.toLowerCase() === character.name.toLowerCase();
                    return (
                      <button
                        key={`${mem}-${mIdx}`}
                        onClick={() => !isSelf && onSelectTeammateByName(mem)}
                        className={`px-3 py-1.5 rounded-lg text-xs font-semibold border transition-all ${
                          isSelf
                            ? 'bg-[#00F0FF]/15 text-[#00F0FF] border-[#00F0FF]/45 cursor-default'
                            : 'bg-[#0B0D13] text-slate-200 border-slate-700 hover:border-[#A855F7] hover:text-purple-200 cursor-pointer'
                        }`}
                      >
                        {mem}
                      </button>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
