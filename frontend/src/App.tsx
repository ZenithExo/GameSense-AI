import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Bot, Menu, Sparkles, X } from 'lucide-react';
import { AssistantDrawer, ChatMessage } from './components/AssistantDrawer';
import { CharacterDetailView } from './components/CharacterDetailView';
import { CharactersGrid } from './components/CharactersGrid';
import { Sidebar } from './components/Sidebar';
import { TierListView } from './components/TierListView';
import {
  CharacterDetail,
  CharacterSummary,
  GameId,
  GameMeta,
  ScanResponse,
  ViewMode,
} from './types';

const FALLBACK_GAMES: GameMeta[] = [
  {
    id: 'wuwa',
    name: 'Wuthering Waves',
    short_name: 'WuWa',
    accent_color: '#00F0FF',
    weapon_label: 'Weapon',
    gear_label: 'Echo Sets',
    element_label: 'Attribute',
    description: 'Resonator database, Tower of Adversity tier list, Echo builds, and rotation guides.',
    character_count: 0,
  },
  {
    id: 'zzz',
    name: 'Zenless Zone Zero',
    short_name: 'ZZZ',
    accent_color: '#FFE600',
    weapon_label: 'W-Engine',
    gear_label: 'Drive Discs',
    element_label: 'Attribute',
    description: 'Agent database, Shiyu Defense & Deadly Assault tier list, W-Engine & Drive Disc builds.',
    character_count: 0,
  },
  {
    id: 'hsr',
    name: 'Honkai: Star Rail',
    short_name: 'HSR',
    accent_color: '#A855F7',
    weapon_label: 'Light Cone',
    gear_label: 'Relics & Ornaments',
    element_label: 'Element',
    description: 'Trailblazer character wiki, Memory of Chaos / Pure Fiction / Apocalyptic Shadow builds.',
    character_count: 0,
  },
  {
    id: 'gi',
    name: 'Genshin Impact',
    short_name: 'Genshin',
    accent_color: '#38BDF8',
    weapon_label: 'Weapon',
    gear_label: 'Artifacts',
    element_label: 'Element',
    description: 'Complete Teyvat roster, Spiral Abyss & Imaginarium Theater builds, and team synergies.',
    character_count: 0,
  },
];

const GAME_BACKGROUNDS: Record<GameId, string> = {
  wuwa: '/backgrounds/wuwa.jpg',
  zzz: '/backgrounds/zzz.jpg',
  hsr: '/backgrounds/hsr.jpg',
  gi: '/backgrounds/gi.jpg',
};

const GAME_IDS: GameId[] = ['wuwa', 'zzz', 'hsr', 'gi'];

export function App() {
  const [games, setGames] = useState<GameMeta[]>(FALLBACK_GAMES);
  const [activeGameId, setActiveGameId] = useState<GameId>('wuwa');
  const [hoveredGameId, setHoveredGameId] = useState<GameId | null>(null);
  const [activeView, setActiveView] = useState<ViewMode>('characters');
  const [lastListView, setLastListView] = useState<'characters' | 'tierlist'>('characters');

  const [roster, setRoster] = useState<CharacterSummary[]>([]);
  const [rosterLoading, setRosterLoading] = useState<boolean>(true);

  const [selectedCharacter, setSelectedCharacter] = useState<CharacterDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState<boolean>(false);

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [chatLoading, setChatLoading] = useState<boolean>(false);
  const [lastScanContext, setLastScanContext] = useState<{
    char_id: string;
    game_id: GameId;
    ocr_info: ScanResponse['ocr_info'];
  } | null>(null);

  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [assistantOpen, setAssistantOpen] = useState(false);

  const scanFileInputRef = useRef<HTMLInputElement | null>(null);
  const streamAbortRef = useRef<AbortController | null>(null);

  const activeGame = useMemo(
    () => games.find((g) => g.id === activeGameId) || FALLBACK_GAMES[0],
    [games, activeGameId]
  );

  const displayBgGameId = hoveredGameId ?? activeGameId;

  // Fetch games metadata
  useEffect(() => {
    fetch('/api/games')
      .then((r) => r.json())
      .then((data) => {
        if (Array.isArray(data.games) && data.games.length > 0) {
          setGames(data.games);
        }
      })
      .catch(() => {});
  }, []);

  // Fetch strictly isolated roster for active game
  useEffect(() => {
    let cancelled = false;
    setRosterLoading(true);
    fetch(`/api/characters?game_id=${activeGameId}`)
      .then((r) => r.json())
      .then((data) => {
        if (!cancelled) {
          setRoster(Array.isArray(data.characters) ? data.characters : []);
        }
      })
      .catch(() => {
        if (!cancelled) setRoster([]);
      })
      .finally(() => {
        if (!cancelled) setRosterLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeGameId]);

  const openCharacterDetail = useCallback(
    async (char: CharacterSummary | CharacterDetail) => {
      if (char.game_id !== activeGameId) {
        setActiveGameId(char.game_id);
      }
      setActiveView('detail');
      setDetailLoading(true);
      try {
        const resp = await fetch(`/api/characters/${encodeURIComponent(char.id)}`);
        if (resp.ok) {
          const data = await resp.json();
          if (data.character) {
            setSelectedCharacter(data.character);
            return;
          }
        }
      } catch {
        // Fallback below
      } finally {
        setDetailLoading(false);
      }
      if ('build' in char) {
        setSelectedCharacter(char);
      }
    },
    [activeGameId]
  );

  const handleSelectGame = (gid: GameId) => {
    setActiveGameId(gid);
    setSelectedCharacter(null);
    if (activeView === 'detail') {
      setActiveView(lastListView);
    }
    setMobileSidebarOpen(false);
  };

  const handleSelectView = (view: ViewMode) => {
    if (view === 'characters' || view === 'tierlist') {
      setLastListView(view);
      setSelectedCharacter(null);
    }
    setActiveView(view);
    setMobileSidebarOpen(false);
  };

  const handleScanComplete = (res: ScanResponse, userPrompt?: string, userPreviewUrl?: string) => {
    if (res.matched_character) {
      setLastScanContext({
        char_id: res.matched_character.id,
        game_id: res.detected_game,
        ocr_info: res.ocr_info,
      });
      const advice =
        res.upgrade_advice ||
        `### Scan Match: ${res.matched_character.name} (${res.confidence.toFixed(1)}%)\nDetected **${res.matched_character.name}** in **${res.detected_game.toUpperCase()}**. Click **Open ${res.matched_character.name}** to inspect their full wiki guide.`;
      setMessages((prev) => [
        ...prev,
        ...(userPrompt || userPreviewUrl
          ? [
              {
                id: `${Date.now()}-scan-u`,
                role: 'user' as const,
                text: userPrompt || 'Analyze this character / build screenshot',
                imageUrl: userPreviewUrl,
              },
            ]
          : []),
        {
          id: `${Date.now()}-scan`,
          role: 'assistant' as const,
          text: advice,
          character: res.matched_character,
          source: 'structured' as const,
        },
      ]);
    }
  };

  const handleStopGenerating = () => {
    if (streamAbortRef.current) {
      streamAbortRef.current.abort();
      streamAbortRef.current = null;
    }
    setChatLoading(false);
  };

  const handleClearChat = () => {
    handleStopGenerating();
    setMessages([]);
    setLastScanContext(null);
  };

  const handleSendQuestion = async (
    question: string,
    opts?: {
      apiKey?: string | null;
      imageDataUrl?: string | null;
      imageUrl?: string | null;
      scanOverride?: { char_id: string; game_id: GameId; ocr_info: ScanResponse['ocr_info'] } | null;
      skipUserMessage?: boolean;
    }
  ) => {
    const cleanQ = question.trim();
    if (!cleanQ) return;

    const historySnapshot = messages.slice(-12).map((m) => ({
      role: m.role,
      text: m.text,
      char_id: m.character?.id ?? null,
    }));

    const activeScanCtx = opts?.scanOverride !== undefined ? opts.scanOverride : lastScanContext;
    const assistantMsgId = `${Date.now()}-a`;

    setMessages((prev) => [
      ...prev,
      ...(opts?.skipUserMessage
        ? []
        : [
            {
              id: `${Date.now()}-u`,
              role: 'user' as const,
              text: cleanQ,
              imageUrl: opts?.imageUrl ?? undefined,
            },
          ]),
      {
        id: assistantMsgId,
        role: 'assistant' as const,
        text: '',
        character: null,
        source: 'structured' as const,
      },
    ]);
    setChatLoading(true);
    setAssistantOpen(true);

    if (streamAbortRef.current) {
      streamAbortRef.current.abort();
    }
    const ctrl = new AbortController();
    streamAbortRef.current = ctrl;

    try {
      const resp = await fetch('/api/assistant/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: ctrl.signal,
        body: JSON.stringify({
          question: cleanQ,
          history: historySnapshot,
          char_id: selectedCharacter?.id ?? null,
          game_id: activeGameId,
          scan_context: activeScanCtx,
          image_data_url: opts?.imageDataUrl ?? null,
          api_key: opts?.apiKey ?? null,
        }),
      });

      if (!resp.ok || !resp.body) {
        throw new Error('Stream unavailable');
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let sseBuffer = '';

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        sseBuffer += decoder.decode(value, { stream: true });
        const events = sseBuffer.split('\n\n');
        sseBuffer = events.pop() || '';
        for (const ev of events) {
          const line = ev
            .split('\n')
            .find((l) => l.startsWith('data: '));
          if (!line) continue;
          try {
            const payload = JSON.parse(line.slice(6));
            if (payload.type === 'meta') {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId
                    ? {
                        ...m,
                        character: payload.character ?? null,
                        source: payload.source ?? 'structured',
                        nlpAnalysis: payload.nlp_analysis ?? null,
                      }
                    : m
                )
              );
            } else if (payload.type === 'delta' && payload.text) {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantMsgId ? { ...m, text: m.text + payload.text } : m
                )
              );
            }
          } catch {
            // Skip malformed SSE line
          }
        }
      }
    } catch (err) {
      const isAbort = err instanceof DOMException && err.name === 'AbortError';
      if (!isAbort) {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantMsgId && !m.text
              ? {
                  ...m,
                  text: 'Failed to reach GameSense AI backend. Please verify the API server is running.',
                }
              : m
          )
        );
      }
    } finally {
      if (streamAbortRef.current === ctrl) {
        streamAbortRef.current = null;
      }
      setChatLoading(false);
    }
  };

  const handleRegenerateLast = (apiKey?: string | null) => {
    if (chatLoading || messages.length === 0) return;
    const lastUserIdx = [...messages].reverse().findIndex((m) => m.role === 'user');
    if (lastUserIdx === -1) return;
    const actualUserIdx = messages.length - 1 - lastUserIdx;
    const lastUserMsg = messages[actualUserIdx];
    setMessages((prev) => prev.slice(0, actualUserIdx + 1));
    void handleSendQuestion(lastUserMsg.text, {
      apiKey,
      skipUserMessage: true,
    });
  };

  const handleSelectTeammateByName = (name: string) => {
    const target = roster.find(
      (c) => c.name.toLowerCase() === name.toLowerCase()
    );
    if (target) {
      void openCharacterDetail(target);
    }
  };

  return (
    <div className="relative h-screen w-screen overflow-hidden bg-[#0B0D13] text-slate-100 flex flex-col lg:flex-row">
      {/* Dynamic Game Splash Art Background Layer (active or hovered game) */}
      <div className="pointer-events-none absolute inset-0 z-0 overflow-hidden">
        {GAME_IDS.map((gid) => {
          const isVisible = gid === displayBgGameId;
          return (
            <img
              key={gid}
              src={GAME_BACKGROUNDS[gid]}
              alt=""
              aria-hidden="true"
              className={`absolute inset-0 w-full h-full object-cover object-center transition-all duration-700 ease-out ${
                isVisible ? 'opacity-90 scale-100' : 'opacity-0 scale-105'
              }`}
            />
          );
        })}
        <div className="absolute inset-0 bg-gradient-to-br from-[#0B0D13]/45 via-[#0B0D13]/20 to-[#0B0D13]/50" />
        <div className="absolute inset-0 cyber-grid-bg opacity-35" />
      </div>

      {/* Mobile Header */}
      <header className="relative z-10 lg:hidden px-4 py-3 border-b border-slate-800 bg-[#0E1119]/90 backdrop-blur-md flex items-center justify-between">
        <button
          onClick={() => setMobileSidebarOpen(true)}
          className="p-2 rounded-lg bg-[#131722] border border-slate-800 text-slate-200"
        >
          <Menu className="w-4 h-4" />
        </button>
        <div className="font-bold text-sm tracking-tight flex items-center gap-1.5">
          <Sparkles className="w-4 h-4 text-[#00F0FF]" />
          GameSense<span className="text-[#00F0FF]"> AI</span>
          <span className="text-xs text-slate-400 font-normal">· {activeGame.short_name}</span>
        </div>
        <button
          onClick={() => setAssistantOpen((v) => !v)}
          className="p-2 rounded-lg bg-[#00F0FF]/15 border border-[#00F0FF]/40 text-[#00F0FF]"
        >
          <Bot className="w-4 h-4" />
        </button>
      </header>

      {/* Desktop Left Sidebar */}
      <div className="relative z-10 hidden lg:flex h-full">
        <Sidebar
          games={games}
          activeGameId={activeGameId}
          hoveredGameId={hoveredGameId}
          activeView={activeView}
          characterCount={roster.length}
          onSelectGame={handleSelectGame}
          onHoverGame={setHoveredGameId}
          onSelectView={handleSelectView}
        />
      </div>

      {/* Mobile Left Sidebar Overlay */}
      {mobileSidebarOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div className="relative z-10 h-full">
            <Sidebar
              games={games}
              activeGameId={activeGameId}
              hoveredGameId={hoveredGameId}
              activeView={activeView}
              characterCount={roster.length}
              onSelectGame={handleSelectGame}
              onHoverGame={setHoveredGameId}
              onSelectView={handleSelectView}
            />
            <button
              onClick={() => setMobileSidebarOpen(false)}
              className="absolute top-3 right-3 p-1.5 rounded-lg bg-slate-800 text-slate-200"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
          <div
            className="flex-1 bg-black/70"
            onClick={() => setMobileSidebarOpen(false)}
          />
        </div>
      )}

      {/* Main Content Area */}
      <main className="relative z-10 flex-1 h-full overflow-y-auto p-4 md:p-6 pb-24">
        <div className="max-w-7xl mx-auto">
          {activeView === 'characters' && (
            <CharactersGrid
              game={activeGame}
              characters={roster}
              loading={rosterLoading}
              onSelectCharacter={(c) => void openCharacterDetail(c)}
            />
          )}

          {activeView === 'tierlist' && (
            <TierListView
              game={activeGame}
              characters={roster}
              loading={rosterLoading}
              onSelectCharacter={(c) => void openCharacterDetail(c)}
            />
          )}

          {activeView === 'detail' && selectedCharacter && (
            <CharacterDetailView
              game={activeGame}
              character={selectedCharacter}
              loading={detailLoading}
              onBack={() => setActiveView(lastListView)}
              onAskAboutCharacter={(q) => void handleSendQuestion(q)}
              onSelectTeammateByName={handleSelectTeammateByName}
            />
          )}
        </div>
      </main>

      {/* Floating Google Gemini-Style AI Bubble & Character Scanner */}
      <AssistantDrawer
        activeGameId={activeGameId}
        activeCharacter={selectedCharacter}
        isOpen={assistantOpen}
        onToggleOpen={setAssistantOpen}
        fileInputRef={scanFileInputRef}
        messages={messages}
        chatLoading={chatLoading}
        onSendQuestion={handleSendQuestion}
        onStopGenerating={handleStopGenerating}
        onClearChat={handleClearChat}
        onRegenerateLast={handleRegenerateLast}
        onSelectCharacter={(c) => void openCharacterDetail(c)}
        onScanComplete={handleScanComplete}
      />
    </div>
  );
}

export default App;
