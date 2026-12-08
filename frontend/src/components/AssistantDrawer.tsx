import React, { useEffect, useRef, useState } from 'react';
import {
  ArrowUp,
  Camera,
  Check,
  CheckCircle2,
  Copy,
  ImagePlus,
  KeyRound,
  Loader2,
  Maximize2,
  Minimize2,
  RotateCcw,
  Sparkles,
  Square,
  SquarePen,
  UploadCloud,
  X,
} from 'lucide-react';
import {
  AssistantResponse,
  CharacterDetail,
  GameId,
  NlpAnalysis,
  ScanMatch,
  ScanModelInfo,
  ScanResponse,
} from '../types';

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  imageUrl?: string;
  character?: CharacterDetail | null;
  source?: 'gemini' | 'structured';
  nlpAnalysis?: NlpAnalysis | null;
}

export interface SendQuestionOptions {
  apiKey?: string | null;
  imageDataUrl?: string | null;
  imageUrl?: string | null;
  scanOverride?: {
    char_id: string;
    game_id: GameId;
    ocr_info: ScanResponse['ocr_info'];
  } | null;
  skipUserMessage?: boolean;
}

interface AssistantDrawerProps {
  activeGameId: GameId;
  activeCharacter: CharacterDetail | null;
  isOpen: boolean;
  onToggleOpen: (open: boolean) => void;
  fileInputRef: React.RefObject<HTMLInputElement>;
  messages: ChatMessage[];
  chatLoading: boolean;
  onSendQuestion: (question: string, opts?: SendQuestionOptions) => Promise<void>;
  onStopGenerating: () => void;
  onClearChat: () => void;
  onRegenerateLast: (apiKey?: string | null) => void;
  onSelectCharacter: (char: CharacterDetail) => void;
  onScanComplete: (res: ScanResponse, userPrompt?: string, userPreviewUrl?: string) => void;
}

const GAME_TAG: Record<GameId, string> = {
  wuwa: 'WuWa',
  zzz: 'ZZZ',
  hsr: 'HSR',
  gi: 'GI',
};

function formatInlineMarkdown(txt: string): React.ReactNode[] {
  const parts = txt.split(/(\*\*[^*]+\*\*|`[^`]+`|\*[^*\s][^*]*\*)/g);
  return parts.map((part, i) => {
    if (part.startsWith('**') && part.endsWith('**')) {
      return (
        <strong key={i} className="font-semibold text-white">
          {part.slice(2, -2)}
        </strong>
      );
    }
    if (part.startsWith('*') && part.endsWith('*') && part.length > 2) {
      return (
        <em key={i} className="italic text-slate-200">
          {part.slice(1, -1)}
        </em>
      );
    }
    if (part.startsWith('`') && part.endsWith('`')) {
      return (
        <code
          key={i}
          className="px-1.5 py-0.5 rounded bg-[#0B0D13]/75 border border-white/15 text-[#00F0FF] text-[11px] font-mono"
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    return <React.Fragment key={i}>{part}</React.Fragment>;
  });
}

const MarkdownMessage: React.FC<{ content: string }> = ({ content }) => {
  const [copiedCodeIdx, setCopiedCodeIdx] = useState<number | null>(null);
  const lines = content.split('\n');
  const blocks: React.ReactNode[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    // Fenced code block ```lang ... ```
    if (line.trim().startsWith('```')) {
      const lang = line.trim().slice(3).trim() || 'code';
      const codeLines: string[] = [];
      i++;
      while (i < lines.length && !lines[i].trim().startsWith('```')) {
        codeLines.push(lines[i]);
        i++;
      }
      const codeText = codeLines.join('\n');
      const blockIdx = blocks.length;
      blocks.push(
        <div
          key={`code-${blockIdx}`}
          className="my-2 rounded-xl overflow-hidden border border-white/15 bg-[#080A0F]/90"
        >
          <div className="flex items-center justify-between px-3 py-1 bg-white/5 border-b border-white/10 text-[10px] font-mono text-slate-300">
            <span>{lang}</span>
            <button
              type="button"
              onClick={() => {
                void navigator.clipboard.writeText(codeText);
                setCopiedCodeIdx(blockIdx);
                setTimeout(() => setCopiedCodeIdx(null), 1500);
              }}
              className="flex items-center gap-1 text-slate-300 hover:text-[#00F0FF] cursor-pointer"
            >
              {copiedCodeIdx === blockIdx ? (
                <>
                  <Check className="w-3 h-3 text-emerald-400" /> Copied
                </>
              ) : (
                <>
                  <Copy className="w-3 h-3" /> Copy
                </>
              )}
            </button>
          </div>
          <pre className="p-3 overflow-x-auto text-[11px] font-mono text-slate-100 leading-relaxed">
            {codeText}
          </pre>
        </div>
      );
      i++;
      continue;
    }

    // Markdown Table | h1 | h2 |
    if (
      line.trim().startsWith('|') &&
      i + 1 < lines.length &&
      lines[i + 1].trim().startsWith('|') &&
      lines[i + 1].includes('---')
    ) {
      const headers = line
        .trim()
        .slice(1, -1)
        .split('|')
        .map((c) => c.trim());
      i += 2; // skip header + separator
      const rows: string[][] = [];
      while (i < lines.length && lines[i].trim().startsWith('|')) {
        rows.push(
          lines[i]
            .trim()
            .slice(1, -1)
            .split('|')
            .map((c) => c.trim())
        );
        i++;
      }
      blocks.push(
        <div
          key={`tbl-${blocks.length}`}
          className="my-2 overflow-x-auto rounded-xl border border-white/15 bg-[#0B0D13]/55"
        >
          <table className="w-full text-left border-collapse text-[11px]">
            <thead>
              <tr className="bg-white/5 border-b border-white/15">
                {headers.map((h, hi) => (
                  <th key={hi} className="px-2.5 py-1.5 font-semibold text-[#00F0FF] whitespace-nowrap">
                    {formatInlineMarkdown(h)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row, ri) => (
                <tr key={ri} className="border-b border-white/5 last:border-0 hover:bg-white/5">
                  {row.map((cell, ci) => (
                    <td key={ci} className="px-2.5 py-1.5 text-slate-200 align-top">
                      {formatInlineMarkdown(cell)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
      continue;
    }

    // Skip HTML <details> / </details> wrapper tags cleanly
    if (line.trim().startsWith('<details>') || line.trim() === '</details>') {
      if (line.trim().startsWith('<details>')) {
        const label = line.trim().replace('<details>', '').trim();
        if (label) {
          blocks.push(
            <div key={`dt-${i}`} className="text-[11px] font-semibold text-purple-300 mt-1.5">
              {label}
            </div>
          );
        }
      }
      i++;
      continue;
    }

    // Headings
    if (line.startsWith('### ')) {
      blocks.push(
        <div key={`h3-${i}`} className="text-sm font-bold text-[#00F0FF] mt-1.5 mb-0.5">
          {formatInlineMarkdown(line.slice(4))}
        </div>
      );
    } else if (line.startsWith('## ')) {
      blocks.push(
        <div key={`h2-${i}`} className="text-base font-bold text-white mt-2 mb-0.5">
          {formatInlineMarkdown(line.slice(3))}
        </div>
      );
    } else if (line.startsWith('# ')) {
      blocks.push(
        <div key={`h1-${i}`} className="text-base font-extrabold text-[#00F0FF] mt-2 mb-1">
          {formatInlineMarkdown(line.slice(2))}
        </div>
      );
    } else if (line.startsWith('> ')) {
      blocks.push(
        <blockquote
          key={`bq-${i}`}
          className="border-l-2 border-[#00F0FF]/60 pl-2.5 my-1 text-xs text-slate-300 italic"
        >
          {formatInlineMarkdown(line.slice(2))}
        </blockquote>
      );
    } else if (line.startsWith('- ') || line.startsWith('* ')) {
      blocks.push(
        <div key={`li-${i}`} className="flex gap-1.5 pl-1 text-xs text-slate-200 leading-relaxed">
          <span className="text-[#A855F7] shrink-0">•</span>
          <span>{formatInlineMarkdown(line.slice(2))}</span>
        </div>
      );
    } else if (/^\d+\.\s+/.test(line.trim())) {
      const m = line.trim().match(/^(\d+\.)\s+(.*)$/);
      blocks.push(
        <div key={`ol-${i}`} className="flex gap-1.5 pl-1 text-xs text-slate-200 leading-relaxed">
          <span className="text-[#00F0FF] font-mono font-semibold shrink-0">{m?.[1]}</span>
          <span>{formatInlineMarkdown(m?.[2] || '')}</span>
        </div>
      );
    } else if (!line.trim()) {
      blocks.push(<div key={`sp-${i}`} className="h-1.5" />);
    } else {
      blocks.push(
        <p key={`p-${i}`} className="text-xs text-slate-200 leading-relaxed">
          {formatInlineMarkdown(line)}
        </p>
      );
    }
    i++;
  }

  return <div className="space-y-0.5">{blocks}</div>;
};

export const AssistantDrawer: React.FC<AssistantDrawerProps> = ({
  activeGameId,
  activeCharacter,
  isOpen,
  onToggleOpen,
  fileInputRef,
  messages,
  chatLoading,
  onSendQuestion,
  onStopGenerating,
  onClearChat,
  onRegenerateLast,
  onSelectCharacter,
  onScanComplete,
}) => {
  const [input, setInput] = useState('');
  const [expanded, setExpanded] = useState(false);
  const [scanScope, setScanScope] = useState<'auto' | 'current'>('auto');
  const [showScannerBox, setShowScannerBox] = useState(false);
  const [showKeyModal, setShowKeyModal] = useState(false);
  const [geminiApiKey, setGeminiApiKey] = useState<string>(() => {
    try {
      return sessionStorage.getItem('gamesense_gemini_key') || '';
    } catch {
      return '';
    }
  });
  const [keyDraft, setKeyDraft] = useState(geminiApiKey);
  const [dragging, setDragging] = useState(false);
  const [scanning, setScanning] = useState(false);
  const [scanError, setScanError] = useState<string | null>(null);
  const [scanPreview, setScanPreview] = useState<string | null>(null);
  const [topMatches, setTopMatches] = useState<ScanMatch[]>([]);
  const [modelInfo, setModelInfo] = useState<ScanModelInfo | null>(null);
  const [pendingAttachment, setPendingAttachment] = useState<{
    file: File;
    previewUrl: string;
    dataUrl: string;
  } | null>(null);
  const [copiedMsgId, setCopiedMsgId] = useState<string | null>(null);

  const chatEndRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    if (isOpen) {
      chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    }
  }, [messages.length, isOpen]);

  const fileToDataUrl = (file: File): Promise<string> =>
    new Promise((resolve) => {
      const reader = new FileReader();
      reader.onload = () => resolve(typeof reader.result === 'string' ? reader.result : '');
      reader.onerror = () => resolve('');
      reader.readAsDataURL(file);
    });

  const attachFileToComposer = async (file: File) => {
    const previewUrl = URL.createObjectURL(file);
    const dataUrl = await fileToDataUrl(file);
    setPendingAttachment({ file, previewUrl, dataUrl });
    onToggleOpen(true);
    setTimeout(() => textareaRef.current?.focus(), 40);
  };

  const runScanUpload = async (file: File, userPrompt?: string, userPreviewUrl?: string, dataUrl?: string) => {
    setScanError(null);
    setScanning(true);
    setScanPreview(userPreviewUrl || URL.createObjectURL(file));

    try {
      const form = new FormData();
      form.append('file', file);
      form.append('game_hint', scanScope === 'current' ? activeGameId : 'auto');
      if (userPrompt) {
        form.append('question', userPrompt);
      }

      const resp = await fetch('/api/scan', {
        method: 'POST',
        body: form,
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || 'Scan failed');
      }
      const data: ScanResponse = await resp.json();
      setTopMatches((data.top_5_matches || []).slice(0, 3));
      setModelInfo(data.model_info || null);

      // If Gemini API key is configured AND user asked a custom prompt with the screenshot, stream rich Gemini multimodal reply!
      if (geminiApiKey.trim() && userPrompt && data.matched_character) {
        await onSendQuestion(userPrompt, {
          apiKey: geminiApiKey.trim(),
          imageDataUrl: dataUrl || null,
          imageUrl: userPreviewUrl || null,
          scanOverride: {
            char_id: data.matched_character.id,
            game_id: data.detected_game,
            ocr_info: data.ocr_info,
          },
        });
      } else {
        onScanComplete(data, userPrompt, userPreviewUrl);
      }
      setTimeout(() => chatEndRef.current?.scrollIntoView({ behavior: 'smooth' }), 80);
    } catch (err) {
      setScanError(err instanceof Error ? err.message : 'Unable to scan image');
      setShowScannerBox(true);
    } finally {
      setScanning(false);
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file && file.type.startsWith('image/')) {
      if (input.trim()) {
        void attachFileToComposer(file);
      } else {
        setShowScannerBox(true);
        void runScanUpload(file);
      }
    }
  };

  const handlePaste = (e: React.ClipboardEvent) => {
    const items = e.clipboardData?.items;
    if (!items) return;
    for (let i = 0; i < items.length; i++) {
      if (items[i].type.startsWith('image/')) {
        const f = items[i].getAsFile();
        if (f) {
          e.preventDefault();
          void attachFileToComposer(f);
          break;
        }
      }
    }
  };

  const handleSubmit = async (e?: React.FormEvent) => {
    e?.preventDefault();
    if (chatLoading || scanning) return;
    const q = input.trim();
    const att = pendingAttachment;

    if (!q && !att) return;

    setInput('');
    setPendingAttachment(null);
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
    }

    if (att) {
      await runScanUpload(att.file, q || undefined, att.previewUrl, att.dataUrl);
      return;
    }

    await onSendQuestion(q, {
      apiKey: geminiApiKey.trim() || null,
    });
    setTimeout(() => chatEndRef.current?.scrollIntoView({ behavior: 'smooth' }), 60);
  };

  const handleSaveApiKey = () => {
    const trimmed = keyDraft.trim();
    setGeminiApiKey(trimmed);
    try {
      if (trimmed) {
        sessionStorage.setItem('gamesense_gemini_key', trimmed);
      } else {
        sessionStorage.removeItem('gamesense_gemini_key');
      }
    } catch {
      // ignore storage failure
    }
    setShowKeyModal(false);
  };

  return (
    <div className="fixed bottom-5 right-5 z-40 flex flex-col items-end">
      {/* Hidden File Input (shared with Sidebar AI Character Scan button) */}
      <input
        ref={fileInputRef}
        type="file"
        accept="image/*"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) {
            void attachFileToComposer(f);
          }
          e.target.value = '';
        }}
      />

      {isOpen ? (
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          className={`${
            expanded
              ? 'w-[min(95vw,760px)] h-[min(86vh,760px)]'
              : 'w-[min(92vw,440px)] h-[min(80vh,650px)]'
          } rounded-2xl border bg-[#0E1119]/75 backdrop-blur-2xl shadow-[0_24px_70px_rgba(0,0,0,0.72),0_0_36px_rgba(0,240,255,0.16)] flex flex-col overflow-hidden transition-all duration-200 ${
            dragging ? 'border-[#00F0FF] ring-2 ring-[#00F0FF]/40' : 'border-white/15'
          }`}
        >
          {/* ChatGPT / Gemini / Claude Header Bar */}
          <div className="px-4 py-3 border-b border-white/10 flex items-center justify-between bg-gradient-to-r from-[#00F0FF]/10 via-transparent to-[#A855F7]/10">
            <div className="flex items-center gap-2.5 min-w-0">
              <div className="w-8 h-8 rounded-full bg-gradient-to-br from-[#00F0FF] to-[#A855F7] flex items-center justify-center shadow-[0_0_14px_rgba(0,240,255,0.4)] shrink-0">
                <Sparkles className="w-4 h-4 text-[#0B0D13] fill-[#0B0D13]" />
              </div>
              <div className="min-w-0">
                <div className="text-sm font-bold text-white leading-none flex items-center gap-1.5">
                  <span className="truncate">GameSense AI</span>
                  <span className="text-[10px] font-semibold px-1.5 py-0.5 rounded-full bg-white/10 text-[#00F0FF] shrink-0">
                    {GAME_TAG[activeGameId]}
                  </span>
                  {geminiApiKey.trim() && (
                    <span className="text-[9px] font-semibold px-1.5 py-0.5 rounded-full bg-emerald-500/20 text-emerald-300 border border-emerald-400/35 shrink-0">
                      Gemini Pro
                    </span>
                  )}
                </div>
                <div className="text-[10px] text-slate-300 mt-1 truncate">
                  Multimodal Assistant · Paste, Upload, Compare &amp; Theorize
                </div>
              </div>
            </div>

            <div className="flex items-center gap-1 shrink-0">
              <button
                type="button"
                onClick={() => {
                  onClearChat();
                  setTopMatches([]);
                  setScanPreview(null);
                  setPendingAttachment(null);
                  setScanError(null);
                }}
                title="New Chat"
                className="p-1.5 rounded-lg bg-white/5 hover:bg-white/15 border border-white/10 text-slate-300 hover:text-white transition-colors cursor-pointer"
              >
                <SquarePen className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={() => {
                  setKeyDraft(geminiApiKey);
                  setShowKeyModal((v) => !v);
                }}
                title="Configure Gemini API Key (optional)"
                className={`p-1.5 rounded-lg border text-xs transition-colors cursor-pointer ${
                  geminiApiKey.trim()
                    ? 'bg-emerald-500/15 border-emerald-400/40 text-emerald-300'
                    : showKeyModal
                    ? 'bg-[#00F0FF]/15 border-[#00F0FF]/40 text-[#00F0FF]'
                    : 'bg-white/5 border-white/10 text-slate-300 hover:text-white'
                }`}
              >
                <KeyRound className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={() => setShowScannerBox((v) => !v)}
                title="Toggle Visual Match Panel"
                className={`p-1.5 rounded-lg border text-xs transition-colors cursor-pointer ${
                  showScannerBox || topMatches.length > 0
                    ? 'bg-[#00F0FF]/15 border-[#00F0FF]/40 text-[#00F0FF]'
                    : 'bg-white/5 border-white/10 text-slate-300 hover:text-white'
                }`}
              >
                <Camera className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={() => setExpanded((v) => !v)}
                title={expanded ? 'Compact bubble view' : 'Expand wide workspace'}
                className="p-1.5 rounded-lg bg-white/5 hover:bg-white/15 border border-white/10 text-slate-300 hover:text-white transition-colors cursor-pointer"
              >
                {expanded ? <Minimize2 className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
              </button>
              <button
                type="button"
                onClick={() => onToggleOpen(false)}
                title="Minimize to bubble"
                className="p-1.5 rounded-lg bg-white/5 hover:bg-white/15 border border-white/10 text-slate-300 hover:text-white transition-colors cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>

          {/* Optional Gemini API Key Drawer */}
          {showKeyModal && (
            <div className="p-3 border-b border-white/10 bg-[#131722]/75 space-y-2">
              <div className="flex items-center justify-between text-[11px] font-semibold text-white">
                <span>Optional Google Gemini API Key (Full Cloud Multimodal Mode)</span>
                <button
                  type="button"
                  onClick={() => setShowKeyModal(false)}
                  className="text-slate-400 hover:text-white cursor-pointer"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
              <p className="text-[10px] text-slate-300 leading-relaxed">
                Stored only in your current browser tab session. Without a key, GameSense AI runs locally on the 361-character grounded engine + Deep Learning vision/NLP pipeline.
              </p>
              <div className="flex gap-1.5">
                <input
                  type="password"
                  value={keyDraft}
                  onChange={(e) => setKeyDraft(e.target.value)}
                  placeholder="AIza..."
                  className="flex-1 rounded-lg bg-[#0B0D13] border border-white/15 px-2.5 py-1.5 text-xs text-white focus:outline-none focus:border-[#00F0FF]"
                />
                <button
                  type="button"
                  onClick={handleSaveApiKey}
                  className="px-3 py-1.5 rounded-lg bg-[#00F0FF] text-[#0B0D13] text-xs font-bold hover:opacity-90 cursor-pointer"
                >
                  Save
                </button>
              </div>
            </div>
          )}

          {/* Collapsible Visual Scanner Bar / Results */}
          {(showScannerBox || scanning || topMatches.length > 0 || scanError) && (
            <div className="p-3 border-b border-white/10 bg-[#131722]/45 backdrop-blur-md space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-200 flex items-center gap-1.5">
                  <Camera className="w-3.5 h-3.5 text-[#00F0FF]" />
                  Visual Character &amp; Build Scanner
                </span>
                <div className="inline-flex rounded-md bg-[#0B0D13]/50 border border-white/15 p-0.5 text-[10px]">
                  <button
                    type="button"
                    onClick={() => setScanScope('auto')}
                    className={`px-2 py-0.5 rounded transition-colors cursor-pointer ${
                      scanScope === 'auto'
                        ? 'bg-[#00F0FF]/20 text-[#00F0FF] font-semibold'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    Auto (All)
                  </button>
                  <button
                    type="button"
                    onClick={() => setScanScope('current')}
                    className={`px-2 py-0.5 rounded transition-colors cursor-pointer ${
                      scanScope === 'current'
                        ? 'bg-[#A855F7]/25 text-purple-200 font-semibold'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {GAME_TAG[activeGameId]} Only
                  </button>
                </div>
              </div>

              {showScannerBox && (
                <div
                  onClick={() => fileInputRef.current?.click()}
                  className="rounded-xl border border-dashed border-white/20 hover:border-[#00F0FF]/60 bg-[#0B0D13]/40 p-2.5 cursor-pointer transition-all"
                >
                  {scanning ? (
                    <div className="flex items-center justify-center gap-2 py-1 text-xs text-[#00F0FF]">
                      <Loader2 className="w-4 h-4 animate-spin" />
                      Scanning screenshot with CLIP ViT + MobileNetV2 + RapidOCR...
                    </div>
                  ) : (
                    <div className="flex items-center gap-2.5 text-left">
                      {scanPreview ? (
                        <img
                          src={scanPreview}
                          alt="Scanned upload"
                          className="w-9 h-9 rounded-lg object-cover border border-[#00F0FF]/50 shrink-0"
                        />
                      ) : (
                        <div className="w-9 h-9 rounded-lg bg-[#0B0D13]/60 border border-white/15 flex items-center justify-center shrink-0">
                          <UploadCloud className="w-4 h-4 text-[#00F0FF]" />
                        </div>
                      )}
                      <div className="min-w-0">
                        <div className="text-xs font-semibold text-white">
                          Click, drag &amp; drop, or Ctrl+V paste any screenshot
                        </div>
                        <div className="text-[10px] text-slate-300 truncate">
                          Talent trees, weapons, echoes/relics/discs/artifacts &amp; artwork
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              )}

              {scanError && (
                <div className="text-[11px] text-rose-300 bg-rose-500/15 border border-rose-500/35 rounded-lg px-2.5 py-1.5">
                  {scanError}
                </div>
              )}

              {topMatches.length > 0 && (
                <div className="space-y-1">
                  <div className="flex items-center justify-between text-[10px] font-semibold uppercase tracking-wider text-slate-300">
                    <span>Top Visual Matches</span>
                    {modelInfo && (
                      <span className="normal-case font-mono text-[9px] text-[#00F0FF]/90">
                        {modelInfo.inference_ms}ms
                      </span>
                    )}
                  </div>
                  <div className={`grid gap-1.5 ${expanded ? 'grid-cols-3' : 'grid-cols-1'}`}>
                    {topMatches.map((m, idx) => (
                      <button
                        key={`${m.character.id}-${idx}`}
                        onClick={() => onSelectCharacter(m.character)}
                        className={`w-full flex items-center justify-between gap-2 p-1.5 rounded-lg border text-left transition-all cursor-pointer ${
                          idx === 0
                            ? 'bg-[#00F0FF]/15 border-[#00F0FF]/45 hover:bg-[#00F0FF]/25'
                            : 'bg-[#0B0D13]/45 border-white/10 hover:border-white/30'
                        }`}
                      >
                        <div className="flex items-center gap-2 min-w-0">
                          <img
                            src={m.character.avatar_url}
                            alt={m.character.name}
                            className="w-7 h-7 rounded object-cover object-top shrink-0 bg-slate-900"
                          />
                          <div className="min-w-0">
                            <div className="text-xs font-semibold text-white truncate flex items-center gap-1">
                              {m.character.name}
                              {idx === 0 && <CheckCircle2 className="w-3 h-3 text-[#00F0FF] shrink-0" />}
                            </div>
                            <div className="text-[10px] text-slate-300 truncate">
                              {GAME_TAG[m.game_id]} · {m.character.tier}
                            </div>
                          </div>
                        </div>
                        <span className="text-[11px] font-mono font-bold text-[#00F0FF] shrink-0">
                          {m.confidence.toFixed(1)}%
                        </span>
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Conversation History Area */}
          <div className="flex-1 overflow-y-auto p-3.5 space-y-3">
            {messages.length === 0 ? (
              <div className="h-full flex flex-col justify-center items-center text-center px-3 space-y-4">
                <div className="w-12 h-12 rounded-2xl bg-gradient-to-br from-[#00F0FF]/25 to-[#A855F7]/25 border border-white/20 flex items-center justify-center shadow-[0_0_24px_rgba(0,240,255,0.2)]">
                  <Sparkles className="w-6 h-6 text-[#00F0FF]" />
                </div>
                <div className="space-y-1.5">
                  <h3 className="text-lg font-bold bg-gradient-to-r from-[#00F0FF] via-white to-[#A855F7] bg-clip-text text-transparent">
                    How can I help you today?
                  </h3>
                  <p className="text-xs text-slate-300 leading-relaxed max-w-sm">
                    Chat naturally, ask follow-up questions, compare characters side-by-side, or paste (`Ctrl+V`) any screenshot for instant build &amp; skill advice.
                  </p>
                </div>
                <div className="flex flex-wrap justify-center gap-1.5 max-w-md">
                  {[
                    'Compare Phoebe vs Hiyuki',
                    'Best T0 characters in HSR',
                    'Miyabi Mindscapes & W-Engine',
                    'Explain 1:2 CRIT ratio',
                    'Acheron Eidolons & teams',
                    'Neuvillette artifacts',
                  ].map((prompt) => (
                    <button
                      key={prompt}
                      onClick={() =>
                        void onSendQuestion(prompt, { apiKey: geminiApiKey.trim() || null })
                      }
                      className="text-[11px] px-3 py-1.5 rounded-full bg-[#131722]/60 backdrop-blur-md border border-white/15 hover:border-[#00F0FF]/60 text-slate-200 hover:text-[#00F0FF] transition-colors cursor-pointer"
                    >
                      {prompt}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map((msg, msgIdx) => {
                const isLastAssistant =
                  msg.role === 'assistant' && msgIdx === messages.length - 1;
                return (
                  <div
                    key={msg.id}
                    className={`rounded-2xl p-3 border backdrop-blur-md ${
                      msg.role === 'user'
                        ? 'bg-[#00F0FF]/15 border-[#00F0FF]/35 ml-8'
                        : 'bg-[#131722]/65 border-white/15 mr-2'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2 mb-1.5">
                      <span className="text-[10px] font-bold uppercase tracking-wider text-slate-300">
                        {msg.role === 'user'
                          ? 'You'
                          : msg.source === 'gemini'
                          ? 'GameSense AI · Gemini 2.5 Flash'
                          : 'GameSense AI'}
                      </span>
                      <div className="flex items-center gap-1.5">
                        {msg.role === 'assistant' && msg.text && (
                          <button
                            type="button"
                            onClick={() => {
                              void navigator.clipboard.writeText(msg.text);
                              setCopiedMsgId(msg.id);
                              setTimeout(() => setCopiedMsgId(null), 1500);
                            }}
                            title="Copy response"
                            className="p-1 rounded hover:bg-white/10 text-slate-400 hover:text-white cursor-pointer"
                          >
                            {copiedMsgId === msg.id ? (
                              <Check className="w-3 h-3 text-emerald-400" />
                            ) : (
                              <Copy className="w-3 h-3" />
                            )}
                          </button>
                        )}
                        {isLastAssistant && !chatLoading && (
                          <button
                            type="button"
                            onClick={() => onRegenerateLast(geminiApiKey.trim() || null)}
                            title="Regenerate response"
                            className="p-1 rounded hover:bg-white/10 text-slate-400 hover:text-[#00F0FF] cursor-pointer"
                          >
                            <RotateCcw className="w-3 h-3" />
                          </button>
                        )}
                        {msg.character && (
                          <button
                            onClick={() => onSelectCharacter(msg.character!)}
                            className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-[#00F0FF]/15 text-[#00F0FF] border border-[#00F0FF]/35 hover:bg-[#00F0FF]/25 cursor-pointer"
                          >
                            Open {msg.character.name}
                          </button>
                        )}
                      </div>
                    </div>

                    {msg.imageUrl && (
                      <img
                        src={msg.imageUrl}
                        alt="Attached screenshot"
                        className="mb-2 max-h-40 rounded-xl border border-white/15 object-contain bg-black/40"
                      />
                    )}

                    {msg.text ? (
                      <MarkdownMessage content={msg.text} />
                    ) : (
                      <div className="flex items-center gap-2 text-xs text-[#00F0FF] py-1">
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        Thinking...
                      </div>
                    )}

                    {msg.nlpAnalysis && (
                      <div className="mt-2 pt-1.5 border-t border-white/10 flex flex-wrap items-center gap-1.5 text-[10px] font-mono text-purple-200">
                        <span className="px-1.5 py-0.5 rounded bg-[#A855F7]/20 border border-[#A855F7]/35">
                          Intent: {msg.nlpAnalysis.predicted_intent} ({msg.nlpAnalysis.intent_confidence}%)
                        </span>
                        <span className="px-1.5 py-0.5 rounded bg-[#00F0FF]/15 border border-[#00F0FF]/30 text-[#00F0FF]">
                          BiLSTM: {msg.nlpAnalysis.predicted_game.toUpperCase()} ({msg.nlpAnalysis.game_confidence}%)
                        </span>
                      </div>
                    )}
                  </div>
                );
              })
            )}
            <div ref={chatEndRef} />
          </div>

          {/* Unified ChatGPT/Gemini Multimodal Composer */}
          <form
            onSubmit={(e) => void handleSubmit(e)}
            className="p-3 border-t border-white/10 bg-[#0B0D13]/65 backdrop-blur-md space-y-2"
          >
            {pendingAttachment && (
              <div className="flex items-center gap-2 px-2.5 py-1.5 rounded-xl bg-[#131722] border border-[#00F0FF]/40 w-fit max-w-full">
                <img
                  src={pendingAttachment.previewUrl}
                  alt="Attachment preview"
                  className="w-9 h-9 rounded-lg object-cover shrink-0"
                />
                <div className="min-w-0">
                  <div className="text-[11px] font-medium text-white truncate max-w-[180px]">
                    {pendingAttachment.file.name || 'Pasted image'}
                  </div>
                  <div className="text-[10px] text-[#00F0FF]">
                    Add a prompt or hit Send to scan
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => setPendingAttachment(null)}
                  className="p-1 rounded-full hover:bg-white/10 text-slate-400 hover:text-white cursor-pointer"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            )}

            {activeCharacter && !pendingAttachment && (
              <div className="text-[10px] text-slate-300 px-1.5 flex items-center justify-between">
                <span>
                  Context:{' '}
                  <strong className="text-[#00F0FF]">{activeCharacter.name}</strong> (
                  {GAME_TAG[activeGameId]})
                </span>
                <span className="text-slate-400">Shift+Enter newline · Ctrl+V paste image</span>
              </div>
            )}

            <div className="flex items-end gap-1.5 rounded-2xl bg-[#131722]/75 border border-white/15 focus-within:border-[#00F0FF]/70 px-2.5 py-2">
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                title="Attach screenshot or portrait (or paste Ctrl+V)"
                className="p-1.5 rounded-full text-slate-300 hover:text-[#00F0FF] hover:bg-white/10 transition-colors cursor-pointer shrink-0"
              >
                <ImagePlus className="w-4 h-4" />
              </button>
              <textarea
                ref={textareaRef}
                rows={1}
                value={input}
                onPaste={handlePaste}
                onChange={(e) => {
                  setInput(e.target.value);
                  e.target.style.height = 'auto';
                  e.target.style.height = `${Math.min(e.target.scrollHeight, 108)}px`;
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    void handleSubmit();
                  }
                }}
                placeholder={
                  pendingAttachment
                    ? 'Ask about this screenshot (e.g. "any more improvement?") or press Enter...'
                    : 'Ask anything, compare builds, or paste/drop a screenshot...'
                }
                className="flex-1 bg-transparent px-1.5 py-1 text-xs text-white placeholder:text-slate-400 focus:outline-none resize-none max-h-[108px] leading-relaxed"
              />
              {chatLoading ? (
                <button
                  type="button"
                  onClick={onStopGenerating}
                  title="Stop generating"
                  className="p-2 rounded-full bg-rose-500/90 hover:bg-rose-500 text-white transition-colors cursor-pointer shrink-0"
                >
                  <Square className="w-3.5 h-3.5 fill-current" />
                </button>
              ) : (
                <button
                  type="submit"
                  disabled={scanning || (!input.trim() && !pendingAttachment)}
                  title="Send message"
                  className="p-2 rounded-full bg-gradient-to-r from-[#00F0FF] to-[#A855F7] hover:opacity-90 disabled:opacity-40 text-[#0B0D13] transition-opacity cursor-pointer shrink-0"
                >
                  {scanning ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  ) : (
                    <ArrowUp className="w-3.5 h-3.5 stroke-[2.5]" />
                  )}
                </button>
              )}
            </div>
          </form>
        </div>
      ) : (
        /* Collapsed Google Gemini-Style Floating Bubble */
        <button
          type="button"
          onClick={() => onToggleOpen(true)}
          className="group flex items-center gap-3 pl-3 pr-5 py-2.5 rounded-full bg-[#0E1119]/65 backdrop-blur-xl border border-white/20 hover:border-[#00F0FF]/70 shadow-[0_12px_36px_rgba(0,0,0,0.55),0_0_24px_rgba(0,240,255,0.2)] hover:shadow-[0_12px_40px_rgba(0,240,255,0.3)] hover:-translate-y-0.5 transition-all cursor-pointer"
        >
          <div className="w-9 h-9 rounded-full bg-gradient-to-br from-[#00F0FF] to-[#A855F7] flex items-center justify-center shadow-[0_0_16px_rgba(0,240,255,0.45)] group-hover:scale-105 transition-transform">
            <Sparkles className="w-4 h-4 text-[#0B0D13] fill-[#0B0D13]" />
          </div>
          <div className="text-left">
            <div className="text-xs font-bold text-white leading-tight flex items-center gap-1.5">
              How can I help you?
              <span className="w-2 h-2 rounded-full bg-[#00F0FF] animate-pulse" />
            </div>
            <div className="text-[10px] text-slate-300 mt-0.5">
              Tap to ask GameSense AI or scan a character
            </div>
          </div>
        </button>
      )}
    </div>
  );
};

export type { AssistantResponse };
