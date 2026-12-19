import { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowUp,
  Backpack,
  BookOpen,
  Brain,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Compass,
  Copy,
  Download,
  Image as ImageIcon,
  Layers,
  MapPin,
  Maximize2,
  Pencil,
  Pin,
  Plus,
  RefreshCw,
  ScrollText,
  SlidersHorizontal,
  Sparkles,
  Square,
  Trash2,
  Upload,
  Users,
  X,
} from 'lucide-react';
import type {
  ChatMessage,
  GeneratedImageItem,
  GpuStatus,
  RpgCodexCategory,
  RpgCodexEntry,
  RpgIllustrateOptions,
  RpgSessionSettings,
} from '../types';
import { MarkdownContent } from './MarkdownContent';

type CodexTab = RpgCodexCategory | 'style';

interface RpgViewProps {
  sessionId: string | null;
  sessionTitle: string;
  messages: ChatMessage[];
  isStreaming: boolean;
  codex: RpgCodexEntry[];
  settings: RpgSessionSettings;
  gpuStatus: GpuStatus | null;
  isMobile: boolean;
  temperature: number;
  maxTokens: number;
  enableThinking: boolean;
  onTemperatureChange: (val: number) => void;
  onMaxTokensChange: (val: number) => void;
  onToggleThinking: () => void;
  onSendMessage: (text: string) => Promise<void>;
  onStopStreaming: () => void;
  onEditAndResend: (messageId: string, newText: string) => Promise<void>;
  onRegenerate: (assistantMessageId: string) => Promise<void>;
  onIllustrateBubble: (messageId: string, opts?: RpgIllustrateOptions) => Promise<void>;
  onDeleteBubbleImage: (messageId: string, imageId: string) => Promise<void>;
  onCreateCodexEntry: (payload: {
    category: RpgCodexCategory;
    name: string;
    summary?: string;
    appearance?: string;
    attributes?: Record<string, unknown>;
    pinned?: boolean;
  }) => Promise<void>;
  onUpdateCodexEntry: (
    entryId: string,
    patch: Partial<{
      category: RpgCodexCategory;
      name: string;
      summary: string;
      appearance: string;
      attributes: Record<string, unknown>;
      pinned: boolean;
    }>,
  ) => Promise<void>;
  onDeleteCodexEntry: (entryId: string) => Promise<void>;
  onGeneratePortrait: (entryId: string) => Promise<void>;
  onUploadPortrait: (entryId: string, file: File) => Promise<void>;
  onPromoteBubbleImage: (entryId: string, imagePath: string) => Promise<void>;
  onSyncCodex: () => Promise<void>;
  onUpdateSettings: (patch: Partial<Omit<RpgSessionSettings, 'session_id' | 'updated_at'>>) => Promise<void>;
  onOpenCompute: () => void;
  illustratingMsgIds: Set<string>;
  generatingPortraitIds: Set<string>;
  syncingCodex: boolean;
}

const CODEX_TABS: Array<{ id: CodexTab; label: string; icon: typeof Users }> = [
  { id: 'character', label: 'Characters', icon: Users },
  { id: 'inventory', label: 'Inventory', icon: Backpack },
  { id: 'location', label: 'World', icon: MapPin },
  { id: 'quest', label: 'Quests', icon: Compass },
  { id: 'lore', label: 'Lore', icon: ScrollText },
  { id: 'style', label: 'Style', icon: SlidersHorizontal },
];

const ASPECT_OPTIONS: Array<'1:1' | '16:9' | '3:4' | '4:3'> = ['1:1', '16:9', '3:4', '4:3'];

const STARTER_CAMPAIGNS = [
  {
    title: 'Ashen Citadel',
    detail: 'Bleak dark-fantasy siege beneath a glass moon.',
    premise:
      'A rain-soaked dark fantasy world built around the ruined Ashen Citadel. Every bell tower masks a forgotten pact. Tone is atmospheric, tense, and grounded.',
    artStyle:
      'monochrome-tinged dark fantasy illustration, dramatic chiaroscuro lighting, wet stone textures, expressive ink brushwork, consistent facial features',
    seedEntries: [
      {
        category: 'character' as RpgCodexCategory,
        name: 'Lyra',
        summary: 'Lantern-bearer and scout who knows the citadel drains.',
        appearance: 'young woman in her mid-20s, braided ash-white hair, thin scar above left brow, sharp pale eyes, worn charcoal wool cloak, leather gloves, brass lantern on belt',
        attributes: { role: 'Scout', hp: '12/12' },
        pinned: true,
      },
      {
        category: 'inventory' as RpgCodexCategory,
        name: 'Obsidian Key',
        summary: 'Cold volcanic stone key hums near sealed grates.',
        appearance: 'matte black carved stone key with narrow rune grooves',
        attributes: { qty: 1, equipped: true },
        pinned: true,
      },
      {
        category: 'location' as RpgCodexCategory,
        name: 'Lower Cistern Gate',
        summary: 'Flooded iron archway beneath the western ramparts.',
        appearance: 'towering Gothic stone archway, dripping moss, iron portcullis, dim lantern reflections in shallow black water',
        attributes: {},
        pinned: true,
      },
    ],
    openingPrompt:
      'We reach the Lower Cistern Gate as midnight bells echo overhead. Lyra holds the lantern low toward the iron grate and waits for my lead.',
  },
  {
    title: 'Kowloon 2094',
    detail: 'Rainy noir mystery inside a stacked concrete megablock.',
    premise:
      'Late-night noir detective story set in Kowloon 2094—endless concrete walkways, flickering fluorescent tubes, analog tapes, and quiet conspiracies.',
    artStyle:
      'cinematic 35mm neo-noir photography, crisp rain reflections, high-contrast shadow lighting, muted desaturated tones, natural skin detail, subtle film grain',
    seedEntries: [
      {
        category: 'character' as RpgCodexCategory,
        name: 'Kenji',
        summary: 'Former signal technician trading black-market cassette logs.',
        appearance: 'lean East Asian man in his 30s, messy dark hair, round wire-frame glasses, tired eyes, oversized matte black trench coat over grey turtleneck',
        attributes: { role: 'Informant', trust: 'Neutral' },
        pinned: true,
      },
      {
        category: 'inventory' as RpgCodexCategory,
        name: 'Field Recorder',
        summary: 'Brushed aluminum cassette deck with one unlabelled tape.',
        appearance: 'compact vintage silver cassette recorder with analog VU meter',
        attributes: { qty: 1, equipped: true },
        pinned: true,
      },
    ],
    openingPrompt:
      'Rain hammers the corrugated roof above stall 14. Kenji slides a cracked aluminum Field Recorder across the steel counter without looking up.',
  },
  {
    title: 'Sunken Observatory',
    detail: 'Quiet expedition through a flooded brass telescope dome.',
    premise:
      'A surreal sci-fi expedition exploring a half-submerged astronomical observatory carved inside a cliffside cavern.',
    artStyle:
      'architectural concept art, soft overcast beam lighting, weathered brass and dark basalt stone, calm reflective water, razor-sharp perspective',
    seedEntries: [
      {
        category: 'character' as RpgCodexCategory,
        name: 'Maren',
        summary: 'Archivist mapping star charts left behind by the vanished crew.',
        appearance: 'tall woman with short dark curly hair, slate canvas diving jacket with brass clasps, leather satchel strapped across chest, calm amber eyes',
        attributes: { role: 'Archivist', oxygen: '92%' },
        pinned: true,
      },
      {
        category: 'inventory' as RpgCodexCategory,
        name: 'Brass Sextant',
        summary: 'Heavy marine sextant engraved with unknown constellations.',
        appearance: 'aged tarnished brass sextant with fine vernier markings',
        attributes: { qty: 1, equipped: true },
        pinned: true,
      },
    ],
    openingPrompt:
      'We wade waist-deep into the main rotunda. Above us, the great brass dome opens a narrow slit to gray storm clouds while Maren unfolds her damp star map.',
  },
];

function initialsOf(name: string): string {
  const parts = name.trim().split(/\s+/).filter(Boolean);
  if (parts.length === 0) return '?';
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return (parts[0][0] + parts[1][0]).toUpperCase();
}

export function RpgView({
  sessionId,
  sessionTitle,
  messages,
  isStreaming,
  codex,
  settings,
  gpuStatus,
  isMobile,
  temperature,
  maxTokens,
  enableThinking,
  onTemperatureChange,
  onMaxTokensChange,
  onToggleThinking,
  onSendMessage,
  onStopStreaming,
  onEditAndResend,
  onRegenerate,
  onIllustrateBubble,
  onDeleteBubbleImage,
  onCreateCodexEntry,
  onUpdateCodexEntry,
  onDeleteCodexEntry,
  onGeneratePortrait,
  onUploadPortrait,
  onPromoteBubbleImage,
  onSyncCodex,
  onUpdateSettings,
  onOpenCompute,
  illustratingMsgIds,
  generatingPortraitIds,
  syncingCodex,
}: RpgViewProps) {
  const [draft, setDraft] = useState('');
  const [codexOpen, setCodexOpen] = useState<boolean>(() => !isMobile);
  const [codexTab, setCodexTab] = useState<CodexTab>('character');
  const [showParams, setShowParams] = useState(false);
  const [editingMsgId, setEditingMsgId] = useState<string | null>(null);
  const [editingText, setEditingText] = useState('');
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [activeTakeIdx, setActiveTakeIdx] = useState<Record<string, number>>({});
  const [scenePopoverMsgId, setScenePopoverMsgId] = useState<string | null>(null);
  const [sceneCustomPrompt, setSceneCustomPrompt] = useState('');
  const [sceneCharIds, setSceneCharIds] = useState<string[]>([]);
  const [sceneUseRefs, setSceneUseRefs] = useState(true);
  const [sceneAspect, setSceneAspect] = useState<'1:1' | '16:9' | '3:4' | '4:3'>('1:1');
  const [promoteMenuImg, setPromoteMenuImg] = useState<string | null>(null);
  const [lightboxImage, setLightboxImage] = useState<{ img: GeneratedImageItem; msgId: string } | null>(null);

  // Codex add/edit state
  const [addingEntry, setAddingEntry] = useState(false);
  const [editingEntryId, setEditingEntryId] = useState<string | null>(null);
  const [formName, setFormName] = useState('');
  const [formSummary, setFormSummary] = useState('');
  const [formAppearance, setFormAppearance] = useState('');
  const [formQty, setFormQty] = useState('1');
  const [formEquipped, setFormEquipped] = useState(false);
  const [formPinned, setFormPinned] = useState(true);

  // Style form draft
  const [premiseDraft, setPremiseDraft] = useState(settings.premise);
  const [styleDraft, setStyleDraft] = useState(settings.art_style);
  const [negDraft, setNegDraft] = useState(settings.negative_prompt);
  const [aspectDraft, setAspectDraft] = useState<'1:1' | '16:9' | '3:4' | '4:3'>(
    (ASPECT_OPTIONS.includes(settings.aspect_ratio as '1:1') ? settings.aspect_ratio : '1:1') as
      | '1:1'
      | '16:9'
      | '3:4'
      | '4:3',
  );
  const [consistencyDraft, setConsistencyDraft] = useState<'omni' | 'prompt'>(
    settings.image_consistency_mode === 'prompt' ? 'prompt' : 'omni',
  );
  const [seedDraft, setSeedDraft] = useState(settings.seed_base !== null && settings.seed_base !== undefined ? String(settings.seed_base) : '');
  const [savingStyle, setSavingStyle] = useState(false);

  const scrollRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const uploadInputRef = useRef<HTMLInputElement>(null);
  const uploadTargetEntryRef = useRef<string | null>(null);
  const isNearBottomRef = useRef(true);

  useEffect(() => {
    setPremiseDraft(settings.premise || '');
    setStyleDraft(settings.art_style || '');
    setNegDraft(settings.negative_prompt || '');
    setAspectDraft(
      (ASPECT_OPTIONS.includes(settings.aspect_ratio as '1:1') ? settings.aspect_ratio : '1:1') as
        | '1:1'
        | '16:9'
        | '3:4'
        | '4:3',
    );
    setConsistencyDraft(settings.image_consistency_mode === 'prompt' ? 'prompt' : 'omni');
    setSeedDraft(settings.seed_base !== null && settings.seed_base !== undefined ? String(settings.seed_base) : '');
  }, [settings]);

  useEffect(() => {
    if (isMobile) setCodexOpen(false);
  }, [isMobile]);

  useEffect(() => {
    const el = scrollRef.current;
    if (!el || !isNearBottomRef.current) return;
    el.scrollTop = el.scrollHeight;
  }, [messages]);

  useEffect(() => {
    const ta = textareaRef.current;
    if (!ta) return;
    ta.style.height = 'auto';
    ta.style.height = `${Math.min(ta.scrollHeight, 170)}px`;
  }, [draft]);

  const characters = useMemo(() => codex.filter((e) => e.category === 'character'), [codex]);
  const inventoryItems = useMemo(() => codex.filter((e) => e.category === 'inventory'), [codex]);
  const activeTabEntries = useMemo(
    () => (codexTab === 'style' ? [] : codex.filter((e) => e.category === codexTab)),
    [codex, codexTab],
  );

  const gpuConnected = Boolean(gpuStatus?.connected && gpuStatus?.ok);

  const openSceneOptions = (msgId: string) => {
    if (scenePopoverMsgId === msgId) {
      setScenePopoverMsgId(null);
      return;
    }
    setScenePopoverMsgId(msgId);
    setSceneCustomPrompt('');
    setSceneCharIds(characters.filter((c) => c.pinned).slice(0, 2).map((c) => c.id));
    setSceneUseRefs(settings.image_consistency_mode !== 'prompt');
    setSceneAspect(
      (ASPECT_OPTIONS.includes(settings.aspect_ratio as '1:1') ? settings.aspect_ratio : '1:1') as
        | '1:1'
        | '16:9'
        | '3:4'
        | '4:3',
    );
  };

  const resetCodexForm = () => {
    setAddingEntry(false);
    setEditingEntryId(null);
    setFormName('');
    setFormSummary('');
    setFormAppearance('');
    setFormQty('1');
    setFormEquipped(false);
    setFormPinned(true);
  };

  const startEditEntry = (entry: RpgCodexEntry) => {
    setEditingEntryId(entry.id);
    setAddingEntry(true);
    setFormName(entry.name);
    setFormSummary(entry.summary || '');
    setFormAppearance(entry.appearance || '');
    setFormQty(String(entry.attributes?.qty ?? 1));
    setFormEquipped(Boolean(entry.attributes?.equipped));
    setFormPinned(Boolean(entry.pinned));
  };

  const submitCodexForm = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleanName = formName.trim();
    if (!cleanName || codexTab === 'style') return;
    const attrs: Record<string, unknown> = {};
    if (codexTab === 'inventory') {
      const parsedQty = parseInt(formQty, 10);
      attrs.qty = Number.isFinite(parsedQty) && parsedQty >= 0 ? parsedQty : 1;
      attrs.equipped = formEquipped;
    }
    if (editingEntryId) {
      await onUpdateCodexEntry(editingEntryId, {
        name: cleanName,
        summary: formSummary.trim(),
        appearance: formAppearance.trim(),
        pinned: formPinned,
        ...(codexTab === 'inventory' ? { attributes: attrs } : {}),
      });
    } else {
      await onCreateCodexEntry({
        category: codexTab,
        name: cleanName,
        summary: formSummary.trim(),
        appearance: formAppearance.trim(),
        attributes: attrs,
        pinned: formPinned,
      });
    }
    resetCodexForm();
  };

  const handleSaveStyle = async (e: React.FormEvent) => {
    e.preventDefault();
    setSavingStyle(true);
    try {
      const parsedSeed = seedDraft.trim() ? parseInt(seedDraft.trim(), 10) : null;
      await onUpdateSettings({
        premise: premiseDraft,
        art_style: styleDraft.trim() || undefined,
        negative_prompt: negDraft,
        aspect_ratio: aspectDraft,
        image_consistency_mode: consistencyDraft,
        seed_base: parsedSeed !== null && Number.isFinite(parsedSeed) ? parsedSeed : null,
      });
    } finally {
      setSavingStyle(false);
    }
  };

  const handleSubmit = async () => {
    const trimmed = draft.trim();
    if (!trimmed || isStreaming) return;
    setDraft('');
    setShowParams(false);
    await onSendMessage(trimmed);
  };

  const startCampaign = async (starter: (typeof STARTER_CAMPAIGNS)[number]) => {
    await onUpdateSettings({ premise: starter.premise, art_style: starter.artStyle });
    for (const entry of starter.seedEntries) {
      await onCreateCodexEntry(entry);
    }
    await onSendMessage(starter.openingPrompt);
  };

  const codexContent = (
    <aside
      aria-label="Story Codex"
      className="flex flex-col h-full w-full overflow-hidden"
      style={{
        backgroundColor: 'var(--surface)',
        borderLeft: '1px solid var(--line)',
      }}
    >
      {/* Codex Header */}
      <div
        className="h-11 px-3 flex items-center justify-between gap-2 shrink-0"
        style={{ borderBottom: '1px solid var(--line)' }}
      >
        <div className="flex items-center gap-2 min-w-0">
          <BookOpen size={14} style={{ color: 'var(--ink)' }} />
          <span className="text-[13px] font-medium truncate" style={{ color: 'var(--ink)' }}>
            Story Codex
          </span>
          <span
            className="font-mono-code text-[10.5px] px-1.5 py-0.5 tabular-nums shrink-0"
            style={{
              backgroundColor: 'var(--surface-inset)',
              border: '1px solid var(--line)',
              borderRadius: '3px',
              color: 'var(--muted)',
            }}
          >
            isolated
          </span>
        </div>
        <div className="flex items-center gap-1 shrink-0">
          <button
            type="button"
            className="btn-icon !w-7 !h-7"
            disabled={syncingCodex || !sessionId || messages.length === 0}
            onClick={() => void onSyncCodex()}
            title="Extract characters, inventory & lore from story"
            aria-label="Sync Codex from story"
          >
            <RefreshCw size={13} className={syncingCodex ? 'animate-spin' : ''} />
          </button>
          <button
            type="button"
            className="btn-icon !w-7 !h-7"
            onClick={() => setCodexOpen(false)}
            aria-label="Close Story Codex"
            title="Close Codex"
          >
            <X size={14} />
          </button>
        </div>
      </div>

      {/* Category Tabs */}
      <div
        className="flex flex-wrap items-center gap-1 px-2 py-1.5 shrink-0"
        style={{ borderBottom: '1px solid var(--line)' }}
      >
        {CODEX_TABS.map((tab) => {
          const Icon = tab.icon;
          const active = codexTab === tab.id;
          const count = tab.id === 'style' ? null : codex.filter((e) => e.category === tab.id).length;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => {
                setCodexTab(tab.id);
                resetCodexForm();
              }}
              className="inline-flex items-center gap-1 px-2 py-1 text-[11.5px] font-medium whitespace-nowrap cursor-pointer transition-colors shrink-0"
              style={{
                backgroundColor: active ? 'var(--surface-raised)' : 'transparent',
                color: active ? 'var(--ink)' : 'var(--muted)',
                border: active ? '1px solid var(--line-strong)' : '1px solid transparent',
                borderRadius: 'var(--r-sm)',
              }}
            >
              <Icon size={12} />
              <span>{tab.label}</span>
              {count !== null && count > 0 && (
                <span className="font-mono-code text-[10px] tabular-nums opacity-70">{count}</span>
              )}
            </button>
          );
        })}
      </div>

      {/* Hidden file input for character portrait uploads */}
      <input
        ref={uploadInputRef}
        type="file"
        accept="image/*"
        className="hidden"
        onChange={(e) => {
          const file = e.target.files?.[0];
          const targetId = uploadTargetEntryRef.current;
          if (file && targetId) {
            void onUploadPortrait(targetId, file);
          }
          e.target.value = '';
          uploadTargetEntryRef.current = null;
        }}
      />

      {/* Body */}
      <div className="flex-1 overflow-y-auto p-3 space-y-2.5">
        {codexTab === 'style' ? (
          <form onSubmit={handleSaveStyle} className="space-y-3">
            <div>
              <label className="block text-[11.5px] font-medium mb-1" style={{ color: 'var(--muted)' }}>
                Campaign premise
              </label>
              <textarea
                rows={3}
                value={premiseDraft}
                onChange={(e) => setPremiseDraft(e.target.value)}
                placeholder="World setting, tone, stakes, rules..."
                className="field-input !text-[12.5px] resize-y"
              />
            </div>

            <div>
              <label className="block text-[11.5px] font-medium mb-1" style={{ color: 'var(--muted)' }}>
                Master art style (locks every bubble image)
              </label>
              <textarea
                rows={3}
                value={styleDraft}
                onChange={(e) => setStyleDraft(e.target.value)}
                className="field-input !text-[12.5px] resize-y"
              />
            </div>

            <div>
              <label className="block text-[11.5px] font-medium mb-1" style={{ color: 'var(--muted)' }}>
                Negative prompt
              </label>
              <textarea
                rows={2}
                value={negDraft}
                onChange={(e) => setNegDraft(e.target.value)}
                className="field-input !text-[12px] resize-y"
              />
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="block text-[11.5px] font-medium mb-1" style={{ color: 'var(--muted)' }}>
                  Default aspect
                </label>
                <select
                  value={aspectDraft}
                  onChange={(e) => setAspectDraft(e.target.value as '1:1' | '16:9' | '3:4' | '4:3')}
                  className="field-input !text-[12px] !py-1.5"
                >
                  {ASPECT_OPTIONS.map((ar) => (
                    <option key={ar} value={ar}>
                      {ar}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-[11.5px] font-medium mb-1" style={{ color: 'var(--muted)' }}>
                  Consistency
                </label>
                <select
                  value={consistencyDraft}
                  onChange={(e) => setConsistencyDraft(e.target.value as 'omni' | 'prompt')}
                  className="field-input !text-[12px] !py-1.5"
                >
                  <option value="omni">Omni refs + DNA</option>
                  <option value="prompt">DNA prompt only</option>
                </select>
              </div>
            </div>

            <div>
              <label className="block text-[11.5px] font-medium mb-1" style={{ color: 'var(--muted)' }}>
                Base seed (optional)
              </label>
              <input
                type="number"
                value={seedDraft}
                onChange={(e) => setSeedDraft(e.target.value)}
                placeholder="Random per bubble"
                className="field-input !text-[12px] !py-1.5 font-mono-code"
              />
            </div>

            <button type="submit" disabled={savingStyle || !sessionId} className="btn-primary w-full !py-2 !text-[12.5px]">
              {savingStyle ? 'Saving...' : 'Save style & premise'}
            </button>
          </form>
        ) : (
          <>
            <div className="flex items-center justify-between">
              <span className="text-[11.5px]" style={{ color: 'var(--muted)' }}>
                {codexTab === 'character'
                  ? 'Cast & portrait references'
                  : codexTab === 'inventory'
                    ? 'Tracked items & gear'
                    : codexTab === 'location'
                      ? 'Places & scenes'
                      : codexTab === 'quest'
                        ? 'Active objectives'
                        : 'World rules & history'}
              </span>
              <button
                type="button"
                onClick={() => {
                  if (addingEntry && !editingEntryId) {
                    resetCodexForm();
                  } else {
                    resetCodexForm();
                    setAddingEntry(true);
                  }
                }}
                className="btn-secondary !py-1 !px-2 !text-[11.5px]"
              >
                <Plus size={12} />
                Add
              </button>
            </div>

            {addingEntry && (
              <form
                onSubmit={submitCodexForm}
                className="p-2.5 space-y-2 modal-enter"
                style={{
                  backgroundColor: 'var(--bg)',
                  border: '1px solid var(--line-strong)',
                  borderRadius: 'var(--r-sm)',
                }}
              >
                <input
                  type="text"
                  autoFocus
                  value={formName}
                  onChange={(e) => setFormName(e.target.value)}
                  placeholder={codexTab === 'character' ? 'Character name' : codexTab === 'inventory' ? 'Item name' : 'Title'}
                  className="field-input !text-[12.5px] !py-1.5"
                />
                <textarea
                  rows={2}
                  value={formSummary}
                  onChange={(e) => setFormSummary(e.target.value)}
                  placeholder="Role, status, notes..."
                  className="field-input !text-[12px] resize-y"
                />
                <textarea
                  rows={2}
                  value={formAppearance}
                  onChange={(e) => setFormAppearance(e.target.value)}
                  placeholder={
                    codexTab === 'character'
                      ? 'Visual DNA for images (hair, eyes, face, scar, outfit...)'
                      : 'Visual description (optional)'
                  }
                  className="field-input !text-[12px] resize-y"
                />
                {codexTab === 'inventory' && (
                  <div className="flex items-center gap-3">
                    <label className="flex items-center gap-1.5 text-[11.5px]" style={{ color: 'var(--ink-soft)' }}>
                      Qty
                      <input
                        type="number"
                        min={0}
                        value={formQty}
                        onChange={(e) => setFormQty(e.target.value)}
                        className="field-input !w-14 !py-1 !px-1.5 !text-[12px] tabular-nums"
                      />
                    </label>
                    <label className="flex items-center gap-1.5 text-[11.5px] cursor-pointer" style={{ color: 'var(--ink-soft)' }}>
                      <input
                        type="checkbox"
                        checked={formEquipped}
                        onChange={(e) => setFormEquipped(e.target.checked)}
                      />
                      Equipped
                    </label>
                  </div>
                )}
                <label className="flex items-center gap-1.5 text-[11.5px] cursor-pointer" style={{ color: 'var(--ink-soft)' }}>
                  <input
                    type="checkbox"
                    checked={formPinned}
                    onChange={(e) => setFormPinned(e.target.checked)}
                  />
                  Pin in context & default scenes
                </label>
                <div className="flex items-center gap-1.5 pt-1">
                  <button type="submit" className="btn-primary !py-1.5 !px-3 !text-[12px] flex-1">
                    {editingEntryId ? 'Update' : 'Save'}
                  </button>
                  <button type="button" onClick={resetCodexForm} className="btn-secondary !py-1.5 !px-3 !text-[12px]">
                    Cancel
                  </button>
                </div>
              </form>
            )}

            {activeTabEntries.length === 0 && !addingEntry ? (
              <div
                className="p-3 text-[12px] leading-relaxed"
                style={{
                  backgroundColor: 'var(--bg)',
                  border: '1px dashed var(--line-strong)',
                  borderRadius: 'var(--r-sm)',
                  color: 'var(--muted)',
                }}
              >
                {codexTab === 'character'
                  ? 'No characters yet. Add characters with visual traits & reference portraits for consistent scene art.'
                  : codexTab === 'inventory'
                    ? 'Inventory is empty. Items are auto-tracked when Auto-track is on, or add them manually.'
                    : `No ${codexTab} entries yet.`}
              </div>
            ) : (
              <div className="space-y-2">
                {activeTabEntries.map((entry) => {
                  const isGenPortrait = generatingPortraitIds.has(entry.id);
                  const qty = Number(entry.attributes?.qty ?? 1);
                  const equipped = Boolean(entry.attributes?.equipped);
                  return (
                    <div
                      key={entry.id}
                      className="p-2.5 space-y-2 transition-colors"
                      style={{
                        backgroundColor: 'var(--bg)',
                        border: '1px solid var(--line)',
                        borderRadius: 'var(--r-md)',
                      }}
                    >
                      <div className="flex items-start gap-2.5">
                        {codexTab === 'character' && (
                          <div
                            className="w-11 h-14 shrink-0 overflow-hidden flex items-center justify-center relative"
                            style={{
                              backgroundColor: 'var(--surface-inset)',
                              border: '1px solid var(--line-strong)',
                              borderRadius: 'var(--r-sm)',
                            }}
                          >
                            {isGenPortrait ? (
                              <div className="w-full h-full mono-shimmer" />
                            ) : entry.reference_image_url ? (
                              <img
                                src={entry.reference_image_url}
                                alt={entry.name}
                                className="w-full h-full object-cover"
                              />
                            ) : (
                              <span className="font-mono-code text-[11px]" style={{ color: 'var(--muted)' }}>
                                {initialsOf(entry.name)}
                              </span>
                            )}
                          </div>
                        )}

                        <div className="min-w-0 flex-1">
                          <div className="flex items-center justify-between gap-1">
                            <span className="text-[13px] font-medium truncate" style={{ color: 'var(--ink)' }}>
                              {entry.name}
                            </span>
                            <div className="flex items-center gap-0.5 shrink-0">
                              <button
                                type="button"
                                className="btn-icon !w-6 !h-6"
                                onClick={() => void onUpdateCodexEntry(entry.id, { pinned: !entry.pinned })}
                                title={entry.pinned ? 'Unpin' : 'Pin'}
                                aria-label={entry.pinned ? `Unpin ${entry.name}` : `Pin ${entry.name}`}
                                style={entry.pinned ? { color: 'var(--ink)' } : undefined}
                              >
                                <Pin size={11} />
                              </button>
                              <button
                                type="button"
                                className="btn-icon !w-6 !h-6"
                                onClick={() => startEditEntry(entry)}
                                title="Edit"
                                aria-label={`Edit ${entry.name}`}
                              >
                                <Pencil size={11} />
                              </button>
                              <button
                                type="button"
                                className="btn-icon !w-6 !h-6"
                                onClick={() => void onDeleteCodexEntry(entry.id)}
                                title="Delete"
                                aria-label={`Delete ${entry.name}`}
                              >
                                <Trash2 size={11} />
                              </button>
                            </div>
                          </div>

                          {entry.summary && (
                            <p className="text-[11.5px] leading-snug mt-0.5" style={{ color: 'var(--ink-soft)' }}>
                              {entry.summary}
                            </p>
                          )}

                          {entry.appearance && (
                            <p
                              className="text-[11px] leading-snug mt-1 px-1.5 py-1 font-mono-code"
                              style={{
                                backgroundColor: 'var(--surface)',
                                border: '1px solid var(--line)',
                                borderRadius: '3px',
                                color: 'var(--muted)',
                              }}
                            >
                              {entry.appearance}
                            </p>
                          )}
                        </div>
                      </div>

                      {codexTab === 'character' && (
                        <div className="flex items-center gap-1.5 pt-0.5">
                          <button
                            type="button"
                            disabled={isGenPortrait}
                            onClick={() => void onGeneratePortrait(entry.id)}
                            className="btn-secondary !py-1 !px-2 !text-[11px] flex-1"
                          >
                            <Sparkles size={11} />
                            {isGenPortrait ? 'Rendering...' : entry.reference_image_url ? 'Regen portrait' : 'Gen portrait'}
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              uploadTargetEntryRef.current = entry.id;
                              uploadInputRef.current?.click();
                            }}
                            className="btn-secondary !py-1 !px-2 !text-[11px]"
                            title="Upload canonical reference face image"
                          >
                            <Upload size={11} />
                            Ref
                          </button>
                        </div>
                      )}

                      {codexTab === 'inventory' && (
                        <div className="flex items-center justify-between gap-2 pt-0.5">
                          <div className="inline-flex items-center gap-1">
                            <button
                              type="button"
                              className="btn-secondary !py-0.5 !px-1.5 !text-[11px]"
                              onClick={() =>
                                void onUpdateCodexEntry(entry.id, {
                                  attributes: { ...entry.attributes, qty: Math.max(0, qty - 1) },
                                })
                              }
                              aria-label={`Decrease ${entry.name} quantity`}
                            >
                              −
                            </button>
                            <span className="font-mono-code text-[11.5px] px-1 tabular-nums" style={{ color: 'var(--ink)' }}>
                              ×{qty}
                            </span>
                            <button
                              type="button"
                              className="btn-secondary !py-0.5 !px-1.5 !text-[11px]"
                              onClick={() =>
                                void onUpdateCodexEntry(entry.id, {
                                  attributes: { ...entry.attributes, qty: qty + 1 },
                                })
                              }
                              aria-label={`Increase ${entry.name} quantity`}
                            >
                              +
                            </button>
                          </div>
                          <button
                            type="button"
                            onClick={() =>
                              void onUpdateCodexEntry(entry.id, {
                                attributes: { ...entry.attributes, equipped: !equipped },
                              })
                            }
                            className="px-2 py-0.5 text-[11px] font-medium cursor-pointer transition-colors"
                            style={{
                              backgroundColor: equipped ? 'var(--action)' : 'var(--surface)',
                              color: equipped ? 'var(--action-ink)' : 'var(--muted)',
                              border: '1px solid var(--line-strong)',
                              borderRadius: 'var(--r-sm)',
                            }}
                          >
                            {equipped ? 'Equipped' : 'Stored'}
                          </button>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </>
        )}
      </div>
    </aside>
  );

  return (
    <div className="flex flex-1 min-w-0 h-full overflow-hidden relative" style={{ backgroundColor: 'var(--bg)' }}>
      {/* Main Story Column */}
      <div className="flex flex-col flex-1 min-w-0 h-full overflow-hidden">
        {/* Header Bar */}
        <div
          className="h-11 px-4 flex items-center justify-between gap-2 shrink-0"
          style={{ borderBottom: '1px solid var(--line)' }}
        >
          <div className="flex items-center gap-2 min-w-0">
            <h1 className="text-[14.5px] font-medium truncate m-0" style={{ color: 'var(--ink)' }}>
              {sessionTitle || '???'}
            </h1>
            <span
              className="hidden sm:inline font-mono-code text-[11px] px-1.5 py-0.5 shrink-0"
              style={{
                backgroundColor: 'var(--surface)',
                border: '1px solid var(--line)',
                borderRadius: '3px',
                color: 'var(--muted)',
              }}
            >
              story chat · no tools
            </span>
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            <span
              className="hidden md:inline-flex items-center gap-1 font-mono-code text-[11px] px-2 py-0.5 tabular-nums"
              style={{
                backgroundColor: 'var(--surface)',
                border: '1px solid var(--line)',
                borderRadius: 'var(--r-sm)',
                color: 'var(--muted)',
              }}
            >
              {characters.length} chars · {inventoryItems.length} items
            </span>

            <button
              type="button"
              onClick={() =>
                sessionId && void onUpdateSettings({ auto_track_memory: !settings.auto_track_memory })
              }
              disabled={!sessionId}
              className="hidden sm:inline-flex items-center gap-1.5 px-2 py-1 text-[11.5px] font-medium cursor-pointer transition-colors"
              style={{
                backgroundColor: settings.auto_track_memory ? 'var(--surface-raised)' : 'var(--surface)',
                border: '1px solid var(--line)',
                borderRadius: 'var(--r-sm)',
                color: settings.auto_track_memory ? 'var(--ink)' : 'var(--muted)',
              }}
              title="Automatically update Story Codex after each turn"
            >
              <Layers size={12} />
              Auto-track
            </button>

            <button
              type="button"
              onClick={() => setCodexOpen((v) => !v)}
              className="btn-secondary !py-1 !px-2.5 !text-[12px]"
              aria-expanded={codexOpen}
              aria-label="Toggle Story Codex"
            >
              <BookOpen size={13} />
              <span>Codex</span>
            </button>
          </div>
        </div>

        {/* Scrollable Story Stream */}
        <div
          ref={scrollRef}
          onScroll={() => {
            const el = scrollRef.current;
            if (!el) return;
            isNearBottomRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 110;
          }}
          className="flex-1 overflow-y-auto px-4 sm:px-6 py-5"
        >
          <div className="max-w-[780px] mx-auto space-y-5">
            {messages.length === 0 ? (
              <div className="py-10 sm:py-16 space-y-8 view-fade-in">
                <div className="space-y-2 text-center">
                  <div
                    className="inline-flex items-center justify-center font-mono-code text-[22px] tracking-[0.18em] px-4 py-1.5"
                    style={{
                      backgroundColor: 'var(--surface)',
                      border: '1px solid var(--line-strong)',
                      borderRadius: 'var(--r-sm)',
                      color: 'var(--ink)',
                    }}
                  >
                    ???
                  </div>
                  <h2 className="text-[20px] font-medium tracking-[-0.02em]" style={{ color: 'var(--ink)' }}>
                    Interactive story chat
                  </h2>
                  <p className="text-[13.5px] max-w-[460px] mx-auto" style={{ color: 'var(--muted)' }}>
                    Pure narrative without harness tools. Track characters and inventory inside the isolated Codex,
                    then illustrate any chat bubble with consistent character faces.
                  </p>
                </div>

                {!gpuConnected && (
                  <div
                    className="max-w-[520px] mx-auto p-3 flex items-center justify-between gap-3 text-[12.5px]"
                    style={{
                      backgroundColor: 'var(--surface)',
                      border: '1px solid var(--line-strong)',
                      borderRadius: 'var(--r-md)',
                      color: 'var(--muted)',
                    }}
                  >
                    <span>Connect your Colab GPU bridge to start chatting and generating scenes.</span>
                    <button type="button" onClick={onOpenCompute} className="btn-secondary !py-1 !px-2.5 !text-[12px] shrink-0">
                      Compute
                    </button>
                  </div>
                )}

                <div className="grid sm:grid-cols-3 gap-2.5">
                  {STARTER_CAMPAIGNS.map((starter) => (
                    <button
                      key={starter.title}
                      type="button"
                      onClick={() => void startCampaign(starter)}
                      className="interactive-card p-3.5 text-left flex flex-col gap-1.5 cursor-pointer"
                    >
                      <span className="text-[13.5px] font-medium" style={{ color: 'var(--ink)' }}>
                        {starter.title}
                      </span>
                      <span className="text-[12px] leading-relaxed" style={{ color: 'var(--muted)' }}>
                        {starter.detail}
                      </span>
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map((msg) => {
                const isUser = msg.role === 'user';
                const images = msg.images ?? [];
                const isIllustrating = illustratingMsgIds.has(msg.id);
                const selectedIdx = Math.min(activeTakeIdx[msg.id] ?? Math.max(0, images.length - 1), Math.max(0, images.length - 1));
                const currentImg = images[selectedIdx] ?? null;
                const isEditing = editingMsgId === msg.id;
                const isTempId = msg.id.startsWith('user-') || msg.id.startsWith('assistant-');

                return (
                  <article
                    key={msg.id}
                    className={`bubble-enter group flex flex-col gap-2 ${isUser ? 'items-end' : 'items-start'}`}
                  >
                    <div
                      className={`w-full ${isUser ? 'max-w-[82%] sm:max-w-[74%]' : 'max-w-full'} p-3.5 sm:p-4`}
                      style={{
                        backgroundColor: isUser ? 'var(--surface-raised)' : 'var(--surface)',
                        border: `1px solid ${isUser ? 'var(--line-strong)' : 'var(--line)'}`,
                        borderRadius: 'var(--r-md)',
                      }}
                    >
                      {/* Role meta line */}
                      <div className="flex items-center justify-between gap-2 mb-1.5">
                        <span className="font-mono-code text-[11px]" style={{ color: 'var(--muted)' }}>
                          {isUser ? 'You' : 'Storyteller'}
                        </span>
                        {msg.meta?.elapsed_s && !msg.isStreaming && (
                          <span className="font-mono-code text-[10.5px] tabular-nums" style={{ color: 'var(--muted)' }}>
                            {msg.meta.elapsed_s}s
                          </span>
                        )}
                      </div>

                      {/* Thinking accordion if present */}
                      {msg.thinking && (
                        <details className="mb-2.5">
                          <summary className="cursor-pointer font-mono-code text-[11px]" style={{ color: 'var(--muted)' }}>
                            Story beats / reasoning ({msg.thinking.length} chars)
                          </summary>
                          <div
                            className="mt-1.5 p-2 text-[12px] font-mono-code whitespace-pre-wrap max-h-[200px] overflow-y-auto"
                            style={{
                              backgroundColor: 'var(--surface-inset)',
                              border: '1px solid var(--line)',
                              borderRadius: 'var(--r-sm)',
                              color: 'var(--muted)',
                            }}
                          >
                            {msg.thinking}
                          </div>
                        </details>
                      )}

                      {/* Content or Inline Editor */}
                      {isEditing ? (
                        <div className="space-y-2">
                          <textarea
                            rows={3}
                            value={editingText}
                            onChange={(e) => setEditingText(e.target.value)}
                            className="field-input !text-[13.5px]"
                          />
                          <div className="flex items-center gap-1.5 justify-end">
                            <button
                              type="button"
                              onClick={() => setEditingMsgId(null)}
                              className="btn-secondary !py-1 !px-2.5 !text-[12px]"
                            >
                              Cancel
                            </button>
                            <button
                              type="button"
                              onClick={async () => {
                                const text = editingText.trim();
                                setEditingMsgId(null);
                                if (text) await onEditAndResend(msg.id, text);
                              }}
                              className="btn-primary !py-1 !px-2.5 !text-[12px]"
                            >
                              Save & resend
                            </button>
                          </div>
                        </div>
                      ) : msg.content ? (
                        <div className="harness-prose">
                          <MarkdownContent content={msg.content} />
                        </div>
                      ) : msg.isStreaming ? (
                        <div className="font-mono-code text-[12px]" style={{ color: 'var(--muted)' }}>
                          {msg.statusText || 'Weaving scene...'}
                        </div>
                      ) : msg.error ? (
                        <div className="text-[13px]" style={{ color: 'var(--ink)' }}>
                          {msg.error}
                        </div>
                      ) : null}

                      {/* Inline Bubble Image Stage */}
                      {(isIllustrating || currentImg) && (
                        <div
                          className="mt-3 pt-3 space-y-2"
                          style={{ borderTop: '1px solid var(--line)' }}
                        >
                          {isIllustrating && (
                            <div
                              className="w-full h-[220px] sm:h-[260px] flex flex-col items-center justify-center gap-2 mono-shimmer"
                              style={{
                                border: '1px solid var(--line)',
                                borderRadius: 'var(--r-sm)',
                              }}
                            >
                              <Sparkles size={16} style={{ color: 'var(--ink)' }} />
                              <span className="font-mono-code text-[11.5px]" style={{ color: 'var(--ink-soft)' }}>
                                Rendering scene for this beat...
                              </span>
                            </div>
                          )}

                          {currentImg && !isIllustrating && (
                            <div className="image-reveal space-y-1.5">
                              <div className="media-frame relative">
                                <img
                                  src={currentImg.url}
                                  alt={currentImg.prompt || 'Illustrated story beat'}
                                  className="w-full max-h-[460px] object-contain bg-[var(--surface-inset)] block cursor-zoom-in"
                                  onClick={() => setLightboxImage({ img: currentImg, msgId: msg.id })}
                                />
                                {images.length > 1 && (
                                  <div className="absolute bottom-2 right-2 flex items-center gap-1 px-1.5 py-0.5"
                                    style={{
                                      backgroundColor: 'rgba(9, 9, 11, 0.82)',
                                      border: '1px solid rgba(255,255,255,0.2)',
                                      borderRadius: 'var(--r-sm)',
                                      color: '#f4f4f5',
                                    }}
                                  >
                                    <button
                                      type="button"
                                      onClick={() =>
                                        setActiveTakeIdx((prev) => ({
                                          ...prev,
                                          [msg.id]: (selectedIdx - 1 + images.length) % images.length,
                                        }))
                                      }
                                      className="p-0.5 cursor-pointer"
                                      aria-label="Previous image take"
                                    >
                                      <ChevronLeft size={13} />
                                    </button>
                                    <span className="font-mono-code text-[11px] tabular-nums">
                                      {selectedIdx + 1}/{images.length}
                                    </span>
                                    <button
                                      type="button"
                                      onClick={() =>
                                        setActiveTakeIdx((prev) => ({
                                          ...prev,
                                          [msg.id]: (selectedIdx + 1) % images.length,
                                        }))
                                      }
                                      className="p-0.5 cursor-pointer"
                                      aria-label="Next image take"
                                    >
                                      <ChevronRight size={13} />
                                    </button>
                                  </div>
                                )}
                              </div>

                              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                                <div className="flex flex-wrap items-center gap-1.5">
                                  <span
                                    className="font-mono-code px-1.5 py-0.5"
                                    style={{
                                      backgroundColor: 'var(--surface-inset)',
                                      border: '1px solid var(--line)',
                                      borderRadius: '3px',
                                      color: 'var(--ink-soft)',
                                    }}
                                  >
                                    {currentImg.consistency_mode === 'omni' ? 'Omni refs' : 'DNA prompt'}
                                  </span>
                                  {currentImg.character_names && currentImg.character_names.length > 0 && (
                                    <span className="font-mono-code" style={{ color: 'var(--muted)' }}>
                                      Cast: {currentImg.character_names.join(', ')}
                                    </span>
                                  )}
                                  {currentImg.seed !== undefined && currentImg.seed !== null && (
                                    <span className="font-mono-code tabular-nums" style={{ color: 'var(--muted)' }}>
                                      seed {currentImg.seed}
                                    </span>
                                  )}
                                </div>

                                <div className="flex items-center gap-1 relative">
                                  {characters.length > 0 && (
                                    <button
                                      type="button"
                                      className="btn-secondary !py-0.5 !px-1.5 !text-[10.5px]"
                                      onClick={() =>
                                        setPromoteMenuImg((cur) => (cur === currentImg.path ? null : currentImg.path))
                                      }
                                      title="Use this image as a character's canonical reference portrait"
                                    >
                                      <Pin size={10} />
                                      Use as ref
                                    </button>
                                  )}
                                  {promoteMenuImg === currentImg.path && (
                                    <div
                                      className="absolute right-0 bottom-7 z-20 min-w-[160px] p-1 space-y-0.5 modal-enter"
                                      style={{
                                        backgroundColor: 'var(--surface)',
                                        border: '1px solid var(--line-strong)',
                                        borderRadius: 'var(--r-sm)',
                                      }}
                                    >
                                      {characters.map((ch) => (
                                        <button
                                          key={ch.id}
                                          type="button"
                                          className="w-full text-left px-2 py-1 text-[11.5px] cursor-pointer hover:bg-[var(--surface-raised)]"
                                          style={{ color: 'var(--ink)', borderRadius: '3px' }}
                                          onClick={() => {
                                            setPromoteMenuImg(null);
                                            void onPromoteBubbleImage(ch.id, currentImg.path);
                                          }}
                                        >
                                          Pin for {ch.name}
                                        </button>
                                      ))}
                                    </div>
                                  )}
                                  <button
                                    type="button"
                                    className="btn-icon !w-6 !h-6"
                                    onClick={() => void onIllustrateBubble(msg.id, { use_reference_images: true })}
                                    title="Generate another take"
                                    aria-label="Generate another image take"
                                  >
                                    <RefreshCw size={11} />
                                  </button>
                                  <button
                                    type="button"
                                    className="btn-icon !w-6 !h-6"
                                    onClick={() => setLightboxImage({ img: currentImg, msgId: msg.id })}
                                    title="Expand image"
                                    aria-label="Expand image"
                                  >
                                    <Maximize2 size={11} />
                                  </button>
                                  <button
                                    type="button"
                                    className="btn-icon !w-6 !h-6"
                                    onClick={() =>
                                      void onDeleteBubbleImage(msg.id, currentImg.id || currentImg.path)
                                    }
                                    title="Remove image from bubble"
                                    aria-label="Remove image from bubble"
                                  >
                                    <Trash2 size={11} />
                                  </button>
                                </div>
                              </div>
                            </div>
                          )}
                        </div>
                      )}

                      {/* Per-Bubble Action Bar */}
                      {!msg.isStreaming && msg.content && !isEditing && (
                        <div className="mt-2.5 pt-2 flex flex-wrap items-center gap-1" style={{ borderTop: '1px solid var(--line)' }}>
                          <button
                            type="button"
                            disabled={isIllustrating || isTempId}
                            onClick={() => void onIllustrateBubble(msg.id)}
                            className="btn-secondary !py-1 !px-2 !text-[11.5px]"
                            title={isTempId ? 'Waiting for message to save...' : 'Generate scene image for this chat bubble'}
                          >
                            <ImageIcon size={12} />
                            <span>{isIllustrating ? 'Rendering...' : 'Illustrate'}</span>
                          </button>

                          <button
                            type="button"
                            disabled={isIllustrating || isTempId}
                            onClick={() => openSceneOptions(msg.id)}
                            className="btn-icon !w-7 !h-7"
                            title="Scene options (characters, aspect ratio, custom direction)"
                            aria-label="Scene options"
                          >
                            <ChevronDown size={13} />
                          </button>

                          <button
                            type="button"
                            className="btn-icon !w-7 !h-7"
                            onClick={() => {
                              void navigator.clipboard.writeText(msg.content);
                              setCopiedId(msg.id);
                              setTimeout(() => setCopiedId((cur) => (cur === msg.id ? null : cur)), 1400);
                            }}
                            title="Copy text"
                            aria-label="Copy message"
                          >
                            {copiedId === msg.id ? <Check size={12} /> : <Copy size={12} />}
                          </button>

                          {isUser && !isTempId && (
                            <button
                              type="button"
                              className="btn-icon !w-7 !h-7"
                              onClick={() => {
                                setEditingMsgId(msg.id);
                                setEditingText(msg.content);
                              }}
                              title="Edit and resend"
                              aria-label="Edit message"
                            >
                              <Pencil size={12} />
                            </button>
                          )}

                          {!isUser && !isTempId && (
                            <button
                              type="button"
                              className="btn-icon !w-7 !h-7"
                              onClick={() => void onRegenerate(msg.id)}
                              title="Regenerate reply"
                              aria-label="Regenerate reply"
                            >
                              <RefreshCw size={12} />
                            </button>
                          )}
                        </div>
                      )}

                      {/* Inline Scene Options Popover */}
                      {scenePopoverMsgId === msg.id && (
                        <div
                          className="mt-2 p-2.5 space-y-2.5 modal-enter"
                          style={{
                            backgroundColor: 'var(--bg)',
                            border: '1px solid var(--line-strong)',
                            borderRadius: 'var(--r-sm)',
                          }}
                        >
                          <div className="flex items-center justify-between">
                            <span className="text-[11.5px] font-medium" style={{ color: 'var(--ink)' }}>
                              Illustrate options
                            </span>
                            <button
                              type="button"
                              className="btn-icon !w-6 !h-6"
                              onClick={() => setScenePopoverMsgId(null)}
                              aria-label="Close scene options"
                            >
                              <X size={12} />
                            </button>
                          </div>

                          {characters.length > 0 && (
                            <div className="space-y-1">
                              <div className="text-[11px]" style={{ color: 'var(--muted)' }}>
                                Lock characters in frame:
                              </div>
                              <div className="flex flex-wrap gap-1">
                                {characters.map((ch) => {
                                  const picked = sceneCharIds.includes(ch.id);
                                  return (
                                    <button
                                      key={ch.id}
                                      type="button"
                                      onClick={() =>
                                        setSceneCharIds((prev) =>
                                          prev.includes(ch.id)
                                            ? prev.filter((id) => id !== ch.id)
                                            : [...prev, ch.id],
                                        )
                                      }
                                      className="px-2 py-0.5 text-[11px] cursor-pointer transition-colors"
                                      style={{
                                        backgroundColor: picked ? 'var(--action)' : 'var(--surface)',
                                        color: picked ? 'var(--action-ink)' : 'var(--muted)',
                                        border: '1px solid var(--line-strong)',
                                        borderRadius: 'var(--r-sm)',
                                      }}
                                    >
                                      {ch.name}
                                      {ch.reference_image_path ? ' • ref' : ''}
                                    </button>
                                  );
                                })}
                              </div>
                            </div>
                          )}

                          <div className="flex flex-wrap items-center gap-2">
                            <div className="inline-flex items-center gap-0.5 p-0.5"
                              style={{
                                backgroundColor: 'var(--surface)',
                                border: '1px solid var(--line)',
                                borderRadius: 'var(--r-sm)',
                              }}
                            >
                              {ASPECT_OPTIONS.map((ar) => (
                                <button
                                  key={ar}
                                  type="button"
                                  onClick={() => setSceneAspect(ar)}
                                  className="px-1.5 py-0.5 text-[11px] font-mono-code cursor-pointer"
                                  style={{
                                    backgroundColor: sceneAspect === ar ? 'var(--surface-raised)' : 'transparent',
                                    color: sceneAspect === ar ? 'var(--ink)' : 'var(--muted)',
                                    borderRadius: '3px',
                                  }}
                                >
                                  {ar}
                                </button>
                              ))}
                            </div>

                            <label className="inline-flex items-center gap-1.5 text-[11px] cursor-pointer" style={{ color: 'var(--ink-soft)' }}>
                              <input
                                type="checkbox"
                                checked={sceneUseRefs}
                                onChange={(e) => setSceneUseRefs(e.target.checked)}
                              />
                              Use portrait refs (Omni)
                            </label>
                          </div>

                          <input
                            type="text"
                            value={sceneCustomPrompt}
                            onChange={(e) => setSceneCustomPrompt(e.target.value)}
                            placeholder="Optional framing/mood note (prefix 'raw:' to override prompt)"
                            className="field-input !text-[12px] !py-1.5"
                          />

                          <button
                            type="button"
                            className="btn-primary w-full !py-1.5 !text-[12px]"
                            onClick={async () => {
                              setScenePopoverMsgId(null);
                              await onIllustrateBubble(msg.id, {
                                custom_prompt: sceneCustomPrompt.trim() || undefined,
                                character_ids: sceneCharIds.length > 0 ? sceneCharIds : undefined,
                                use_reference_images: sceneUseRefs,
                                aspect_ratio: sceneAspect,
                              });
                            }}
                          >
                            <Sparkles size={12} />
                            Generate scene
                          </button>
                        </div>
                      )}
                    </div>
                  </article>
                );
              })
            )}
          </div>
        </div>

        {/* Clean Pure-Chat Composer */}
        <div
          className="px-4 sm:px-6 pb-4 pt-2 shrink-0"
          style={{ borderTop: '1px solid var(--line)', backgroundColor: 'var(--bg)' }}
        >
          <div className="max-w-[780px] mx-auto space-y-2">
            {showParams && (
              <div
                className="p-2.5 flex flex-wrap items-center gap-4 text-[12px] modal-enter"
                style={{
                  backgroundColor: 'var(--surface)',
                  border: '1px solid var(--line)',
                  borderRadius: 'var(--r-sm)',
                }}
              >
                <label className="flex items-center gap-2" style={{ color: 'var(--ink-soft)' }}>
                  Temp
                  <input
                    type="range"
                    min={0.1}
                    max={1.5}
                    step={0.05}
                    value={temperature}
                    onChange={(e) => onTemperatureChange(parseFloat(e.target.value))}
                  />
                  <span className="font-mono-code tabular-nums w-8">{temperature.toFixed(2)}</span>
                </label>
                <label className="flex items-center gap-2" style={{ color: 'var(--ink-soft)' }}>
                  Max tokens
                  <input
                    type="number"
                    min={128}
                    max={8192}
                    step={128}
                    value={maxTokens}
                    onChange={(e) => {
                      const v = parseInt(e.target.value, 10);
                      if (Number.isFinite(v) && v >= 128) onMaxTokensChange(v);
                    }}
                    className="field-input !w-20 !py-0.5 !px-1.5 !text-[12px] font-mono-code tabular-nums"
                  />
                </label>
              </div>
            )}

            <div
              className="flex flex-col gap-2 p-2.5"
              style={{
                backgroundColor: 'var(--surface)',
                border: '1px solid var(--line-strong)',
                borderRadius: 'var(--r-md)',
              }}
            >
              <textarea
                ref={textareaRef}
                rows={1}
                value={draft}
                onChange={(e) => setDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    void handleSubmit();
                  }
                }}
                placeholder="Describe your action, dialogue, or next story beat..."
                className="w-full bg-transparent border-0 resize-none focus:outline-none text-[14px] leading-relaxed"
                style={{ color: 'var(--ink)', maxHeight: '170px' }}
              />
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    onClick={onToggleThinking}
                    className="inline-flex items-center gap-1 px-2 py-1 text-[11.5px] font-medium cursor-pointer transition-colors"
                    style={{
                      backgroundColor: enableThinking ? 'var(--surface-raised)' : 'transparent',
                      border: `1px solid ${enableThinking ? 'var(--line-strong)' : 'var(--line)'}`,
                      borderRadius: 'var(--r-sm)',
                      color: enableThinking ? 'var(--ink)' : 'var(--muted)',
                    }}
                    title="Toggle reasoning"
                  >
                    <Brain size={12} />
                    Think
                  </button>
                  <button
                    type="button"
                    onClick={() => setShowParams((v) => !v)}
                    className="btn-icon !w-7 !h-7"
                    title="Sampling settings"
                    aria-label="Sampling settings"
                  >
                    <SlidersHorizontal size={13} />
                  </button>
                </div>

                {isStreaming ? (
                  <button
                    type="button"
                    onClick={onStopStreaming}
                    className="btn-secondary !py-1.5 !px-3 !text-[12px]"
                  >
                    <Square size={12} />
                    Stop
                  </button>
                ) : (
                  <button
                    type="button"
                    disabled={!draft.trim()}
                    onClick={() => void handleSubmit()}
                    className="btn-primary !py-1.5 !px-3 !text-[12px]"
                    aria-label="Send story message"
                  >
                    <ArrowUp size={14} />
                    Send
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Smooth Animated Right Codex Drawer */}
      {isMobile ? (
        <>
          <div
            aria-hidden="true"
            onClick={() => setCodexOpen(false)}
            className="drawer-backdrop"
            style={{
              opacity: codexOpen ? 1 : 0,
              pointerEvents: codexOpen ? 'auto' : 'none',
            }}
          />
          <div
            className="drawer-shell-mobile-right"
            aria-hidden={!codexOpen}
            inert={!codexOpen ? true : undefined}
            style={{
              transform: codexOpen ? 'translateX(0)' : 'translateX(100%)',
              opacity: codexOpen ? 1 : 0.92,
              pointerEvents: codexOpen ? 'auto' : 'none',
            }}
          >
            {codexContent}
          </div>
        </>
      ) : (
        <div
          className="drawer-shell-desktop"
          aria-hidden={!codexOpen}
          inert={!codexOpen ? true : undefined}
          style={{
            width: codexOpen ? '340px' : '0px',
            opacity: codexOpen ? 1 : 0,
            pointerEvents: codexOpen ? 'auto' : 'none',
          }}
        >
          <div
            className="drawer-inner-right"
            style={{
              width: '340px',
              transform: codexOpen ? 'translateX(0)' : 'translateX(16px)',
            }}
          >
            {codexContent}
          </div>
        </div>
      )}

      {/* Fullscreen Monochrome Lightbox */}
      {lightboxImage && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center p-4"
          style={{ backgroundColor: 'rgba(0, 0, 0, 0.88)' }}
          onClick={() => setLightboxImage(null)}
          role="dialog"
          aria-modal="true"
          aria-label="Scene image preview"
        >
          <div
            className="modal-enter max-w-[920px] w-full max-h-[90vh] flex flex-col overflow-hidden"
            style={{
              backgroundColor: 'var(--surface)',
              border: '1px solid var(--line-strong)',
              borderRadius: 'var(--r-md)',
            }}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between px-3.5 py-2" style={{ borderBottom: '1px solid var(--line)' }}>
              <span className="font-mono-code text-[11.5px]" style={{ color: 'var(--muted)' }}>
                {lightboxImage.img.consistency_mode === 'omni' ? 'Omni multi-reference' : 'DNA prompt'}
                {lightboxImage.img.character_names?.length
                  ? ` · ${lightboxImage.img.character_names.join(', ')}`
                  : ''}
              </span>
              <div className="flex items-center gap-1">
                <a
                  href={lightboxImage.img.url}
                  download={lightboxImage.img.filename || 'scene.png'}
                  className="btn-icon !w-7 !h-7"
                  title="Download PNG"
                >
                  <Download size={13} />
                </a>
                <button
                  type="button"
                  onClick={() => setLightboxImage(null)}
                  className="btn-icon !w-7 !h-7"
                  aria-label="Close lightbox"
                >
                  <X size={14} />
                </button>
              </div>
            </div>
            <div className="flex-1 overflow-auto p-3 flex items-center justify-center bg-[var(--surface-inset)]">
              <img
                src={lightboxImage.img.url}
                alt={lightboxImage.img.prompt || 'Scene'}
                className="max-h-[65vh] max-w-full object-contain"
              />
            </div>
            {lightboxImage.img.prompt && (
              <div
                className="px-3.5 py-2.5 text-[11.5px] font-mono-code leading-relaxed max-h-[120px] overflow-y-auto"
                style={{ borderTop: '1px solid var(--line)', color: 'var(--muted)' }}
              >
                {lightboxImage.img.prompt}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
