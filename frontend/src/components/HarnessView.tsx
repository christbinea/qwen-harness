import { useEffect, useMemo, useRef, useState, type ClipboardEvent, type DragEvent } from 'react';
import {
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  BookMarked,
  Brain,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Download,
  File as FileIcon,
  Folder,
  GitFork,
  Image as ImageIcon,
  Minimize2,
  Paperclip,
  Pencil,
  Pin,
  Play,
  RotateCcw,
  RefreshCw,
  Search,
  SlidersHorizontal,
  Square,
  Wrench,
  X,
} from 'lucide-react';
import type {
  ChatMessage,
  ContextUsage,
  FileTreeNode,
  GpuStatus,
  HarnessMode,
  MessageAttachment,
  PendingApproval,
  SessionPlan,
  SkillInfo,
  UiExperience,
  WorkflowInfo,
} from '../types';
import { getRawFileUrl, getSessionExportUrl, isImagePath } from '../api';
import { MarkdownContent } from './MarkdownContent';
import { ToolCallCard } from './ToolCallCard';
import { extractDroppedFiles } from '../utils';

interface HarnessViewProps {
  sessionId: string | null;
  sessionTitle: string;
  messages: ChatMessage[];
  isStreaming: boolean;
  pendingApproval: PendingApproval | null;
  attachments: MessageAttachment[];
  onAttachFile: (att: MessageAttachment) => void;
  onRemoveAttachment: (path: string) => void;
  onUploadAndAttach: (entries: Array<{ file: File; relativePath: string }>) => Promise<void>;
  enableThinking: boolean;
  onToggleThinking: () => void;
  useTools: boolean;
  onToggleTools: () => void;
  useMemory: boolean;
  onToggleMemory: () => void;
  harnessMode: HarnessMode;
  onHarnessModeChange: (mode: HarnessMode) => void;
  temperature: number;
  maxTokens: number;
  maxAgentSteps: number;
  onTemperatureChange: (val: number) => void;
  onMaxTokensChange: (val: number) => void;
  onMaxAgentStepsChange: (val: number) => void;
  onSendMessage: (text: string, opts?: { activeSkills?: string[] }) => Promise<void>;
  onStopStreaming: () => void;
  onApprove: (approved: boolean, approveForSession?: boolean) => Promise<void>;
  onEditAndResend: (messageId: string, newText: string) => Promise<void>;
  onRegenerate: (assistantMessageId: string) => Promise<void>;
  onForkSession: (upToMessageId?: string) => Promise<void>;
  onCompactSession: () => Promise<void>;
  onRestoreCheckpoint: (checkpointId: string) => Promise<void>;
  onRunSlashCommand: (cmd: string, arg: string) => Promise<boolean>;
  plan: SessionPlan | null;
  contextUsage: ContextUsage | null;
  skills: SkillInfo[];
  workflows?: WorkflowInfo[];
  pinnedFiles?: string[];
  onUnpinFile?: (path: string) => void;
  onRunInTerminal?: (command: string) => void;
  onSaveCode?: (relPath: string, code: string) => Promise<void>;
  fileTree: FileTreeNode[];
  onOpenPreview: (relPath: string) => void;
  onOpenFile: (relPath: string) => void;
  onOpenImageInStudio: (path: string, url: string) => void;
  onOpenBrowser: () => void;
  gpuStatus: GpuStatus | null;
  onOpenCompute: () => void;
  workspaceRoot: string;
  uiExperience?: UiExperience;
}

function flattenWorkspacePaths(
  nodes: FileTreeNode[],
  out: Array<{ path: string; name: string; is_dir: boolean }> = [],
) {
  for (const n of nodes) {
    if (n.name === '.harness') continue;
    out.push({ path: n.path, name: n.name, is_dir: n.type === 'directory' });
    if (n.children) flattenWorkspacePaths(n.children, out);
  }
  return out;
}

const STARTER_TASKS = [
  {
    title: 'Build a local site',
    detail: 'Scaffold HTML, CSS, and JS in workspace and preview live.',
    prompt: 'Create a clean portfolio landing page in site/index.html with responsive CSS and open it for preview.',
  },
  {
    title: 'Inspect workspace files',
    detail: 'List project files, read source code, and summarize structure.',
    prompt: 'Inspect the mounted workspace files and summarize what is currently here.',
  },
  {
    title: 'Generate studio imagery',
    detail: 'Run Qwen-Image-2.1 directly from the agent loop.',
    prompt: 'Generate an architectural daylight photograph of a minimalist timber studio desk and save it to the workspace.',
  },
  {
    title: 'Research and remember',
    detail: 'Search the web, inspect pages in Chromium, and store key facts.',
    prompt: 'Search for the latest release notes of FastAPI and save the key highlights into memory.',
  },
];

function ThinkingBlock({
  thinking,
  isStreaming,
}: {
  thinking: string;
  isStreaming?: boolean;
}) {
  const [open, setOpen] = useState(Boolean(isStreaming));

  return (
    <div
      className="my-2 overflow-hidden"
      style={{
        backgroundColor: 'var(--surface-inset)',
        border: '1px solid var(--line)',
        borderRadius: 'var(--r-sm)',
      }}
    >
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className="w-full flex items-center justify-between px-3 py-1.5 text-[12.5px] cursor-pointer"
        style={{ color: 'var(--muted)' }}
      >
        <span className="inline-flex items-center gap-1.5 font-medium">
          {open ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
          <Brain size={13} style={{ color: 'var(--action)' }} />
          <span>{isStreaming ? 'Reasoning' : 'Reasoning trace'}</span>
        </span>
        <span className="font-mono-code text-[11.5px] tabular-nums">
          {thinking.length} chars
        </span>
      </button>
      {open && (
        <div
          className="px-3 py-2 text-[13px] leading-[1.6] whitespace-pre-wrap font-mono-code max-h-[280px] overflow-y-auto"
          style={{
            borderTop: '1px solid var(--line)',
            color: 'var(--muted)',
          }}
        >
          {thinking}
        </div>
      )}
    </div>
  );
}

export function HarnessView({
  sessionId,
  sessionTitle,
  messages,
  isStreaming,
  pendingApproval,
  attachments,
  onAttachFile,
  onRemoveAttachment,
  onUploadAndAttach,
  enableThinking,
  onToggleThinking,
  useTools,
  onToggleTools,
  useMemory,
  onToggleMemory,
  harnessMode,
  onHarnessModeChange,
  temperature,
  maxTokens,
  maxAgentSteps,
  onTemperatureChange,
  onMaxTokensChange,
  onMaxAgentStepsChange,
  onSendMessage,
  onStopStreaming,
  onApprove,
  onEditAndResend,
  onRegenerate,
  onForkSession,
  onCompactSession,
  onRestoreCheckpoint,
  onRunSlashCommand,
  plan,
  contextUsage,
  skills,
  workflows = [],
  pinnedFiles = [],
  onUnpinFile,
  onRunInTerminal,
  onSaveCode,
  fileTree,
  onOpenPreview,
  onOpenFile,
  onOpenImageInStudio,
  onOpenBrowser,
  gpuStatus,
  onOpenCompute,
  workspaceRoot,
  uiExperience = 'full',
}: HarnessViewProps) {
  const isSimple = uiExperience === 'simple';
  const [draft, setDraft] = useState('');
  const [showParams, setShowParams] = useState(false);
  const [composerDragging, setComposerDragging] = useState(false);
  const [approving, setApproving] = useState(false);
  const [planOpen, setPlanOpen] = useState(true);
  const [editingMsgId, setEditingMsgId] = useState<string | null>(null);
  const [editingText, setEditingText] = useState('');
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [selectedSkills, setSelectedSkills] = useState<string[]>([]);
  const [menuIndex, setMenuIndex] = useState(0);
  const [queuedPrompts, setQueuedPrompts] = useState<string[]>([]);
  const [expandedToolMsgs, setExpandedToolMsgs] = useState<Record<string, boolean>>({});
  const [showJumpLatest, setShowJumpLatest] = useState(false);
  const [threadSearchOpen, setThreadSearchOpen] = useState(false);
  const [threadSearchQuery, setThreadSearchQuery] = useState('');
  const wasStreamingRef = useRef(false);
  const isNearBottomRef = useRef(true);

  const scrollRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const attachInputRef = useRef<HTMLInputElement>(null);

  // Smart scroll-lock: auto-scroll only if user is near bottom
  useEffect(() => {
    const el = scrollRef.current;
    if (!el || !isNearBottomRef.current) return;
    el.scrollTop = el.scrollHeight;
  }, [messages, pendingApproval]);

  // Auto-grow composer textarea cleanly
  useEffect(() => {
    const ta = textareaRef.current;
    if (!ta) return;
    ta.style.height = 'auto';
    ta.style.height = `${Math.min(ta.scrollHeight, 180)}px`;
  }, [draft]);

  const slashCommands = useMemo(() => {
    const builtins = [
      { cmd: '/plan', desc: 'Switch to read-only Plan mode' },
      { cmd: '/agent', desc: 'Switch to full Agent mode' },
      { cmd: '/ask', desc: 'Switch to read-only Ask Q&A mode' },
      { cmd: '/compact', desc: 'Compact older conversation turns' },
      { cmd: '/clear', desc: 'Start a fresh thread' },
      { cmd: '/diff', desc: 'Open Changes & Checkpoints drawer' },
      { cmd: '/terminal', desc: 'Open Workspace Terminal drawer' },
      { cmd: '/imagine', desc: 'Jump to Image Studio' },
      { cmd: '/remember', desc: 'Save following note to Memory Vault' },
      { cmd: '/hooks', desc: 'Open Lifecycle Hooks & Rules' },
      { cmd: '/workflows', desc: 'Manage saved slash workflows' },
      { cmd: '/automations', desc: 'Open Scheduled Automations' },
      { cmd: '/export', desc: 'Download current thread as Markdown' },
    ];
    const wfCmds = workflows.map((w) => ({
      cmd: `/${w.name}`,
      desc: `Workflow (${w.mode}): ${w.description.slice(0, 56)}`,
    }));
    const skillCmds = skills.map((s) => ({
      cmd: `/${s.name}`,
      desc: `Attach skill: ${s.description.slice(0, 64)}`,
    }));
    return [...builtins, ...wfCmds, ...skillCmds];
  }, [skills, workflows]);

  const workspaceEntries = useMemo(() => flattenWorkspacePaths(fileTree), [fileTree]);

  const slashMatch = useMemo(() => {
    if (!draft.startsWith('/') || draft.includes('\n')) return null;
    const token = draft.split(/\s+/)[0].toLowerCase();
    if (draft.includes(' ')) return null;
    const list = slashCommands.filter((c) => c.cmd.toLowerCase().startsWith(token));
    return list.length > 0 ? list.slice(0, 8) : null;
  }, [draft, slashCommands]);

  const mentionMatch = useMemo(() => {
    const m = draft.match(/(?:^|\s)@([^\s]*)$/);
    if (!m || slashMatch) return null;
    const q = m[1].toLowerCase();
    const list = workspaceEntries.filter((e) => e.path.toLowerCase().includes(q));
    return list.length > 0 ? { query: m[1], items: list.slice(0, 8) } : null;
  }, [draft, slashMatch, workspaceEntries]);

  useEffect(() => {
    setMenuIndex(0);
  }, [draft]);

  // Dispatch queued follow-up prompt when streaming finishes
  useEffect(() => {
    if (wasStreamingRef.current && !isStreaming && queuedPrompts.length > 0) {
      const [nextPrompt, ...rest] = queuedPrompts;
      setQueuedPrompts(rest);
      if (nextPrompt) {
        void onSendMessage(nextPrompt, { activeSkills: selectedSkills });
      }
    }
    wasStreamingRef.current = isStreaming;
  }, [isStreaming, queuedPrompts, onSendMessage, selectedSkills]);

  const handleSubmit = async () => {
    const trimmed = draft.trim();
    if (!trimmed && attachments.length === 0) return;
    if (isStreaming) {
      if (trimmed) {
        setQueuedPrompts((prev) => [...prev, trimmed]);
        setDraft('');
      }
      return;
    }
    if (trimmed.startsWith('/')) {
      const spaceIdx = trimmed.indexOf(' ');
      const cmd = (spaceIdx >= 0 ? trimmed.slice(0, spaceIdx) : trimmed).toLowerCase();
      const arg = spaceIdx >= 0 ? trimmed.slice(spaceIdx + 1).trim() : '';
      const matchedWf = workflows.find((w) => `/${w.name.toLowerCase()}` === cmd);
      if (matchedWf) {
        const rendered = matchedWf.content.includes('{{arg}}')
          ? matchedWf.content.replace(/\{\{arg\}\}/g, arg || 'the current workspace')
          : arg
            ? `${matchedWf.content}\n\nTarget / Context: ${arg}`
            : matchedWf.content;
        if (matchedWf.mode && matchedWf.mode !== harnessMode) {
          onHarnessModeChange(matchedWf.mode);
        }
        setDraft('');
        setShowParams(false);
        await onSendMessage(rendered, { activeSkills: selectedSkills });
        return;
      }
      const matchedSkill = skills.find((s) => `/${s.name.toLowerCase()}` === cmd);
      if (matchedSkill) {
        setDraft('');
        setSelectedSkills((prev) =>
          prev.includes(matchedSkill.name) ? prev : [...prev, matchedSkill.name],
        );
        if (arg) {
          await onSendMessage(arg, {
            activeSkills: [...new Set([...selectedSkills, matchedSkill.name])],
          });
        }
        return;
      }
      const handled = await onRunSlashCommand(cmd, arg);
      if (handled) {
        setDraft('');
        setShowParams(false);
        return;
      }
    }
    setDraft('');
    setShowParams(false);
    await onSendMessage(trimmed, { activeSkills: selectedSkills });
  };

  const handlePaste = async (e: ClipboardEvent<HTMLTextAreaElement>) => {
    const files = Array.from(e.clipboardData?.files ?? []);
    if (files.length === 0) return;
    e.preventDefault();
    const entries = files.map((file) => ({
      file,
      relativePath: file.name || `pasted-${Date.now()}.png`,
    }));
    await onUploadAndAttach(entries);
  };

  const handleComposerDrop = async (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setComposerDragging(false);
    const entries = await extractDroppedFiles(e.dataTransfer);
    if (entries.length > 0) {
      await onUploadAndAttach(entries);
    }
  };

  const handleApprovalAction = async (allow: boolean, approveForSession = false) => {
    setApproving(true);
    try {
      await onApprove(allow, approveForSession);
    } finally {
      setApproving(false);
    }
  };

  const gpuConnected = Boolean(gpuStatus?.connected && gpuStatus?.ok);

  return (
    <div className="flex flex-col flex-1 min-w-0 h-full overflow-hidden" style={{ backgroundColor: 'var(--bg)' }}>
      {/* Slim Thread Header Bar */}
      <div
        className="h-11 px-5 flex items-center justify-between gap-3 shrink-0"
        style={{ borderBottom: '1px solid var(--line)' }}
      >
        <div className="flex items-center gap-2.5 min-w-0">
          <h1 className="text-[14.5px] font-medium truncate m-0" style={{ color: 'var(--ink)' }}>
            {sessionTitle || 'New thread'}
          </h1>
          <span
            className="text-[12px] font-mono-code hidden sm:inline truncate"
            style={{ color: 'var(--muted)' }}
          >
            {gpuStatus?.llm_model || 'Qwen4-35B-A3B'}
          </span>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          {!isSimple && contextUsage && (
            <span
              className="hidden md:inline-flex items-center gap-1.5 px-2 py-0.5 font-mono-code text-[11.5px] tabular-nums"
              style={{
                backgroundColor: 'var(--surface)',
                border: '1px solid var(--line)',
                borderRadius: 'var(--r-sm)',
                color: contextUsage.percent >= 75 ? 'var(--status-warn)' : 'var(--muted)',
              }}
              title={`Estimated ${contextUsage.estimated_tokens.toLocaleString()} / ${contextUsage.ctx_size.toLocaleString()} tokens`}
            >
              {(contextUsage.estimated_tokens / 1000).toFixed(1)}K / {Math.round(contextUsage.ctx_size / 1024)}K · {contextUsage.percent}%
            </span>
          )}

          {sessionId && messages.length > 0 && (
            <>
              <button
                type="button"
                onClick={() => {
                  setThreadSearchOpen((v) => !v);
                  if (threadSearchOpen) setThreadSearchQuery('');
                }}
                className="btn-icon !w-7 !h-7"
                title="Search in thread"
                aria-label="Search in thread"
              >
                <Search size={13} />
              </button>
              {!isSimple && (
                <>
                  <button
                    type="button"
                    onClick={() => void onCompactSession()}
                    disabled={isStreaming}
                    className="btn-icon !w-7 !h-7"
                    title="Compact thread context (/compact)"
                    aria-label="Compact thread context"
                  >
                    <Minimize2 size={13} />
                  </button>
                  <button
                    type="button"
                    onClick={() => void onForkSession()}
                    className="btn-icon !w-7 !h-7"
                    title="Fork thread"
                    aria-label="Fork thread"
                  >
                    <GitFork size={13} />
                  </button>
                  <a
                    href={getSessionExportUrl(sessionId)}
                    download={`${sessionId}.md`}
                    className="btn-icon !w-7 !h-7"
                    title="Export thread as Markdown"
                    aria-label="Export thread as Markdown"
                  >
                    <Download size={13} />
                  </a>
                </>
              )}
            </>
          )}

          {!gpuConnected && (
            <button
              type="button"
              onClick={onOpenCompute}
              className="text-[12px] font-medium px-2.5 py-1 cursor-pointer transition-colors shrink-0"
              style={{
                backgroundColor: 'var(--status-warn-bg)',
                color: 'var(--status-warn)',
                border: '1px solid color-mix(in oklab, var(--status-warn) 35%, transparent)',
                borderRadius: 'var(--r-sm)',
              }}
            >
              Connect Colab GPU
            </button>
          )}
        </div>
      </div>

      {/* In-Thread Search Bar */}
      {threadSearchOpen && (
        <div
          className="px-5 py-1.5 flex items-center gap-2 shrink-0"
          style={{ backgroundColor: 'var(--surface)', borderBottom: '1px solid var(--line)' }}
        >
          <Search size={13} style={{ color: 'var(--muted)' }} />
          <input
            type="search"
            value={threadSearchQuery}
            onChange={(e) => setThreadSearchQuery(e.target.value)}
            placeholder="Filter messages in this thread..."
            className="field-input !py-1 !px-2 !text-[12.5px] flex-1 max-w-[420px]"
            autoFocus
          />
          {threadSearchQuery && (
            <span className="font-mono-code text-[11.5px]" style={{ color: 'var(--muted)' }}>
              {messages.filter((m) => (m.content || '').toLowerCase().includes(threadSearchQuery.toLowerCase())).length} matches
            </span>
          )}
          <button
            type="button"
            onClick={() => {
              setThreadSearchOpen(false);
              setThreadSearchQuery('');
            }}
            className="btn-icon !w-6 !h-6 ml-auto"
            aria-label="Close thread search"
          >
            <X size={13} />
          </button>
        </div>
      )}

      {/* Pinned Live Plan Card */}
      {!isSimple && plan && plan.steps.length > 0 && (
        <div
          className="px-5 py-2 shrink-0"
          style={{
            backgroundColor: 'var(--surface)',
            borderBottom: '1px solid var(--line)',
          }}
        >
          <div className="max-w-[820px] mx-auto">
            <div className="flex items-center justify-between gap-2">
              <button
                type="button"
                onClick={() => setPlanOpen((v) => !v)}
                className="flex items-center gap-2 text-left cursor-pointer min-w-0"
              >
                {planOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                <span className="text-[12.5px] font-medium truncate" style={{ color: 'var(--ink)' }}>
                  {plan.goal || 'Execution plan'}
                </span>
                <span className="font-mono-code text-[11.5px] tabular-nums shrink-0" style={{ color: 'var(--muted)' }}>
                  {plan.steps.filter((s) => s.status === 'done').length}/{plan.steps.length}
                </span>
              </button>
              {harnessMode === 'plan' && !isStreaming && (
                <button
                  type="button"
                  onClick={() => {
                    onHarnessModeChange('agent');
                    void onSendMessage('Execute the approved plan step by step.', {
                      activeSkills: selectedSkills,
                    });
                  }}
                  className="btn-primary !py-1 !px-2.5 !text-[11.5px]"
                >
                  <Play size={11} />
                  Execute plan
                </button>
              )}
            </div>
            {planOpen && (
              <div className="mt-2 grid grid-cols-1 sm:grid-cols-2 gap-1.5">
                {plan.steps.map((st) => {
                  const badgeColor =
                    st.status === 'done'
                      ? 'var(--status-ok)'
                      : st.status === 'in_progress'
                        ? 'var(--action)'
                        : st.status === 'failed'
                          ? 'var(--status-err)'
                          : 'var(--muted)';
                  return (
                    <div
                      key={st.id}
                      className="flex items-center gap-2 px-2 py-1 text-[12px]"
                      style={{
                        backgroundColor: 'var(--bg)',
                        border: '1px solid var(--line)',
                        borderRadius: 'var(--r-sm)',
                      }}
                    >
                      <span
                        className="font-mono-code text-[10.5px] shrink-0"
                        style={{ color: badgeColor }}
                      >
                        {st.status === 'done'
                          ? '[done]'
                          : st.status === 'in_progress'
                            ? '[run]'
                            : st.status === 'failed'
                              ? '[err]'
                              : '[ ]'}
                      </span>
                      <span className="truncate" style={{ color: 'var(--ink-soft)' }}>
                        {st.title}
                      </span>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      )}

      {/* Conversation Stream */}
      <div
        ref={scrollRef}
        onScroll={(e) => {
          const el = e.currentTarget;
          const near = el.scrollHeight - el.scrollTop - el.clientHeight < 90;
          isNearBottomRef.current = near;
          setShowJumpLatest(!near);
        }}
        className="flex-1 overflow-y-auto px-5 py-6 relative"
      >
        <div className="max-w-[820px] mx-auto space-y-6">
          {messages.length === 0 ? (
            <div className="pt-8 space-y-8">
              <div className="space-y-2 max-w-[580px]">
                <h2
                  className="text-[26px] font-medium tracking-[-0.028em] leading-[1.15] m-0"
                  style={{ color: 'var(--ink)' }}
                >
                  Local agent workbench
                </h2>
                <p className="text-[15px] leading-[1.6] m-0" style={{ color: 'var(--muted)' }}>
                  Run Qwen4-35B-A3B against workspace files, local commands, Chromium browsing, MCP tools, persistent memory, and Qwen-Image-2.1 generation.
                </p>
                {workspaceRoot && (
                  <p className="text-[12.5px] font-mono-code pt-1 m-0" style={{ color: 'var(--muted)' }}>
                    Mounted root: {workspaceRoot}
                  </p>
                )}
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                {STARTER_TASKS.map((task) => (
                  <button
                    key={task.title}
                    type="button"
                    onClick={() => {
                      setDraft(task.prompt);
                      textareaRef.current?.focus();
                    }}
                    className="interactive-card p-4 text-left cursor-pointer flex flex-col gap-1.5"
                  >
                    <span className="text-[14.5px] font-medium" style={{ color: 'var(--ink)' }}>
                      {task.title}
                    </span>
                    <span className="text-[13.5px] leading-[1.45]" style={{ color: 'var(--muted)' }}>
                      {task.detail}
                    </span>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages
              .filter((m) =>
                !threadSearchQuery.trim()
                  ? true
                  : (m.content || '').toLowerCase().includes(threadSearchQuery.trim().toLowerCase()) ||
                    (m.thinking || '').toLowerCase().includes(threadSearchQuery.trim().toLowerCase()),
              )
              .map((msg) => (
              <article
                key={msg.id}
                className="space-y-2"
                aria-label={msg.role === 'user' ? 'User message' : 'Assistant response'}
              >
                {/* Role header + per-message actions */}
                <div className="group/msg flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span
                      className="text-[12.5px] font-medium"
                      style={{
                        color: msg.role === 'user' ? 'var(--action)' : 'var(--muted)',
                      }}
                    >
                      {msg.role === 'user' ? 'You' : 'Qwen4-35B-A3B'}
                    </span>
                    {msg.meta?.elapsed_s && !msg.isStreaming && (
                      <span className="font-mono-code text-[11px] tabular-nums" style={{ color: 'var(--muted)' }}>
                        {msg.meta.elapsed_s}s{msg.meta.tokens_per_sec ? ` · ${msg.meta.tokens_per_sec} tok/s` : ''}
                      </span>
                    )}
                  </div>
                  <div className="flex items-center gap-1">
                    {msg.statusText && msg.isStreaming && (
                      <span className="text-[12px] font-mono-code" style={{ color: 'var(--muted)' }}>
                        {msg.statusText}
                      </span>
                    )}
                    {!msg.isStreaming && (
                      <div className="flex items-center gap-0.5 opacity-0 group-hover/msg:opacity-100 focus-within:opacity-100 transition-opacity">
                        {msg.content && (
                          <button
                            type="button"
                            className="btn-icon !w-6 !h-6"
                            title="Copy message"
                            aria-label="Copy message"
                            onClick={() => {
                              void navigator.clipboard.writeText(msg.content);
                              setCopiedId(msg.id);
                              setTimeout(() => setCopiedId((prev) => (prev === msg.id ? null : prev)), 1400);
                            }}
                          >
                            {copiedId === msg.id ? <Check size={12} /> : <Copy size={12} />}
                          </button>
                        )}
                        {msg.role === 'user' && !isStreaming && (
                          <button
                            type="button"
                            className="btn-icon !w-6 !h-6"
                            title="Edit & resend"
                            aria-label="Edit and resend"
                            onClick={() => {
                              setEditingMsgId(msg.id);
                              setEditingText(msg.content);
                            }}
                          >
                            <Pencil size={12} />
                          </button>
                        )}
                        {msg.role === 'assistant' && !isStreaming && (
                          <>
                            <button
                              type="button"
                              className="btn-icon !w-6 !h-6"
                              title="Regenerate response"
                              aria-label="Regenerate response"
                              onClick={() => void onRegenerate(msg.id)}
                            >
                              <RefreshCw size={12} />
                            </button>
                            <button
                              type="button"
                              className="btn-icon !w-6 !h-6"
                              title="Fork thread from here"
                              aria-label="Fork thread from here"
                              onClick={() => void onForkSession(msg.id)}
                            >
                              <GitFork size={12} />
                            </button>
                            {msg.checkpoint_id && (
                              <button
                                type="button"
                                className="btn-secondary !py-0.5 !px-1.5 !text-[11px]"
                                title="Restore workspace files to before this turn"
                                onClick={() => void onRestoreCheckpoint(msg.checkpoint_id!)}
                              >
                                <RotateCcw size={11} />
                                Restore
                              </button>
                            )}
                          </>
                        )}
                      </div>
                    )}
                  </div>
                </div>

                {/* User Message Block */}
                {msg.role === 'user' ? (
                  <div
                    className="p-3.5 space-y-2.5"
                    style={{
                      backgroundColor: 'var(--surface)',
                      border: '1px solid var(--line)',
                      borderRadius: 'var(--r-md)',
                    }}
                  >
                    {editingMsgId === msg.id ? (
                      <div className="space-y-2">
                        <textarea
                          value={editingText}
                          onChange={(e) => setEditingText(e.target.value)}
                          rows={3}
                          className="field-input !text-[14px]"
                        />
                        <div className="flex items-center gap-2">
                          <button
                            type="button"
                            className="btn-primary !py-1 !px-2.5 !text-[12px]"
                            onClick={() => {
                              const next = editingText.trim();
                              setEditingMsgId(null);
                              if (next) void onEditAndResend(msg.id, next);
                            }}
                          >
                            Save & resend
                          </button>
                          <button
                            type="button"
                            className="btn-secondary !py-1 !px-2.5 !text-[12px]"
                            onClick={() => setEditingMsgId(null)}
                          >
                            Cancel
                          </button>
                        </div>
                      </div>
                    ) : (
                      <>
                    {msg.attachments && msg.attachments.length > 0 && (
                      <div className="flex flex-wrap gap-2">
                        {msg.attachments.map((att) => (
                          <button
                            key={att.path}
                            type="button"
                            onClick={() => onOpenFile(att.path)}
                            className="inline-flex items-center gap-2 px-2 py-1 text-[12px] cursor-pointer"
                            style={{
                              backgroundColor: 'var(--surface-inset)',
                              border: '1px solid var(--line)',
                              borderRadius: 'var(--r-sm)',
                              color: 'var(--ink-soft)',
                            }}
                          >
                            {att.preview_url ? (
                              <img
                                src={att.preview_url}
                                alt={att.name}
                                className="w-6 h-6 object-cover rounded-[2px]"
                              />
                            ) : (
                              <FileIcon size={13} style={{ color: 'var(--muted)' }} />
                            )}
                            <span className="font-mono-code max-w-[180px] truncate">{att.name}</span>
                          </button>
                        ))}
                      </div>
                    )}
                    {msg.content && (
                      <div className="text-[15px] leading-[1.6] whitespace-pre-wrap" style={{ color: 'var(--ink)' }}>
                        {msg.content}
                      </div>
                    )}
                      </>
                    )}
                  </div>
                ) : (
                  /* Assistant Message Stream */
                  <div className="space-y-2 pl-0">
                    {/* Thinking / Reasoning Collapsible */}
                    {msg.thinking && (
                      <ThinkingBlock thinking={msg.thinking} isStreaming={msg.isStreaming && !msg.content} />
                    )}

                    {/* Structured Tool Call / Result Cards (with batch summary for 4+ calls) */}
                    {msg.tool_calls && msg.tool_calls.length > 0 && (() => {
                      const calls = msg.tool_calls;
                      const isLargeBatch = calls.length >= 4 && !expandedToolMsgs[msg.id];
                      const doneCount = calls.filter((c) => c.status === 'done').length;
                      const totalMs = calls.reduce((acc, c) => acc + (c.duration_ms ?? 0), 0);
                      const visibleCalls = isLargeBatch
                        ? calls.filter((c) => c.status === 'running' || c.status === 'error' || c.status === 'awaiting_approval')
                        : calls;
                      return (
                        <div className="space-y-1.5">
                          {calls.length >= 4 && (
                            <button
                              type="button"
                              onClick={() =>
                                setExpandedToolMsgs((prev) => ({ ...prev, [msg.id]: !prev[msg.id] }))
                              }
                              className="w-full flex items-center justify-between px-3 py-1.5 text-[12px] cursor-pointer"
                              style={{
                                backgroundColor: 'var(--surface)',
                                border: '1px solid var(--line)',
                                borderRadius: 'var(--r-sm)',
                                color: 'var(--muted)',
                              }}
                            >
                              <span className="flex items-center gap-2 font-mono-code">
                                {expandedToolMsgs[msg.id] ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                                <span style={{ color: 'var(--ink-soft)' }}>
                                  {calls.length} tool calls
                                </span>
                                <span>· {doneCount} done</span>
                                {totalMs > 0 && (
                                  <span>
                                    · {totalMs >= 1000 ? `${(totalMs / 1000).toFixed(1)}s` : `${totalMs}ms`}
                                  </span>
                                )}
                              </span>
                              <span style={{ color: 'var(--action)' }}>
                                {expandedToolMsgs[msg.id] ? 'Collapse batch' : 'Show all'}
                              </span>
                            </button>
                          )}
                          {visibleCalls.map((tc) => (
                            <ToolCallCard
                              key={tc.id}
                              call={tc}
                              onOpenPreview={onOpenPreview}
                              onOpenFile={onOpenFile}
                              onOpenImageInStudio={onOpenImageInStudio}
                              onOpenBrowser={onOpenBrowser}
                            />
                          ))}
                        </div>
                      );
                    })()}

                    {/* Memory saved indicators */}
                    {msg.memories && msg.memories.length > 0 && (
                      <div className="flex flex-wrap gap-1.5">
                        {msg.memories.map((mem, idx) => (
                          <div
                            key={`${mem.id ?? idx}`}
                            className="inline-flex items-center gap-1.5 px-2.5 py-1 text-[12px]"
                            style={{
                              backgroundColor: 'var(--surface)',
                              border: '1px solid var(--line)',
                              borderRadius: 'var(--r-sm)',
                              color: 'var(--ink-soft)',
                            }}
                          >
                            <BookMarked size={12} style={{ color: 'var(--action)' }} />
                            <span>
                              {mem.action === 'recalled'
                                ? mem.content
                                : `Saved to memory: ${mem.content.slice(0, 72)}`}
                            </span>
                          </div>
                        ))}
                      </div>
                    )}

                    {/* Inline Generated / Edited Images */}
                    {msg.images && msg.images.length > 0 && (
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 my-2">
                        {msg.images.map((img, idx) => (
                          <div
                            key={img.path || img.url || idx}
                            className="p-2 space-y-2"
                            style={{
                              backgroundColor: 'var(--surface)',
                              border: '1px solid var(--line)',
                              borderRadius: 'var(--r-md)',
                            }}
                          >
                            <div className="media-frame">
                              <img
                                src={img.url}
                                alt={img.prompt || 'Generated studio image'}
                                className="w-full h-auto max-h-[340px] object-contain"
                                style={{ backgroundColor: 'var(--surface-inset)' }}
                              />
                            </div>
                            <div className="flex items-center justify-between gap-2 text-[12px]">
                              <span className="font-mono-code truncate" style={{ color: 'var(--muted)' }}>
                                {img.width && img.height ? `${img.width}×${img.height}` : ''}
                                {img.seed !== undefined && img.seed !== null ? ` · seed ${img.seed}` : ''}
                              </span>
                              <div className="flex items-center gap-1.5 shrink-0">
                                {img.path && (
                                  <button
                                    type="button"
                                    className="btn-secondary !py-1 !px-2 !text-[11.5px]"
                                    onClick={() => onOpenImageInStudio(img.path, img.url)}
                                  >
                                    <ImageIcon size={12} />
                                    Edit
                                  </button>
                                )}
                                <a
                                  href={img.url}
                                  download={img.filename || 'qwen-image.png'}
                                  className="btn-icon !w-6 !h-6"
                                  aria-label="Download image"
                                  title="Download PNG"
                                >
                                  <Download size={13} />
                                </a>
                              </div>
                            </div>
                          </div>
                        ))}
                      </div>
                    )}

                    {/* Assistant Markdown Response */}
                    {msg.content && (
                      <MarkdownContent
                        content={msg.content}
                        onRunInTerminal={onRunInTerminal}
                        onSaveCode={onSaveCode}
                      />
                    )}

                    {/* Per-turn telemetry footer */}
                    {!msg.isStreaming && msg.meta && (msg.meta.elapsed_s || msg.meta.tokens_per_sec) && (
                      <div className="flex items-center gap-3 pt-1 font-mono-code text-[11px] tabular-nums" style={{ color: 'var(--muted)' }}>
                        {typeof msg.meta.elapsed_s === 'number' && <span>{msg.meta.elapsed_s.toFixed(1)}s</span>}
                        {typeof msg.meta.tokens_per_sec === 'number' && msg.meta.tokens_per_sec > 0 && (
                          <span>{msg.meta.tokens_per_sec} tok/s</span>
                        )}
                        {typeof msg.meta.estimated_tokens === 'number' && msg.meta.estimated_tokens > 0 && (
                          <span>~{Math.round(msg.meta.estimated_tokens / 1000)}K ctx</span>
                        )}
                      </div>
                    )}

                    {/* Inline Stream Status when waiting on first token */}
                    {msg.isStreaming && !msg.content && !msg.thinking && (!msg.tool_calls || msg.tool_calls.length === 0) && (
                      <div className="text-[13px] font-mono-code" style={{ color: 'var(--muted)' }}>
                        {msg.statusText || 'Waiting for model response...'}
                      </div>
                    )}

                    {/* Error Box */}
                    {msg.error && (
                      <div
                        className="p-3 text-[13px]"
                        style={{
                          backgroundColor: 'var(--status-err-bg)',
                          border: '1px solid color-mix(in oklab, var(--status-err) 35%, transparent)',
                          borderRadius: 'var(--r-sm)',
                          color: 'var(--status-err)',
                        }}
                      >
                        {msg.error}
                      </div>
                    )}
                  </div>
                )}
              </article>
            ))
          )}
        </div>
        {showJumpLatest && (
          <div className="sticky bottom-3 flex justify-center pointer-events-none">
            <button
              type="button"
              onClick={() => {
                const el = scrollRef.current;
                if (el) {
                  el.scrollTop = el.scrollHeight;
                  isNearBottomRef.current = true;
                  setShowJumpLatest(false);
                }
              }}
              className="pointer-events-auto inline-flex items-center gap-1.5 px-3 py-1.5 text-[12px] font-medium cursor-pointer"
              style={{
                backgroundColor: 'var(--surface-raised)',
                border: '1px solid var(--line-strong)',
                borderRadius: 'var(--r-sm)',
                color: 'var(--ink)',
              }}
            >
              <ArrowDown size={12} style={{ color: 'var(--action)' }} />
              <span>{isStreaming ? 'Jump to live stream' : 'Jump to latest'}</span>
            </button>
          </div>
        )}
      </div>

      {/* Interactive Human-in-the-Loop Approval Banner */}
      {pendingApproval && (
        <div
          role="alertdialog"
          aria-label="Tool execution approval required"
          className="px-5 py-3 shrink-0"
          style={{
            backgroundColor: 'var(--surface)',
            borderTop: '2px solid var(--status-warn)',
          }}
        >
          <div className="max-w-[820px] mx-auto flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div className="space-y-1 min-w-0">
              <div className="flex items-center gap-2">
                <AlertTriangle size={15} style={{ color: 'var(--status-warn)', flexShrink: 0 }} />
                <span className="text-[13.5px] font-medium" style={{ color: 'var(--ink)' }}>
                  Approval required for <span className="font-mono-code">{pendingApproval.name}</span>
                </span>
              </div>
              {pendingApproval.reason && (
                <p className="text-[12.5px] m-0" style={{ color: 'var(--muted)' }}>
                  {pendingApproval.reason}
                </p>
              )}
              <pre
                className="m-0 p-2 font-mono-code text-[12px] overflow-x-auto max-h-[100px]"
                style={{
                  backgroundColor: 'var(--code-bg)',
                  border: '1px solid var(--line)',
                  borderRadius: 'var(--r-sm)',
                  color: 'var(--ink-soft)',
                }}
              >
                {typeof pendingApproval.arguments === 'string'
                  ? pendingApproval.arguments
                  : JSON.stringify(pendingApproval.arguments, null, 2)}
              </pre>
            </div>
            <div className="flex items-center gap-1.5 shrink-0 flex-wrap">
              <button
                type="button"
                disabled={approving}
                onClick={() => void handleApprovalAction(false, false)}
                className="btn-secondary !py-1.5 !px-2.5 !text-[12px]"
              >
                Deny
              </button>
              <button
                type="button"
                disabled={approving}
                onClick={() => void handleApprovalAction(true, false)}
                className="btn-secondary !py-1.5 !px-2.5 !text-[12px]"
              >
                Allow once
              </button>
              <button
                type="button"
                disabled={approving}
                onClick={() => void handleApprovalAction(true, true)}
                className="btn-primary !py-1.5 !px-2.5 !text-[12px]"
              >
                Allow for thread
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Grounded Composer Dock */}
      <div
        className="px-5 py-3 shrink-0"
        style={{
          borderTop: '1px solid var(--line)',
          backgroundColor: 'var(--bg)',
        }}
        onDragOver={(e) => {
          e.preventDefault();
          setComposerDragging(true);
        }}
        onDragLeave={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
            setComposerDragging(false);
          }
        }}
        onDrop={handleComposerDrop}
      >
        <div
          className="max-w-[820px] mx-auto transition-colors relative"
          style={{
            backgroundColor: 'var(--surface)',
            border: `1px solid ${composerDragging ? 'var(--action)' : 'var(--line-strong)'}`,
            borderRadius: 'var(--r-md)',
          }}
        >
          {/* Queued Follow-Up Prompts Strip */}
          {queuedPrompts.length > 0 && (
            <div
              className="px-3 py-2 space-y-1"
              style={{
                borderBottom: '1px solid var(--line)',
                backgroundColor: 'var(--surface-inset)',
              }}
            >
              <div className="flex items-center justify-between text-[11px] font-mono-code" style={{ color: 'var(--muted)' }}>
                <span>Queued follow-ups ({queuedPrompts.length}) — auto-sends when turn finishes</span>
                <button
                  type="button"
                  onClick={() => setQueuedPrompts([])}
                  className="underline cursor-pointer"
                  style={{ color: 'var(--muted)' }}
                >
                  Clear
                </button>
              </div>
              {queuedPrompts.map((qp, idx) => (
                <div
                  key={`qp-${idx}`}
                  className="flex items-center justify-between gap-2 px-2 py-1 text-[12px]"
                  style={{
                    backgroundColor: 'var(--surface)',
                    border: '1px solid var(--line)',
                    borderRadius: 'var(--r-sm)',
                    color: 'var(--ink-soft)',
                  }}
                >
                  <span className="truncate">{qp}</span>
                  <button
                    type="button"
                    onClick={() => setQueuedPrompts((prev) => prev.filter((_, i) => i !== idx))}
                    className="btn-icon !w-5 !h-5 shrink-0"
                    aria-label="Remove queued prompt"
                  >
                    <X size={11} />
                  </button>
                </div>
              ))}
            </div>
          )}

          {/* Attachment, Pinned Files & Active Skill Chips Strip */}
          {(attachments.length > 0 || selectedSkills.length > 0 || pinnedFiles.length > 0) && (
            <div
              className="flex flex-wrap items-center gap-2 px-3 pt-2.5 pb-1.5"
              style={{ borderBottom: '1px solid var(--line)' }}
            >
              {pinnedFiles.map((pf) => (
                <div
                  key={`pin-${pf}`}
                  className="inline-flex items-center gap-1.5 pl-2 pr-1 py-0.5 text-[11.5px] font-mono-code"
                  style={{
                    backgroundColor: 'var(--surface-inset)',
                    border: '1px solid var(--line-strong)',
                    borderRadius: 'var(--r-sm)',
                    color: 'var(--ink-soft)',
                  }}
                  title="Pinned workspace context file (sent with every turn)"
                >
                  <Pin size={10} style={{ color: 'var(--action)' }} />
                  <span className="max-w-[160px] truncate">{pf}</span>
                  {onUnpinFile && (
                    <button
                      type="button"
                      className="btn-icon !w-4 !h-4"
                      onClick={() => onUnpinFile(pf)}
                      aria-label={`Unpin ${pf}`}
                    >
                      <X size={10} />
                    </button>
                  )}
                </div>
              ))}
              {selectedSkills.map((sk) => (
                <div
                  key={`sk-${sk}`}
                  className="inline-flex items-center gap-1.5 pl-2 pr-1 py-0.5 text-[11.5px] font-mono-code"
                  style={{
                    backgroundColor: 'var(--surface-inset)',
                    border: '1px solid var(--action)',
                    borderRadius: 'var(--r-sm)',
                    color: 'var(--action)',
                  }}
                >
                  <span>/{sk}</span>
                  <button
                    type="button"
                    className="btn-icon !w-4 !h-4"
                    onClick={() => setSelectedSkills((prev) => prev.filter((x) => x !== sk))}
                    aria-label={`Remove skill ${sk}`}
                  >
                    <X size={10} />
                  </button>
                </div>
              ))}
              {attachments.map((att) => (
                <div
                  key={att.path}
                  className="inline-flex items-center gap-1.5 pl-1.5 pr-1 py-1 text-[12px]"
                  style={{
                    backgroundColor: 'var(--surface-inset)',
                    border: '1px solid var(--line)',
                    borderRadius: 'var(--r-sm)',
                    color: 'var(--ink)',
                  }}
                >
                  {att.preview_url ? (
                    <img
                      src={att.preview_url}
                      alt={att.name}
                      className="w-7 h-7 object-cover rounded-[2px] shrink-0"
                    />
                  ) : att.is_dir ? (
                    <Folder size={13} style={{ color: 'var(--muted)' }} />
                  ) : (
                    <FileIcon size={13} style={{ color: 'var(--muted)' }} />
                  )}
                  <span className="font-mono-code max-w-[160px] truncate">{att.name}</span>
                  <button
                    type="button"
                    className="btn-icon !w-5 !h-5"
                    onClick={() => onRemoveAttachment(att.path)}
                    aria-label={`Remove attachment ${att.name}`}
                  >
                    <X size={11} />
                  </button>
                </div>
              ))}
            </div>
          )}

          {/* Slash & @Mention Autocomplete Popovers */}
          {slashMatch && (
            <div
              className="absolute left-3 right-3 bottom-full mb-1.5 p-1 z-30 max-h-[220px] overflow-y-auto"
              style={{
                backgroundColor: 'var(--bg)',
                border: '1px solid var(--line-strong)',
                borderRadius: 'var(--r-md)',
              }}
            >
              {slashMatch.map((item, idx) => (
                <button
                  key={item.cmd}
                  type="button"
                  onMouseEnter={() => setMenuIndex(idx)}
                  onClick={() => {
                    setDraft(`${item.cmd} `);
                    textareaRef.current?.focus();
                  }}
                  className="w-full flex items-center justify-between gap-3 px-2.5 py-1.5 text-left cursor-pointer"
                  style={{
                    backgroundColor: idx === menuIndex ? 'var(--surface-raised)' : 'transparent',
                    borderRadius: 'var(--r-sm)',
                  }}
                >
                  <span className="font-mono-code text-[12.5px]" style={{ color: 'var(--action)' }}>
                    {item.cmd}
                  </span>
                  <span className="text-[12px] truncate" style={{ color: 'var(--muted)' }}>
                    {item.desc}
                  </span>
                </button>
              ))}
            </div>
          )}

          {mentionMatch && (
            <div
              className="absolute left-3 right-3 bottom-full mb-1.5 p-1 z-30 max-h-[220px] overflow-y-auto"
              style={{
                backgroundColor: 'var(--bg)',
                border: '1px solid var(--line-strong)',
                borderRadius: 'var(--r-md)',
              }}
            >
              {mentionMatch.items.map((item, idx) => (
                <button
                  key={item.path}
                  type="button"
                  onMouseEnter={() => setMenuIndex(idx)}
                  onClick={() => {
                    onAttachFile({
                      path: item.path,
                      name: item.name,
                      is_dir: item.is_dir,
                      preview_url: !item.is_dir && isImagePath(item.path) ? getRawFileUrl(item.path) : undefined,
                    });
                    setDraft((d) => d.replace(/@([^\s]*)$/, '').trimStart());
                    textareaRef.current?.focus();
                  }}
                  className="w-full flex items-center justify-between gap-3 px-2.5 py-1.5 text-left cursor-pointer"
                  style={{
                    backgroundColor: idx === menuIndex ? 'var(--surface-raised)' : 'transparent',
                    borderRadius: 'var(--r-sm)',
                  }}
                >
                  <span className="font-mono-code text-[12.5px] truncate" style={{ color: 'var(--ink)' }}>
                    @{item.path}
                  </span>
                  <span className="text-[11px]" style={{ color: 'var(--muted)' }}>
                    {item.is_dir ? 'folder' : 'attach'}
                  </span>
                </button>
              ))}
            </div>
          )}

          {/* Prompt Textarea */}
          <textarea
            ref={textareaRef}
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onPaste={(e) => void handlePaste(e)}
            onKeyDown={(e) => {
              const activeList = slashMatch || mentionMatch?.items;
              if (activeList && activeList.length > 0) {
                if (e.key === 'ArrowDown') {
                  e.preventDefault();
                  setMenuIndex((i) => (i + 1) % activeList.length);
                  return;
                }
                if (e.key === 'ArrowUp') {
                  e.preventDefault();
                  setMenuIndex((i) => (i - 1 + activeList.length) % activeList.length);
                  return;
                }
                if (e.key === 'Tab' || (e.key === 'Enter' && !e.shiftKey)) {
                  e.preventDefault();
                  if (slashMatch) {
                    const picked = slashMatch[menuIndex];
                    if (picked) setDraft(`${picked.cmd} `);
                  } else if (mentionMatch) {
                    const picked = mentionMatch.items[menuIndex];
                    if (picked) {
                      onAttachFile({
                        path: picked.path,
                        name: picked.name,
                        is_dir: picked.is_dir,
                        preview_url: !picked.is_dir && isImagePath(picked.path) ? getRawFileUrl(picked.path) : undefined,
                      });
                      setDraft((d) => d.replace(/@([^\s]*)$/, '').trimStart());
                    }
                  }
                  return;
                }
              }
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                void handleSubmit();
              }
            }}
            rows={2}
            placeholder="Write a prompt, / for commands & skills, @ to attach files... (Enter to send)"
            aria-label="Prompt composer"
            className="w-full resize-none border-0 bg-transparent px-3.5 pt-3 pb-2 text-[14.5px] leading-[1.55] focus:outline-none"
            style={{ color: 'var(--ink)' }}
          />

          {/* Sampling Parameters Popover */}
          {showParams && (
            <div
              className="absolute right-3 bottom-12 w-[260px] p-3.5 space-y-3 z-20"
              style={{
                backgroundColor: 'var(--bg)',
                border: '1px solid var(--line-strong)',
                borderRadius: 'var(--r-md)',
              }}
            >
              <div className="flex items-center justify-between">
                <span className="text-[13px] font-medium" style={{ color: 'var(--ink)' }}>
                  Sampling parameters
                </span>
                <button
                  type="button"
                  className="btn-icon !w-6 !h-6"
                  onClick={() => setShowParams(false)}
                  aria-label="Close sampling parameters"
                >
                  <X size={13} />
                </button>
              </div>
              <div className="space-y-1">
                <div className="flex items-center justify-between text-[12.5px]">
                  <label htmlFor="composer-temp" style={{ color: 'var(--muted)' }}>
                    Temperature
                  </label>
                  <span className="font-mono-code tabular-nums" style={{ color: 'var(--ink)' }}>
                    {temperature.toFixed(2)}
                  </span>
                </div>
                <input
                  id="composer-temp"
                  type="range"
                  min="0"
                  max="1.5"
                  step="0.05"
                  value={temperature}
                  onChange={(e) => onTemperatureChange(parseFloat(e.target.value))}
                  className="w-full accent-[var(--action)]"
                />
              </div>
              <div className="space-y-1.5">
                <div className="flex items-center justify-between text-[12.5px]">
                  <label htmlFor="composer-max-tokens" style={{ color: 'var(--muted)' }}>
                    Max output tokens
                  </label>
                  {typeof gpuStatus?.llm_ctx_size === 'number' && gpuStatus.llm_ctx_size >= 512 && (
                    <span className="font-mono-code text-[11px] tabular-nums" style={{ color: 'var(--muted)' }}>
                      ctx {gpuStatus.llm_ctx_size.toLocaleString()}
                    </span>
                  )}
                </div>
                <input
                  id="composer-max-tokens"
                  type="number"
                  min={128}
                  max={131072}
                  step={256}
                  value={maxTokens}
                  onChange={(e) =>
                    onMaxTokensChange(
                      Math.min(131072, Math.max(128, parseInt(e.target.value, 10) || 8192)),
                    )
                  }
                  className="field-input !py-1.5 !text-[13px] font-mono-code tabular-nums"
                />
                <div className="flex items-center gap-1 flex-wrap pt-0.5">
                  {[
                    { label: '2K', value: 2048 },
                    { label: '8K', value: 8192 },
                    { label: '16K', value: 16384 },
                    { label: '32K', value: 32768 },
                    { label: '64K', value: 65536 },
                  ].map((preset) => (
                    <button
                      key={preset.label}
                      type="button"
                      onClick={() => onMaxTokensChange(preset.value)}
                      className="px-1.5 py-0.5 text-[11px] font-mono-code cursor-pointer transition-colors"
                      style={{
                        backgroundColor: maxTokens === preset.value ? 'var(--surface-raised)' : 'transparent',
                        border: `1px solid ${maxTokens === preset.value ? 'var(--action)' : 'var(--line)'}`,
                        borderRadius: '3px',
                        color: maxTokens === preset.value ? 'var(--ink)' : 'var(--muted)',
                      }}
                    >
                      {preset.label}
                    </button>
                  ))}
                </div>
              </div>
              <div className="space-y-1">
                <label htmlFor="composer-max-steps" className="block text-[12.5px]" style={{ color: 'var(--muted)' }}>
                  Max agent steps
                </label>
                <input
                  id="composer-max-steps"
                  type="number"
                  min={1}
                  max={500}
                  step={5}
                  value={maxAgentSteps}
                  onChange={(e) =>
                    onMaxAgentStepsChange(
                      Math.min(500, Math.max(1, parseInt(e.target.value, 10) || 100)),
                    )
                  }
                  className="field-input !py-1.5 !text-[13px] font-mono-code tabular-nums"
                />
              </div>
            </div>
          )}

          {/* Composer Controls Bar */}
          <div className="flex items-center justify-between gap-2 px-2.5 pb-2.5 pt-1 flex-wrap">
            <div className="flex items-center gap-1.5 flex-wrap">
              <input
                ref={attachInputRef}
                type="file"
                multiple
                className="hidden"
                aria-label="Attach files or images to prompt"
                onChange={(e) => {
                  const files = Array.from(e.target.files ?? []).map((file) => ({
                    file,
                    relativePath: file.name,
                  }));
                  if (files.length > 0) void onUploadAndAttach(files);
                  e.target.value = '';
                }}
              />

              <button
                type="button"
                className="btn-icon"
                onClick={() => attachInputRef.current?.click()}
                aria-label="Attach files or images"
                title="Upload and attach files or images"
              >
                <Paperclip size={15} />
              </button>

              {/* Thinking Toggle */}
              <button
                type="button"
                role="switch"
                aria-checked={enableThinking}
                onClick={onToggleThinking}
                className="inline-flex items-center gap-1.5 px-2.5 h-7 text-[12.5px] font-medium cursor-pointer transition-colors"
                style={{
                  backgroundColor: enableThinking ? 'var(--surface-raised)' : 'transparent',
                  border: `1px solid ${enableThinking ? 'var(--action)' : 'var(--line)'}`,
                  borderRadius: 'var(--r-sm)',
                  color: enableThinking ? 'var(--ink)' : 'var(--muted)',
                }}
              >
                <Brain size={13} style={{ color: enableThinking ? 'var(--action)' : 'var(--muted)' }} />
                Thinking
              </button>

              {/* Tools Toggle (hidden in Simple mode) */}
              {!isSimple && (
                <>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={useTools}
                    onClick={onToggleTools}
                    className="inline-flex items-center gap-1.5 px-2.5 h-7 text-[12.5px] font-medium cursor-pointer transition-colors"
                    style={{
                      backgroundColor: useTools ? 'var(--surface-raised)' : 'transparent',
                      border: `1px solid ${useTools ? 'var(--action)' : 'var(--line)'}`,
                      borderRadius: 'var(--r-sm)',
                      color: useTools ? 'var(--ink)' : 'var(--muted)',
                    }}
                  >
                    <Wrench size={13} style={{ color: useTools ? 'var(--action)' : 'var(--muted)' }} />
                    Tools
                  </button>

                  {/* Segmented Agent / Plan / Ask Switcher */}
                  <div
                    className="inline-flex items-center p-0.5"
                    style={{
                      backgroundColor: 'var(--bg)',
                      border: '1px solid var(--line)',
                      borderRadius: 'var(--r-sm)',
                    }}
                    role="group"
                    aria-label="Harness execution mode"
                  >
                    {(['agent', 'plan', 'ask'] as const).map((m) => (
                      <button
                        key={m}
                        type="button"
                        onClick={() => onHarnessModeChange(m)}
                        aria-pressed={harnessMode === m}
                        className="px-2 py-0.5 text-[11.5px] font-medium capitalize cursor-pointer transition-colors"
                        style={{
                          backgroundColor: harnessMode === m ? 'var(--surface-raised)' : 'transparent',
                          color: harnessMode === m ? 'var(--action)' : 'var(--muted)',
                          borderRadius: '3px',
                        }}
                      >
                        {m}
                      </button>
                    ))}
                  </div>

                  {/* Memory Toggle */}
                  <button
                    type="button"
                    role="switch"
                    aria-checked={useMemory}
                    onClick={onToggleMemory}
                    className="inline-flex items-center gap-1.5 px-2.5 h-7 text-[12.5px] font-medium cursor-pointer transition-colors"
                    style={{
                      backgroundColor: useMemory ? 'var(--surface-raised)' : 'transparent',
                      border: `1px solid ${useMemory ? 'var(--action)' : 'var(--line)'}`,
                      borderRadius: 'var(--r-sm)',
                      color: useMemory ? 'var(--ink)' : 'var(--muted)',
                    }}
                  >
                    <BookMarked size={13} style={{ color: useMemory ? 'var(--action)' : 'var(--muted)' }} />
                    Memory
                  </button>
                </>
              )}
            </div>

            <div className="flex items-center gap-2">
              {!isSimple && (
                <button
                  type="button"
                  onClick={() => setShowParams((v) => !v)}
                  aria-expanded={showParams}
                  aria-label="Adjust temperature and max tokens"
                  className="inline-flex items-center gap-1.5 px-2 h-7 text-[12px] font-mono-code tabular-nums cursor-pointer transition-colors"
                  style={{
                    backgroundColor: showParams ? 'var(--surface-raised)' : 'transparent',
                    border: '1px solid var(--line)',
                    borderRadius: 'var(--r-sm)',
                    color: 'var(--muted)',
                  }}
                >
                  <SlidersHorizontal size={12} />
                  <span>
                    {temperature.toFixed(1)} · {maxTokens}
                    {typeof gpuStatus?.llm_ctx_size === 'number' && gpuStatus.llm_ctx_size >= 512
                      ? ` · ctx ${Math.round(gpuStatus.llm_ctx_size / 1024)}K`
                      : ''}
                  </span>
                </button>
              )}

              {isStreaming ? (
                <div className="flex items-center gap-1.5">
                  {draft.trim() && (
                    <button
                      type="button"
                      onClick={() => void handleSubmit()}
                      className="btn-secondary !py-1.5 !px-2.5 !text-[12px]"
                      aria-label="Queue follow-up prompt"
                    >
                      Queue
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => {
                      setQueuedPrompts([]);
                      onStopStreaming();
                    }}
                    className="btn-danger !py-1.5 !px-3"
                    aria-label="Stop generation"
                  >
                    <Square size={12} />
                    Stop
                  </button>
                </div>
              ) : (
                <button
                  type="button"
                  disabled={!draft.trim() && attachments.length === 0}
                  onClick={() => void handleSubmit()}
                  className="btn-primary !py-1.5 !px-3"
                  aria-label="Send prompt"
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
  );
}
