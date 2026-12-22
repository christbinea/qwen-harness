import { useEffect, useMemo, useRef, useState } from 'react';
import {
  BookMarked,
  Box,
  Clock,
  Cpu,
  FileCode,
  FolderOpen,
  GitBranch,
  Image as ImageIcon,
  MessageSquare,
  Plus,
  Search,
  Terminal,
  Wrench,
  X,
} from 'lucide-react';
import type { FileTreeNode, SessionSummary, WorkbenchMode, WorkflowInfo } from '../types';

export interface PaletteAction {
  id: string;
  label: string;
  hint?: string;
  group: 'Action' | 'Mode' | 'Thread' | 'File';
  icon: typeof Search;
  run: () => void;
}

interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  sessions: SessionSummary[];
  fileTree: FileTreeNode[];
  workflows?: WorkflowInfo[];
  onRunWorkflow?: (wf: WorkflowInfo) => void;
  onSwitchMode: (mode: WorkbenchMode) => void;
  onNewThread: () => void;
  onSelectSession: (id: string) => void;
  onOpenFile: (path: string) => void;
  onOpenTerminal: () => void;
  onOpenChanges: () => void;
  onToggleGrade: () => void;
  onCompactSession: () => void;
  onOpenMountPrompt: () => void;
}

function flattenTreeFiles(nodes: FileTreeNode[], out: string[] = []): string[] {
  for (const n of nodes) {
    if (n.name === '.harness') continue;
    if (n.type === 'file') out.push(n.path);
    if (n.children) flattenTreeFiles(n.children, out);
  }
  return out;
}

export function CommandPalette({
  open,
  onClose,
  sessions,
  fileTree,
  workflows = [],
  onRunWorkflow,
  onSwitchMode,
  onNewThread,
  onSelectSession,
  onOpenFile,
  onOpenTerminal,
  onOpenChanges,
  onToggleGrade,
  onCompactSession,
  onOpenMountPrompt,
}: CommandPaletteProps) {
  const [query, setQuery] = useState('');
  const [selectedIdx, setSelectedIdx] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!open) return;
    setQuery('');
    setSelectedIdx(0);
    requestAnimationFrame(() => inputRef.current?.focus());
  }, [open]);

  const actions = useMemo<PaletteAction[]>(() => {
    const base: PaletteAction[] = [
      { id: 'act-new', label: 'New agent thread', hint: 'Harness', group: 'Action', icon: Plus, run: onNewThread },
      { id: 'act-term', label: 'Open workspace terminal', hint: 'Inspector', group: 'Action', icon: Terminal, run: onOpenTerminal },
      { id: 'act-chg', label: 'Inspect changes & checkpoints', hint: 'Inspector', group: 'Action', icon: GitBranch, run: onOpenChanges },
      { id: 'act-compact', label: 'Compact current thread context', hint: '/compact', group: 'Action', icon: MessageSquare, run: onCompactSession },
      { id: 'act-mount', label: 'Mount local workspace folder', hint: 'Workspace', group: 'Action', icon: FolderOpen, run: onOpenMountPrompt },
      { id: 'act-grade', label: 'Toggle studio grade (evening / light)', hint: 'Theme', group: 'Action', icon: Cpu, run: onToggleGrade },
      { id: 'mode-harness', label: 'Go to Agent harness', hint: 'Mode', group: 'Mode', icon: MessageSquare, run: () => onSwitchMode('harness') },
      { id: 'mode-studio', label: 'Go to Image studio', hint: 'Mode', group: 'Mode', icon: ImageIcon, run: () => onSwitchMode('studio') },
      { id: 'mode-studio3d', label: 'Go to 3D studio (Image to 3D)', hint: 'Mode', group: 'Mode', icon: Box, run: () => onSwitchMode('studio3d') },
      { id: 'mode-memory', label: 'Go to Memory vault', hint: 'Mode', group: 'Mode', icon: BookMarked, run: () => onSwitchMode('memory') },
      { id: 'mode-mcp', label: 'Go to MCP, tools & skills', hint: 'Mode', group: 'Mode', icon: Wrench, run: () => onSwitchMode('mcp') },
      { id: 'mode-automations', label: 'Go to Automations', hint: 'Mode', group: 'Mode', icon: Clock, run: () => onSwitchMode('automations') },
      { id: 'mode-compute', label: 'Go to Compute bridge & personas', hint: 'Mode', group: 'Mode', icon: Cpu, run: () => onSwitchMode('compute') },
    ];

    if (onRunWorkflow) {
      for (const wf of workflows.slice(0, 12)) {
        base.push({
          id: `wf-${wf.name}`,
          label: `/${wf.name} — ${wf.description.slice(0, 48)}`,
          hint: `Workflow (${wf.mode})`,
          group: 'Action',
          icon: Terminal,
          run: () => onRunWorkflow(wf),
        });
      }
    }

    for (const s of sessions.slice(0, 20)) {
      base.push({
        id: `sess-${s.id}`,
        label: s.title || 'Untitled thread',
        hint: 'Thread',
        group: 'Thread',
        icon: MessageSquare,
        run: () => {
          onSwitchMode('harness');
          onSelectSession(s.id);
        },
      });
    }

    for (const f of flattenTreeFiles(fileTree).slice(0, 80)) {
      base.push({
        id: `file-${f}`,
        label: f,
        hint: 'Open in editor',
        group: 'File',
        icon: FileCode,
        run: () => onOpenFile(f),
      });
    }
    return base;
  }, [
    fileTree,
    onCompactSession,
    onNewThread,
    onOpenChanges,
    onOpenFile,
    onOpenMountPrompt,
    onOpenTerminal,
    onSelectSession,
    onSwitchMode,
    onToggleGrade,
    onRunWorkflow,
    sessions,
    workflows,
  ]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return actions.slice(0, 14);
    return actions
      .filter((a) => `${a.label} ${a.hint ?? ''} ${a.group}`.toLowerCase().includes(q))
      .slice(0, 18);
  }, [actions, query]);

  useEffect(() => {
    setSelectedIdx(0);
  }, [query]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center pt-[12vh] px-4"
      style={{ backgroundColor: 'rgba(0, 0, 0, 0.72)' }}
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="Command palette"
    >
      <div
        className="modal-enter w-full max-w-[560px] overflow-hidden"
        style={{
          backgroundColor: 'var(--surface)',
          border: '1px solid var(--line-strong)',
          borderRadius: 'var(--r-lg)',
        }}
        onClick={(e) => e.stopPropagation()}
      >
        <div
          className="flex items-center gap-2.5 px-3.5 h-11"
          style={{ borderBottom: '1px solid var(--line)' }}
        >
          <Search size={15} style={{ color: 'var(--muted)' }} />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Escape') {
                e.preventDefault();
                onClose();
              } else if (e.key === 'ArrowDown') {
                e.preventDefault();
                setSelectedIdx((i) => (filtered.length ? (i + 1) % filtered.length : 0));
              } else if (e.key === 'ArrowUp') {
                e.preventDefault();
                setSelectedIdx((i) =>
                  filtered.length ? (i - 1 + filtered.length) % filtered.length : 0,
                );
              } else if (e.key === 'Enter' && filtered[selectedIdx]) {
                e.preventDefault();
                filtered[selectedIdx].run();
                onClose();
              }
            }}
            placeholder="Jump to file, thread, mode, or action..."
            className="flex-1 bg-transparent border-0 text-[14px] focus:outline-none"
            style={{ color: 'var(--ink)' }}
          />
          <button
            type="button"
            onClick={onClose}
            className="btn-icon !w-6 !h-6"
            aria-label="Close command palette"
          >
            <X size={13} />
          </button>
        </div>

        <div className="max-h-[340px] overflow-y-auto p-1.5">
          {filtered.length === 0 ? (
            <div className="px-3 py-6 text-center text-[13px]" style={{ color: 'var(--muted)' }}>
              No matching commands or files.
            </div>
          ) : (
            filtered.map((item, idx) => {
              const Icon = item.icon;
              const active = idx === selectedIdx;
              return (
                <button
                  key={item.id}
                  type="button"
                  onMouseEnter={() => setSelectedIdx(idx)}
                  onClick={() => {
                    item.run();
                    onClose();
                  }}
                  className="w-full flex items-center justify-between gap-3 px-3 py-2 text-left cursor-pointer transition-colors"
                  style={{
                    backgroundColor: active ? 'var(--surface-raised)' : 'transparent',
                    borderRadius: 'var(--r-sm)',
                    color: active ? 'var(--ink)' : 'var(--ink-soft)',
                  }}
                >
                  <div className="flex items-center gap-2.5 min-w-0">
                    <Icon size={14} style={{ color: active ? 'var(--action)' : 'var(--muted)', flexShrink: 0 }} />
                    <span className="text-[13.5px] truncate">{item.label}</span>
                  </div>
                  <span
                    className="font-mono-code text-[11px] shrink-0"
                    style={{ color: 'var(--muted)' }}
                  >
                    {item.hint || item.group}
                  </span>
                </button>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
}
