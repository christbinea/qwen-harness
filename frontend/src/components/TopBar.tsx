import {
  Cpu,
  Folder,
  GitBranch,
  HelpCircle,
  Moon,
  PanelLeft,
  PanelRight,
  Search,
  Sun,
} from 'lucide-react';
import type { GitSummary, GpuStatus, StudioGrade, UiExperience, WorkbenchMode } from '../types';
import { basename } from '../utils';

interface TopBarProps {
  mode: WorkbenchMode;
  workspaceRoot: string;
  gpuStatus: GpuStatus | null;
  gitSummary: GitSummary | null;
  leftOpen: boolean;
  inspectorOpen: boolean;
  grade: StudioGrade;
  onToggleLeft: () => void;
  onToggleInspector: () => void;
  onToggleGrade: () => void;
  onOpenCompute: () => void;
  onOpenMountPrompt: () => void;
  onOpenPalette: () => void;
  onOpenChanges: () => void;
  onOpenShortcuts?: () => void;
  uiExperience?: UiExperience;
  onUiExperienceChange?: (next: UiExperience) => void;
}

const MODE_LABELS: Record<WorkbenchMode, string> = {
  harness: 'Agent harness',
  rpg: '???',
  studio: 'Image studio',
  memory: 'Memory vault',
  mcp: 'MCP & tools',
  automations: 'Automations',
  compute: 'Compute bridge',
};

export function TopBar({
  mode,
  workspaceRoot,
  gpuStatus,
  gitSummary,
  leftOpen,
  inspectorOpen,
  grade,
  onToggleLeft,
  onToggleInspector,
  onToggleGrade,
  onOpenCompute,
  onOpenMountPrompt,
  onOpenPalette,
  onOpenChanges,
  onOpenShortcuts,
  uiExperience = 'full',
  onUiExperienceChange,
}: TopBarProps) {
  const isSimple = uiExperience === 'simple';
  const connected = Boolean(gpuStatus?.connected && gpuStatus?.ok);
  const usedGb = gpuStatus?.vram_total_mb ? (gpuStatus.vram_used_mb / 1024).toFixed(1) : null;
  const totalGb = gpuStatus?.vram_total_mb ? (gpuStatus.vram_total_mb / 1024).toFixed(0) : null;

  return (
    <header
      className="h-12 flex items-center justify-between px-3 shrink-0 select-none"
      style={{
        backgroundColor: 'var(--bg)',
        borderBottom: '1px solid var(--line)',
      }}
    >
      {/* Left: Brand mark + Rail toggle + Active mode + Mounted folder */}
      <div className="flex items-center gap-2 min-w-0">
        <button
          type="button"
          className="btn-icon"
          onClick={onToggleLeft}
          aria-label={leftOpen ? 'Collapse navigation rail' : 'Expand navigation rail'}
          aria-pressed={leftOpen}
          title={leftOpen ? 'Hide rail' : 'Show rail'}
        >
          <PanelLeft size={16} />
        </button>

        <div className="flex items-center gap-2 pr-2" style={{ borderRight: '1px solid var(--line)' }}>
          <svg
            width="20"
            height="20"
            viewBox="0 0 24 24"
            fill="none"
            aria-hidden="true"
            className="shrink-0"
          >
            <rect
              x="2.5"
              y="2.5"
              width="19"
              height="19"
              rx="3"
              stroke="var(--ink)"
              strokeWidth="1.6"
            />
            <line
              x1="9"
              y1="3.2"
              x2="9"
              y2="20.8"
              stroke="var(--ink)"
              strokeWidth="1.4"
              strokeOpacity="0.65"
            />
            <circle cx="15" cy="12" r="2.4" fill="var(--action)" />
          </svg>
          <span
            className="font-medium tracking-[-0.02em] text-[14px] sm:text-[14.5px] whitespace-nowrap"
            style={{ color: 'var(--ink)' }}
          >
            Qwen<span className="hidden sm:inline"> Harness</span>
          </span>
        </div>

        {!isSimple && (
          <span
            className="text-[13px] font-medium px-1.5 whitespace-nowrap hidden sm:inline"
            style={{ color: 'var(--muted)' }}
          >
            {MODE_LABELS[mode]}
          </span>
        )}

        {!isSimple && mode !== 'rpg' && workspaceRoot && (
          <button
            type="button"
            onClick={onOpenMountPrompt}
            title={`Mounted workspace: ${workspaceRoot}`}
            className="hidden md:inline-flex items-center gap-1.5 px-2 py-1 text-[12.5px] font-mono-code truncate max-w-[260px] cursor-pointer transition-colors"
            style={{
              backgroundColor: 'var(--surface)',
              border: '1px solid var(--line)',
              borderRadius: 'var(--r-sm)',
              color: 'var(--ink-soft)',
            }}
          >
            <Folder size={13} style={{ color: 'var(--muted)', flexShrink: 0 }} />
            <span className="truncate">{basename(workspaceRoot)}</span>
          </button>
        )}

        {!isSimple && mode !== 'rpg' && gitSummary?.is_git && (
          <button
            type="button"
            onClick={onOpenChanges}
            title={`Git branch ${gitSummary.branch} (${gitSummary.dirty_count} changed)`}
            className="hidden lg:inline-flex items-center gap-1.5 px-2 py-1 text-[12px] font-mono-code cursor-pointer transition-colors"
            style={{
              backgroundColor: 'var(--surface)',
              border: '1px solid var(--line)',
              borderRadius: 'var(--r-sm)',
              color: 'var(--muted)',
            }}
          >
            <GitBranch size={12} style={{ color: gitSummary.dirty_count > 0 ? 'var(--status-warn)' : 'var(--action)' }} />
            <span className="truncate max-w-[120px]">{gitSummary.branch}</span>
            {gitSummary.dirty_count > 0 && (
              <span className="tabular-nums" style={{ color: 'var(--status-warn)' }}>
                +{gitSummary.dirty_count}
              </span>
            )}
          </button>
        )}
      </div>

      {/* Right: Simple/Full toggle + Command Palette + GPU status + Grade + Inspector */}
      <div className="flex items-center gap-1.5 sm:gap-2 shrink-0">
        {onUiExperienceChange && (
          <div
            role="group"
            aria-label="Interface mode"
            className="inline-flex items-center p-0.5 gap-0.5"
            style={{
              backgroundColor: 'var(--surface)',
              border: '1px solid var(--line)',
              borderRadius: 'var(--r-sm)',
            }}
          >
            {(['simple', 'full'] as const).map((m) => {
              const active = uiExperience === m;
              return (
                <button
                  key={m}
                  type="button"
                  onClick={() => onUiExperienceChange(m)}
                  className="px-2 py-0.5 text-[11.5px] font-medium capitalize cursor-pointer transition-colors"
                  style={{
                    backgroundColor: active ? 'var(--surface-raised)' : 'transparent',
                    color: active ? 'var(--action)' : 'var(--muted)',
                    borderRadius: '3px',
                  }}
                >
                  {m}
                </button>
              );
            })}
          </div>
        )}
        {!isSimple && (
          <button
            type="button"
            onClick={onOpenPalette}
            className="hidden md:inline-flex items-center gap-2 px-2.5 h-8 text-[12px] cursor-pointer transition-colors"
            style={{
              backgroundColor: 'var(--surface)',
              border: '1px solid var(--line)',
              borderRadius: 'var(--r-sm)',
              color: 'var(--muted)',
            }}
            aria-label="Open command palette"
            title="Command palette (Ctrl+K)"
          >
            <Search size={12} />
            <span className="font-mono-code text-[11px]">Ctrl K</span>
          </button>
        )}
        <button
          type="button"
          onClick={onOpenCompute}
          className="inline-flex items-center gap-1.5 px-2 h-8 text-[12px] cursor-pointer transition-colors"
          style={{
            backgroundColor: 'var(--surface)',
            border: '1px solid var(--line)',
            borderRadius: 'var(--r-sm)',
            color: 'var(--ink)',
          }}
          aria-label="Open compute bridge status"
        >
          <span
            className="w-2 h-2 rounded-full shrink-0"
            style={{
              backgroundColor: connected ? 'var(--status-ok)' : 'var(--status-warn)',
            }}
          />
          <Cpu size={13} style={{ color: 'var(--muted)' }} />
          {connected ? (
            <span className="hidden sm:flex items-center gap-2 tabular-nums">
              <span className="font-medium truncate max-w-[130px]">{gpuStatus?.gpu_name || 'Colab GPU'}</span>
              {usedGb && totalGb && (
                <span className="font-mono-code text-[12px]" style={{ color: 'var(--muted)' }}>
                  {usedGb}/{totalGb} GB
                </span>
              )}
              {typeof gpuStatus?.llm_ctx_size === 'number' && gpuStatus.llm_ctx_size >= 512 && (
                <span
                  className="font-mono-code text-[11.5px] hidden lg:inline"
                  style={{ color: 'var(--muted)' }}
                  title={`Live Colab LLM context window: ${gpuStatus.llm_ctx_size.toLocaleString()} tokens`}
                >
                  ctx {Math.round(gpuStatus.llm_ctx_size / 1024)}K
                </span>
              )}
              <span
                className="font-mono-code text-[11.5px] px-1.5 py-0.5"
                style={{
                  backgroundColor: 'var(--surface-inset)',
                  border: '1px solid var(--line)',
                  borderRadius: '3px',
                  color: 'var(--action)',
                }}
              >
                {gpuStatus?.active_mode ?? 'idle'}
              </span>
            </span>
          ) : (
            <span className="hidden sm:inline" style={{ color: 'var(--muted)' }}>GPU offline</span>
          )}
        </button>

        {!isSimple && onOpenShortcuts && (
          <button
            type="button"
            className="btn-icon hidden sm:inline-flex"
            onClick={onOpenShortcuts}
            aria-label="Keyboard shortcuts"
            title="Keyboard shortcuts (Ctrl+/)"
          >
            <HelpCircle size={15} />
          </button>
        )}

        <button
          type="button"
          className="btn-icon"
          onClick={onToggleGrade}
          aria-label={grade === 'evening' ? 'Switch to light studio grade' : 'Switch to evening studio grade'}
          title={grade === 'evening' ? 'Light studio' : 'Evening studio'}
        >
          {grade === 'evening' ? <Sun size={15} /> : <Moon size={15} />}
        </button>

        {!isSimple && (
          <button
            type="button"
            className="btn-icon"
            onClick={onToggleInspector}
            aria-label={inspectorOpen ? 'Hide inspector drawer' : 'Show inspector drawer'}
            aria-pressed={inspectorOpen}
            title={inspectorOpen ? 'Hide inspector' : 'Show inspector'}
            style={
              inspectorOpen
                ? {
                    backgroundColor: 'var(--surface-raised)',
                    color: 'var(--ink)',
                    borderColor: 'var(--line-strong)',
                  }
                : undefined
            }
          >
            <PanelRight size={16} />
          </button>
        )}
      </div>
    </header>
  );
}
