import { useEffect, useState } from 'react';
import {
  Check,
  ChevronDown,
  ChevronRight,
  ExternalLink,
  FileCode,
  GitBranch,
  Globe,
  History,
  Image as ImageIcon,
  Monitor,
  Paperclip,
  RefreshCw,
  RotateCcw,
  Save,
  Search,
  Smartphone,
  Terminal,
  X,
} from 'lucide-react';
import type {
  BrowserState,
  ChangesOverview,
  FileTreeNode,
  InspectorTab,
  MessageAttachment,
  TerminalExecResult,
} from '../types';
import { killTerminalRun, execTerminalCommand, getPreviewUrl, getRawFileUrl, isHtmlPath, isImagePath, navigateBrowser, streamTerminalCommand } from '../api';
import { collectHtmlFiles, formatRelativeTime } from '../utils';

interface TerminalEntry {
  id: string;
  command: string;
  result: TerminalExecResult;
}

interface InspectorDrawerProps {
  width: number;
  activeTab: InspectorTab;
  onTabChange: (tab: InspectorTab) => void;
  onClose: () => void;
  // Editor state
  openFilePath: string | null;
  fileContent: string;
  fileDirty: boolean;
  fileLoading: boolean;
  fileError: string | null;
  onFileContentChange: (content: string) => void;
  onSaveFile: () => Promise<void>;
  onReloadFile: () => void;
  // Preview state
  fileTree: FileTreeNode[];
  previewPath: string;
  onPreviewPathChange: (path: string) => void;
  previewRevision: number;
  onReloadPreview: () => void;
  // Browser state
  browserState: BrowserState | null;
  onRefreshBrowser: () => void;
  // Changes & Checkpoints state
  changesOverview: ChangesOverview | null;
  onRefreshChanges: () => void;
  onRestoreCheckpoint: (checkpointId: string) => Promise<void>;
  // Cross-view helpers
  onEditImageInStudio: (path: string, url: string) => void;
  onAttachToPrompt: (att: MessageAttachment) => void;
  onSendTerminalToHarness: (text: string) => void;
  initialTerminalCmd?: string | null;
  onClearInitialTerminalCmd?: () => void;
  isMobile?: boolean;
}

export function InspectorDrawer({
  width,
  activeTab,
  onTabChange,
  onClose,
  openFilePath,
  fileContent,
  fileDirty,
  fileLoading,
  fileError,
  onFileContentChange,
  onSaveFile,
  onReloadFile,
  fileTree,
  previewPath,
  onPreviewPathChange,
  previewRevision,
  onReloadPreview,
  browserState,
  onRefreshBrowser,
  changesOverview,
  onRefreshChanges,
  onRestoreCheckpoint,
  onEditImageInStudio,
  onAttachToPrompt,
  onSendTerminalToHarness,
  initialTerminalCmd,
  onClearInitialTerminalCmd,
  isMobile = false,
}: InspectorDrawerProps) {
  const [saving, setSaving] = useState(false);
  const [savedToast, setSavedToast] = useState(false);
  const [editorFindOpen, setEditorFindOpen] = useState(false);
  const [editorFindQuery, setEditorFindQuery] = useState('');
  const [diffViewMode, setDiffViewMode] = useState<'unified' | 'split'>('unified');
  const [viewportMode, setViewportMode] = useState<'desktop' | 'mobile'>('desktop');
  const [pathDraft, setPathDraft] = useState(previewPath);
  const [browserUrlDraft, setBrowserUrlDraft] = useState(browserState?.url ?? '');
  const [browserBusy, setBrowserBusy] = useState(false);
  const [termCmd, setTermCmd] = useState('');
  const [termRunning, setTermRunning] = useState(false);
  const [termHistory, setTermHistory] = useState<string[]>([]);
  const [termHistIdx, setTermHistIdx] = useState(-1);
  const [termLogs, setTermLogs] = useState<TerminalEntry[]>([]);
  const [expandedCpId, setExpandedCpId] = useState<string | null>(null);
  const [restoringCpId, setRestoringCpId] = useState<string | null>(null);

  useEffect(() => {
    if (browserState?.url) setBrowserUrlDraft(browserState.url);
  }, [browserState?.url]);

  useEffect(() => {
    setPathDraft(previewPath);
  }, [previewPath]);

  useEffect(() => {
    if (initialTerminalCmd) {
      setTermCmd(initialTerminalCmd);
      onClearInitialTerminalCmd?.();
    }
  }, [initialTerminalCmd, onClearInitialTerminalCmd]);

  const htmlFiles = collectHtmlFiles(fileTree);
  const isImageFile = openFilePath ? isImagePath(openFilePath) : false;
  const isHtmlFile = openFilePath ? isHtmlPath(openFilePath) : false;

  const handleSave = async () => {
    if (!openFilePath || saving) return;
    setSaving(true);
    try {
      await onSaveFile();
      setSavedToast(true);
      setTimeout(() => setSavedToast(false), 1600);
    } finally {
      setSaving(false);
    }
  };

  // Ctrl+S inside editor
  useEffect(() => {
    if (activeTab !== 'editor' || !openFilePath || isImageFile) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') {
        e.preventDefault();
        void handleSave();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  });

  const effectivePreviewPath = previewPath || htmlFiles[0] || '';
  const iframeSrc = effectivePreviewPath
    ? getPreviewUrl(effectivePreviewPath, previewRevision)
    : '';

  const lineCount = fileContent ? fileContent.split('\n').length : 0;

  return (
    <aside
      aria-label="Contextual inspector"
      className={
        isMobile
          ? 'fixed top-12 bottom-0 left-0 right-0 z-40 flex flex-col shrink-0 overflow-hidden'
          : 'flex flex-col shrink-0 h-full overflow-hidden'
      }
      style={{
        width: isMobile ? '100%' : `${width}px`,
        backgroundColor: 'var(--surface)',
      }}
    >
      {/* Inspector Tab Header */}
      <div
        className="flex items-center justify-between px-2 h-11 shrink-0 select-none"
        style={{ borderBottom: '1px solid var(--line)' }}
      >
        <div role="tablist" aria-label="Inspector views" className="flex items-center gap-0.5 overflow-x-auto">
          {(
            [
              { id: 'editor', label: 'Editor', icon: FileCode },
              { id: 'preview', label: 'Preview', icon: Monitor },
              { id: 'browser', label: 'Browser', icon: Globe },
              { id: 'terminal', label: 'Terminal', icon: Terminal },
              { id: 'changes', label: 'Changes', icon: GitBranch },
            ] as const
          ).map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                role="tab"
                type="button"
                aria-selected={active}
                onClick={() => onTabChange(tab.id)}
                className="inline-flex items-center gap-1.5 px-2.5 h-8 text-[12.5px] font-medium cursor-pointer transition-colors relative"
                style={{
                  backgroundColor: active ? 'var(--surface-raised)' : 'transparent',
                  color: active ? 'var(--ink)' : 'var(--muted)',
                  borderRadius: 'var(--r-sm)',
                }}
              >
                <Icon size={13} style={{ color: active ? 'var(--action)' : 'var(--muted)' }} />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </div>

        <button
          type="button"
          className="btn-icon"
          onClick={onClose}
          aria-label="Close inspector drawer"
          title="Close inspector"
        >
          <X size={15} />
        </button>
      </div>

      {/* TAB 1: FILE EDITOR */}
      {activeTab === 'editor' && (
        <div className="flex flex-col flex-1 min-h-0">
          {!openFilePath ? (
            <div className="flex-1 flex flex-col items-center justify-center p-6 text-center gap-2">
              <FileCode size={22} style={{ color: 'var(--muted)' }} />
              <p className="text-[14px] font-medium" style={{ color: 'var(--ink)' }}>
                No file open
              </p>
              <p className="text-[13px] max-w-[260px]" style={{ color: 'var(--muted)' }}>
                Select any file in the workspace tree to view, edit, and save it directly.
              </p>
            </div>
          ) : (
            <>
              {/* File Toolbar */}
              <div
                className="flex items-center justify-between gap-2 px-3 py-2 shrink-0"
                style={{
                  borderBottom: '1px solid var(--line)',
                  backgroundColor: 'var(--bg)',
                }}
              >
                <div className="flex items-center gap-2 min-w-0">
                  <span
                    className="font-mono-code text-[12.5px] truncate"
                    style={{ color: 'var(--ink)' }}
                    title={openFilePath}
                  >
                    {openFilePath}
                  </span>
                  {fileDirty && (
                    <span className="text-[11.5px] font-medium shrink-0" style={{ color: 'var(--status-warn)' }}>
                      Unsaved
                    </span>
                  )}
                </div>

                <div className="flex items-center gap-1 shrink-0">
                  {isHtmlFile && (
                    <button
                      type="button"
                      className="btn-secondary !py-1 !px-2 !text-[12px]"
                      onClick={() => {
                        onPreviewPathChange(openFilePath);
                        onTabChange('preview');
                      }}
                    >
                      Preview
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn-icon !w-7 !h-7"
                    onClick={() =>
                      onAttachToPrompt({
                        path: openFilePath,
                        name: openFilePath.split('/').pop() ?? openFilePath,
                        preview_url: isImageFile ? getRawFileUrl(openFilePath) : undefined,
                      })
                    }
                    aria-label="Attach open file to prompt"
                    title="Attach to prompt"
                  >
                    <Paperclip size={13} />
                  </button>
                  {!isImageFile && (
                    <>
                      <button
                        type="button"
                        className="btn-icon !w-7 !h-7"
                        onClick={onReloadFile}
                        aria-label="Reload file from disk"
                        title="Reload"
                      >
                        <RefreshCw size={13} />
                      </button>
                      <button
                        type="button"
                        disabled={!fileDirty || saving}
                        onClick={() => void handleSave()}
                        className="btn-primary !py-1 !px-2.5 !text-[12px]"
                      >
                        {savedToast ? <Check size={12} /> : <Save size={12} />}
                        {savedToast ? 'Saved' : saving ? 'Saving...' : 'Save'}
                      </button>
                    </>
                  )}
                </div>
              </div>

              {fileError && (
                <div
                  className="px-3 py-2 text-[12.5px] shrink-0"
                  style={{
                    backgroundColor: 'var(--status-err-bg)',
                    color: 'var(--status-err)',
                    borderBottom: '1px solid var(--line)',
                  }}
                >
                  {fileError}
                </div>
              )}

              {fileLoading ? (
                <div className="p-4 text-[13px]" style={{ color: 'var(--muted)' }}>
                  Loading file...
                </div>
              ) : isImageFile ? (
                <div className="flex-1 overflow-auto p-4 flex flex-col items-center gap-3">
                  <div className="media-frame w-full">
                    <img
                      src={getRawFileUrl(openFilePath, previewRevision)}
                      alt={openFilePath}
                      className="w-full h-auto max-h-[520px] object-contain"
                      style={{ backgroundColor: 'var(--surface-inset)' }}
                    />
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      className="btn-primary !py-1.5 !px-3 !text-[12.5px]"
                      onClick={() =>
                        onEditImageInStudio(openFilePath, getRawFileUrl(openFilePath))
                      }
                    >
                      <ImageIcon size={13} />
                      Edit in image studio
                    </button>
                    <a
                      href={getRawFileUrl(openFilePath)}
                      download
                      className="btn-secondary !py-1.5 !px-3 !text-[12.5px]"
                    >
                      Download
                    </a>
                  </div>
                  {editorFindOpen && (
                    <div
                      className="flex items-center gap-2 px-3 py-1.5 shrink-0"
                      style={{ backgroundColor: 'var(--bg)', borderTop: '1px solid var(--line)' }}
                    >
                      <Search size={12} style={{ color: 'var(--muted)' }} />
                      <input
                        type="search"
                        value={editorFindQuery}
                        onChange={(e) => setEditorFindQuery(e.target.value)}
                        placeholder="Find in file..."
                        className="field-input !py-1 !px-2 !text-[12px] font-mono-code flex-1"
                        autoFocus
                      />
                      {editorFindQuery && (
                        <span className="font-mono-code text-[11px] tabular-nums" style={{ color: 'var(--muted)' }}>
                          {fileContent.toLowerCase().split(editorFindQuery.toLowerCase()).length - 1} matches
                        </span>
                      )}
                      <button
                        type="button"
                        onClick={() => {
                          setEditorFindOpen(false);
                          setEditorFindQuery('');
                        }}
                        className="btn-icon !w-6 !h-6"
                        aria-label="Close find bar"
                      >
                        <X size={12} />
                      </button>
                    </div>
                  )}
                </div>
              ) : (
                <div className="flex-1 flex flex-col min-h-0">
                  <div className="flex-1 flex min-h-0 overflow-auto" style={{ backgroundColor: 'var(--code-bg)' }}>
                    <div
                      aria-hidden="true"
                      className="py-3 px-2 text-right font-mono-code text-[12px] leading-[1.6] select-none shrink-0 tabular-nums"
                      style={{
                        color: 'var(--muted)',
                        borderRight: '1px solid var(--line)',
                        minWidth: '40px',
                      }}
                    >
                      {Array.from({ length: Math.max(1, lineCount) }, (_, idx) => (
                        <div key={idx}>{idx + 1}</div>
                      ))}
                    </div>
                    <textarea
                      value={fileContent}
                      onChange={(e) => onFileContentChange(e.target.value)}
                      onKeyDown={(e) => {
                        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') {
                          e.preventDefault();
                          if (fileDirty && !saving) void handleSave();
                          return;
                        }
                        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'f') {
                          e.preventDefault();
                          setEditorFindOpen((v) => !v);
                          return;
                        }
                        if (e.key === 'Tab') {
                          e.preventDefault();
                          const target = e.currentTarget;
                          const start = target.selectionStart;
                          const end = target.selectionEnd;
                          const next = `${fileContent.slice(0, start)}  ${fileContent.slice(end)}`;
                          onFileContentChange(next);
                          requestAnimationFrame(() => {
                            target.selectionStart = target.selectionEnd = start + 2;
                          });
                        }
                      }}
                      spellCheck={false}
                      aria-label={`Editor for ${openFilePath}`}
                      className="flex-1 w-full min-h-full resize-none border-0 p-3 font-mono-code text-[13px] leading-[1.6] focus:outline-none"
                      style={{
                        backgroundColor: 'transparent',
                        color: 'var(--ink)',
                      }}
                    />
                  </div>
                  <div
                    className="flex items-center justify-between px-3 py-1.5 text-[11.5px] font-mono-code shrink-0 tabular-nums"
                    style={{
                      backgroundColor: 'var(--bg)',
                      borderTop: '1px solid var(--line)',
                      color: 'var(--muted)',
                    }}
                  >
                    <span>{lineCount} lines</span>
                    <span>Ctrl+S to save</span>
                  </div>
                  {editorFindOpen && (
                    <div
                      className="flex items-center gap-2 px-3 py-1.5 shrink-0"
                      style={{ backgroundColor: 'var(--bg)', borderTop: '1px solid var(--line)' }}
                    >
                      <Search size={12} style={{ color: 'var(--muted)' }} />
                      <input
                        type="search"
                        value={editorFindQuery}
                        onChange={(e) => setEditorFindQuery(e.target.value)}
                        placeholder="Find in file..."
                        className="field-input !py-1 !px-2 !text-[12px] font-mono-code flex-1"
                        autoFocus
                      />
                      {editorFindQuery && (
                        <span className="font-mono-code text-[11px] tabular-nums" style={{ color: 'var(--muted)' }}>
                          {fileContent.toLowerCase().split(editorFindQuery.toLowerCase()).length - 1} matches
                        </span>
                      )}
                      <button
                        type="button"
                        onClick={() => {
                          setEditorFindOpen(false);
                          setEditorFindQuery('');
                        }}
                        className="btn-icon !w-6 !h-6"
                        aria-label="Close find bar"
                      >
                        <X size={12} />
                      </button>
                    </div>
                  )}
                </div>
              )}
            </>
          )}
        </div>
      )}

      {/* TAB 2: LIVE WEBSITE PREVIEW */}
      {activeTab === 'preview' && (
        <div className="flex flex-col flex-1 min-h-0">
          <div
            className="p-2.5 space-y-2 shrink-0"
            style={{
              backgroundColor: 'var(--bg)',
              borderBottom: '1px solid var(--line)',
            }}
          >
            <div className="flex items-center gap-1.5">
              {htmlFiles.length > 0 && (
                <select
                  aria-label="Select workspace HTML page"
                  value={htmlFiles.includes(effectivePreviewPath) ? effectivePreviewPath : ''}
                  onChange={(e) => {
                    if (e.target.value) onPreviewPathChange(e.target.value);
                  }}
                  className="field-input !py-1.5 !px-2 !text-[12.5px] !w-auto max-w-[170px] font-mono-code"
                >
                  {htmlFiles.map((p) => (
                    <option key={p} value={p}>
                      {p}
                    </option>
                  ))}
                </select>
              )}

              <form
                className="flex-1 flex items-center gap-1"
                onSubmit={(e) => {
                  e.preventDefault();
                  onPreviewPathChange(pathDraft.trim());
                  onReloadPreview();
                }}
              >
                <input
                  type="text"
                  value={pathDraft}
                  onChange={(e) => setPathDraft(e.target.value)}
                  placeholder="site/index.html"
                  aria-label="Preview file path"
                  className="field-input !py-1.5 !px-2 !text-[12.5px] font-mono-code"
                />
              </form>

              <button
                type="button"
                className="btn-icon !w-7 !h-7"
                onClick={onReloadPreview}
                aria-label="Reload preview"
                title="Reload preview"
              >
                <RefreshCw size={13} />
              </button>

              {effectivePreviewPath && (
                <a
                  href={getPreviewUrl(effectivePreviewPath)}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="btn-icon !w-7 !h-7"
                  aria-label="Open preview in new tab"
                  title="Open in new tab"
                >
                  <ExternalLink size={13} />
                </a>
              )}
            </div>

            <div className="flex items-center justify-between">
              <span className="text-[12px] font-mono-code truncate" style={{ color: 'var(--muted)' }}>
                {effectivePreviewPath ? `/preview/${effectivePreviewPath}` : 'No HTML file selected'}
              </span>
              <div
                className="inline-flex items-center p-0.5"
                style={{
                  backgroundColor: 'var(--surface)',
                  border: '1px solid var(--line)',
                  borderRadius: 'var(--r-sm)',
                }}
              >
                <button
                  type="button"
                  onClick={() => setViewportMode('desktop')}
                  aria-pressed={viewportMode === 'desktop'}
                  aria-label="Desktop viewport"
                  className="inline-flex items-center gap-1 px-2 py-0.5 text-[11.5px] cursor-pointer"
                  style={{
                    backgroundColor: viewportMode === 'desktop' ? 'var(--surface-raised)' : 'transparent',
                    color: viewportMode === 'desktop' ? 'var(--ink)' : 'var(--muted)',
                    borderRadius: '3px',
                  }}
                >
                  <Monitor size={12} />
                  Desktop
                </button>
                <button
                  type="button"
                  onClick={() => setViewportMode('mobile')}
                  aria-pressed={viewportMode === 'mobile'}
                  aria-label="Mobile 390px viewport"
                  className="inline-flex items-center gap-1 px-2 py-0.5 text-[11.5px] cursor-pointer"
                  style={{
                    backgroundColor: viewportMode === 'mobile' ? 'var(--surface-raised)' : 'transparent',
                    color: viewportMode === 'mobile' ? 'var(--ink)' : 'var(--muted)',
                    borderRadius: '3px',
                  }}
                >
                  <Smartphone size={12} />
                  390px
                </button>
              </div>
            </div>
          </div>

          {/* Embedded Website Iframe */}
          <div
            className="flex-1 min-h-0 overflow-auto flex justify-center p-2"
            style={{ backgroundColor: 'var(--surface-inset)' }}
          >
            {effectivePreviewPath ? (
              <iframe
                key={`${effectivePreviewPath}-${previewRevision}`}
                src={iframeSrc}
                title={`Live website preview: ${effectivePreviewPath}`}
                className="h-full bg-white transition-all"
                style={{
                  width: viewportMode === 'mobile' ? '390px' : '100%',
                  maxWidth: '100%',
                  border: '1px solid var(--line-strong)',
                  borderRadius: 'var(--r-sm)',
                }}
              />
            ) : (
              <div className="flex flex-col items-center justify-center text-center p-6 gap-2">
                <Monitor size={22} style={{ color: 'var(--muted)' }} />
                <p className="text-[14px] font-medium" style={{ color: 'var(--ink)' }}>
                  No HTML page in workspace
                </p>
                <p className="text-[13px] max-w-[270px]" style={{ color: 'var(--muted)' }}>
                  Ask the harness to build a website or type an HTML path above to preview it live.
                </p>
              </div>
            )}
          </div>
        </div>
      )}

      {/* TAB 3: LIVE PLAYWRIGHT BROWSER */}
      {activeTab === 'browser' && (
        <div className="flex flex-col flex-1 min-h-0">
          <form
            className="flex items-center gap-1.5 px-2.5 py-2 shrink-0"
            style={{
              backgroundColor: 'var(--bg)',
              borderBottom: '1px solid var(--line)',
            }}
            onSubmit={async (e) => {
              e.preventDefault();
              if (!browserUrlDraft.trim() || browserBusy) return;
              setBrowserBusy(true);
              try {
                await navigateBrowser(browserUrlDraft.trim());
                onRefreshBrowser();
              } finally {
                setBrowserBusy(false);
              }
            }}
          >
            <input
              type="text"
              value={browserUrlDraft}
              onChange={(e) => setBrowserUrlDraft(e.target.value)}
              placeholder="https://example.com"
              aria-label="Browser URL"
              className="field-input !py-1 !px-2 !text-[12px] font-mono-code flex-1"
            />
            <button type="submit" disabled={browserBusy} className="btn-secondary !py-1 !px-2 !text-[12px]">
              {browserBusy ? '...' : 'Go'}
            </button>
            <button
              type="button"
              className="btn-icon !w-7 !h-7 shrink-0"
              onClick={onRefreshBrowser}
              aria-label="Refresh browser state"
              title="Refresh browser state"
            >
              <RefreshCw size={13} />
            </button>
          </form>

          <div
            className="flex-1 overflow-auto p-3 flex flex-col gap-3"
            style={{ backgroundColor: 'var(--surface-inset)' }}
          >
            {browserState?.screenshot_url ? (
              <>
                <div className="media-frame">
                  <img
                    src={browserState.screenshot_url}
                    alt={browserState.title ? `Screenshot of ${browserState.title}` : 'Live browser screenshot'}
                    className="w-full h-auto block"
                  />
                </div>
                <div className="flex items-center justify-between text-[12px]" style={{ color: 'var(--muted)' }}>
                  <span>
                    Updated {formatRelativeTime(browserState.updated_at)}
                  </span>
                  <a
                    href={browserState.screenshot_url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1 underline"
                    style={{ color: 'var(--action)' }}
                  >
                    Open full image
                    <ExternalLink size={12} />
                  </a>
                </div>
              </>
            ) : (
              <div className="flex-1 flex flex-col items-center justify-center text-center p-6 gap-2">
                <Globe size={22} style={{ color: 'var(--muted)' }} />
                <p className="text-[14px] font-medium" style={{ color: 'var(--ink)' }}>
                  Browser session idle
                </p>
                <p className="text-[13px] max-w-[270px]" style={{ color: 'var(--muted)' }}>
                  When the agent calls browser_navigate, browser_click, or browser_screenshot, the live capture appears here.
                </p>
              </div>
            )}
          </div>
        </div>
      )}

      {/* TAB 4: WORKSPACE TERMINAL */}
      {activeTab === 'terminal' && (
        <div className="flex flex-col flex-1 min-h-0">
          <div
            className="flex items-center justify-between gap-2 px-3 py-2 shrink-0 flex-wrap"
            style={{
              backgroundColor: 'var(--bg)',
              borderBottom: '1px solid var(--line)',
            }}
          >
            <div className="flex items-center gap-1.5 flex-wrap">
              <span className="font-mono-code text-[12px] mr-1" style={{ color: 'var(--muted)' }}>
                Shell
              </span>
              {['git status', 'git diff --stat', 'pytest', 'npm run build'].map((quick) => (
                <button
                  key={quick}
                  type="button"
                  disabled={termRunning}
                  onClick={() => setTermCmd(quick)}
                  className="px-1.5 py-0.5 font-mono-code text-[11px] cursor-pointer transition-colors"
                  style={{
                    backgroundColor: 'var(--surface)',
                    border: '1px solid var(--line)',
                    borderRadius: '3px',
                    color: 'var(--ink-soft)',
                  }}
                >
                  {quick}
                </button>
              ))}
            </div>
            <button
              type="button"
              onClick={() => setTermLogs([])}
              className="btn-secondary !py-0.5 !px-2 !text-[11.5px]"
            >
              Clear
            </button>
          </div>

          <div
            className="flex-1 overflow-y-auto p-3 space-y-3 font-mono-code text-[12px]"
            style={{ backgroundColor: 'var(--code-bg)' }}
          >
            {termLogs.length === 0 ? (
              <div style={{ color: 'var(--muted)' }}>
                Run any command inside your mounted workspace (e.g. `git status`, `pytest`, `npm run build`).
              </div>
            ) : (
              termLogs.map((entry) => (
                <div
                  key={entry.id}
                  className="p-2.5 space-y-1.5"
                  style={{
                    backgroundColor: 'var(--surface)',
                    border: '1px solid var(--line)',
                    borderRadius: 'var(--r-sm)',
                  }}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span style={{ color: 'var(--action)' }}>$ {entry.command}</span>
                    <div className="flex items-center gap-2 shrink-0">
                      <span
                        style={{
                          color:
                            entry.result.exit_code === -999
                              ? 'var(--action)'
                              : entry.result.ok
                                ? 'var(--status-ok)'
                                : 'var(--status-err)',
                        }}
                      >
                        {entry.result.exit_code === -999 ? 'streaming...' : `exit ${entry.result.exit_code}`}
                      </span>
                      {entry.result.exit_code === -999 && entry.result.cwd && (
                        <button
                          type="button"
                          onClick={() => void killTerminalRun(entry.result.cwd!)}
                          className="underline cursor-pointer text-[11px]"
                          style={{ color: 'var(--status-err)' }}
                        >
                          Stop
                        </button>
                      )}
                      {entry.result.exit_code !== -999 && (
                        <button
                          type="button"
                          onClick={() =>
                            onSendTerminalToHarness(
                              `Command: \`${entry.command}\` (exit ${entry.result.exit_code})\n\`\`\`\n${(entry.result.stdout || '') + (entry.result.stderr || '')}\n\`\`\``,
                            )
                          }
                          className="underline cursor-pointer text-[11px]"
                          style={{ color: 'var(--muted)' }}
                        >
                          Send to agent
                        </button>
                      )}
                    </div>
                  </div>
                  {(entry.result.stdout || entry.result.stderr || entry.result.error) && (
                    <pre className="m-0 whitespace-pre-wrap break-words" style={{ color: 'var(--ink-soft)' }}>
                      {[entry.result.stdout, entry.result.stderr, entry.result.error].filter(Boolean).join('\n')}
                    </pre>
                  )}
                </div>
              ))
            )}
          </div>

          <form
            className="flex items-center gap-1.5 p-2 shrink-0"
            style={{
              backgroundColor: 'var(--bg)',
              borderTop: '1px solid var(--line)',
            }}
            onSubmit={async (e) => {
              e.preventDefault();
              const cmd = termCmd.trim();
              if (!cmd || termRunning) return;
              setTermRunning(true);
              setTermHistory((prev) => [cmd, ...prev.slice(0, 30)]);
              setTermHistIdx(-1);
              setTermCmd('');
              const entryId = `t-${Date.now()}`;
              setTermLogs((prev) => [
                ...prev,
                {
                  id: entryId,
                  command: cmd,
                  result: { ok: true, exit_code: -999, stdout: '', stderr: '' },
                },
              ]);
              try {
                await streamTerminalCommand(cmd, (evt) => {
                  setTermLogs((prev) =>
                    prev.map((item) => {
                      if (item.id !== entryId) return item;
                      if (evt.event === 'start') {
                        return { ...item, result: { ...item.result, cwd: String(evt.data.run_id ?? '') } };
                      }
                      if (evt.event === 'stdout') {
                        return {
                          ...item,
                          result: { ...item.result, stdout: item.result.stdout + String(evt.data.chunk ?? '') },
                        };
                      }
                      if (evt.event === 'stderr') {
                        return {
                          ...item,
                          result: { ...item.result, stderr: item.result.stderr + String(evt.data.chunk ?? '') },
                        };
                      }
                      if (evt.event === 'done') {
                        return {
                          ...item,
                          result: {
                            ...item.result,
                            ok: Boolean(evt.data.ok),
                            exit_code: Number(evt.data.exit_code ?? 0),
                          },
                        };
                      }
                      return item;
                    }),
                  );
                });
              } catch (err) {
                try {
                  const res = await execTerminalCommand(cmd, '.');
                  setTermLogs((prev) =>
                    prev.map((item) => (item.id === entryId ? { ...item, result: res } : item)),
                  );
                } catch {
                  setTermLogs((prev) =>
                    prev.map((item) =>
                      item.id === entryId
                        ? {
                            ...item,
                            result: {
                              ok: false,
                              exit_code: -1,
                              stdout: item.result.stdout,
                              stderr: item.result.stderr,
                              error: err instanceof Error ? err.message : 'Execution failed',
                            },
                          }
                        : item,
                    ),
                  );
                }
              } finally {
                setTermRunning(false);
              }
            }}
          >
            <input
              type="text"
              value={termCmd}
              onChange={(e) => setTermCmd(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'ArrowUp' && termHistory.length > 0) {
                  e.preventDefault();
                  const next = Math.min(termHistory.length - 1, termHistIdx + 1);
                  setTermHistIdx(next);
                  setTermCmd(termHistory[next]);
                } else if (e.key === 'ArrowDown') {
                  e.preventDefault();
                  if (termHistIdx <= 0) {
                    setTermHistIdx(-1);
                    setTermCmd('');
                  } else {
                    const next = termHistIdx - 1;
                    setTermHistIdx(next);
                    setTermCmd(termHistory[next]);
                  }
                }
              }}
              placeholder="Run command in workspace..."
              aria-label="Workspace terminal command"
              className="field-input !py-1.5 !px-2 !text-[12.5px] font-mono-code flex-1"
            />
            <button type="submit" disabled={termRunning} className="btn-primary !py-1.5 !px-3 !text-[12px]">
              {termRunning ? 'Running...' : 'Run'}
            </button>
          </form>
        </div>
      )}

      {/* TAB 5: CHANGES & CHECKPOINTS */}
      {activeTab === 'changes' && (
        <div className="flex flex-col flex-1 min-h-0">
          <div
            className="flex items-center justify-between px-3 py-2 shrink-0"
            style={{
              backgroundColor: 'var(--bg)',
              borderBottom: '1px solid var(--line)',
            }}
          >
            <span className="text-[12px] font-medium" style={{ color: 'var(--muted)' }}>
              Checkpoints & Git Diff
            </span>
            <button
              type="button"
              className="btn-icon !w-7 !h-7"
              onClick={onRefreshChanges}
              aria-label="Refresh changes and checkpoints"
              title="Refresh"
            >
              <RefreshCw size={13} />
            </button>
          </div>

          <div className="flex-1 overflow-y-auto p-3 space-y-4">
            {/* Turn Checkpoints */}
            <section className="space-y-2">
              <div className="flex items-center gap-1.5 text-[12px] font-medium" style={{ color: 'var(--ink-soft)' }}>
                <History size={13} style={{ color: 'var(--action)' }} />
                <span>Turn checkpoints ({changesOverview?.checkpoints?.length ?? 0})</span>
              </div>
              {(!changesOverview?.checkpoints || changesOverview.checkpoints.length === 0) ? (
                <p className="text-[12.5px] m-0" style={{ color: 'var(--muted)' }}>
                  No file checkpoints yet. Any turn that writes or edits files creates an automatic restore point.
                </p>
              ) : (
                changesOverview.checkpoints.map((cp) => {
                  const open = expandedCpId === cp.id;
                  return (
                    <div
                      key={cp.id}
                      className="overflow-hidden"
                      style={{
                        backgroundColor: 'var(--bg)',
                        border: '1px solid var(--line)',
                        borderRadius: 'var(--r-sm)',
                      }}
                    >
                      <div className="flex items-center justify-between gap-2 px-2.5 py-2">
                        <button
                          type="button"
                          onClick={() => setExpandedCpId(open ? null : cp.id)}
                          className="flex items-center gap-1.5 min-w-0 flex-1 text-left cursor-pointer"
                        >
                          {open ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
                          <span className="text-[12.5px] truncate" style={{ color: 'var(--ink)' }}>
                            {cp.label}
                          </span>
                          <span className="font-mono-code text-[11px] shrink-0" style={{ color: 'var(--muted)' }}>
                            ({cp.file_count})
                          </span>
                        </button>
                        <button
                          type="button"
                          disabled={restoringCpId === cp.id}
                          onClick={async () => {
                            setRestoringCpId(cp.id);
                            try {
                              await onRestoreCheckpoint(cp.id);
                            } finally {
                              setRestoringCpId(null);
                            }
                          }}
                          className="btn-secondary !py-0.5 !px-2 !text-[11px] shrink-0"
                        >
                          <RotateCcw size={11} />
                          {restoringCpId === cp.id ? 'Restoring...' : 'Restore'}
                        </button>
                      </div>
                      {open && (
                        <div className="px-2.5 pb-2.5 space-y-2" style={{ borderTop: '1px solid var(--line)' }}>
                          {cp.files.map((f) => (
                            <div key={f.path} className="pt-2 space-y-1">
                              <div className="flex items-center justify-between text-[11.5px] font-mono-code">
                                <span style={{ color: 'var(--ink-soft)' }}>{f.path}</span>
                                <span style={{ color: 'var(--muted)' }}>{f.action}</span>
                              </div>
                              {f.diff && (
                                <pre
                                  className="m-0 p-2 font-mono-code text-[11px] overflow-x-auto max-h-[160px]"
                                  style={{
                                    backgroundColor: 'var(--code-bg)',
                                    border: '1px solid var(--line)',
                                    borderRadius: '3px',
                                  }}
                                >
                                  {f.diff.split('\n').map((line, i) => (
                                    <div
                                      key={i}
                                      style={{
                                        color: line.startsWith('+')
                                          ? 'var(--diff-add-ink)'
                                          : line.startsWith('-')
                                            ? 'var(--diff-del-ink)'
                                            : 'var(--muted)',
                                      }}
                                    >
                                      {line}
                                    </div>
                                  ))}
                                </pre>
                              )}
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  );
                })
              )}
            </section>

            {/* Git Working Tree Diff */}
            {changesOverview?.git?.is_git && (
              <section className="space-y-2 pt-2" style={{ borderTop: '1px solid var(--line)' }}>
                <div className="flex items-center justify-between text-[12px]">
                  <span className="font-medium" style={{ color: 'var(--ink-soft)' }}>
                    Git ({changesOverview.git.branch})
                  </span>
                  <div className="flex items-center gap-2">
                    <div
                      role="group"
                      aria-label="Diff view mode"
                      className="inline-flex p-0.5"
                      style={{
                        backgroundColor: 'var(--surface-inset)',
                        border: '1px solid var(--line)',
                        borderRadius: '3px',
                      }}
                    >
                      {(['unified', 'split'] as const).map((dm) => (
                        <button
                          key={dm}
                          type="button"
                          onClick={() => setDiffViewMode(dm)}
                          className="px-1.5 py-0.5 text-[10.5px] font-mono-code cursor-pointer capitalize"
                          style={{
                            backgroundColor: diffViewMode === dm ? 'var(--surface-raised)' : 'transparent',
                            color: diffViewMode === dm ? 'var(--action)' : 'var(--muted)',
                            borderRadius: '2px',
                          }}
                        >
                          {dm}
                        </button>
                      ))}
                    </div>
                    <span className="font-mono-code" style={{ color: 'var(--muted)' }}>
                      {changesOverview.git.dirty_files.length} changed
                    </span>
                  </div>
                </div>
                {changesOverview.git.dirty_files.length > 0 && (
                  <pre
                    className="m-0 p-2 font-mono-code text-[11.5px] overflow-x-auto"
                    style={{
                      backgroundColor: 'var(--code-bg)',
                      border: '1px solid var(--line)',
                      borderRadius: 'var(--r-sm)',
                      color: 'var(--ink-soft)',
                    }}
                  >
                    {changesOverview.git.dirty_files.join('\n')}
                  </pre>
                )}
                {changesOverview.git.diff && (
                  diffViewMode === 'unified' ? (
                    <pre
                      className="m-0 p-2 font-mono-code text-[11px] overflow-x-auto max-h-[260px]"
                      style={{
                        backgroundColor: 'var(--code-bg)',
                        border: '1px solid var(--line)',
                        borderRadius: 'var(--r-sm)',
                      }}
                    >
                      {changesOverview.git.diff.split('\n').map((line, i) => (
                        <div
                          key={i}
                          style={{
                            color: line.startsWith('+')
                              ? 'var(--diff-add-ink)'
                              : line.startsWith('-')
                                ? 'var(--diff-del-ink)'
                                : 'var(--muted)',
                          }}
                        >
                          {line}
                        </div>
                      ))}
                    </pre>
                  ) : (
                    <div
                      className="overflow-x-auto max-h-[260px] font-mono-code text-[11px]"
                      style={{
                        backgroundColor: 'var(--code-bg)',
                        border: '1px solid var(--line)',
                        borderRadius: 'var(--r-sm)',
                      }}
                    >
                      <div className="grid grid-cols-2 min-w-[360px]">
                        <div className="p-2 space-y-0.5" style={{ borderRight: '1px solid var(--line)' }}>
                          {changesOverview.git.diff
                            .split('\n')
                            .filter((l) => !l.startsWith('+') || l.startsWith('+++'))
                            .map((line, i) => (
                              <div
                                key={i}
                                className="whitespace-pre-wrap break-all"
                                style={{
                                  color: line.startsWith('-') ? 'var(--diff-del-ink)' : 'var(--muted)',
                                }}
                              >
                                {line}
                              </div>
                            ))}
                        </div>
                        <div className="p-2 space-y-0.5">
                          {changesOverview.git.diff
                            .split('\n')
                            .filter((l) => !l.startsWith('-') || l.startsWith('---'))
                            .map((line, i) => (
                              <div
                                key={i}
                                className="whitespace-pre-wrap break-all"
                                style={{
                                  color: line.startsWith('+') ? 'var(--diff-add-ink)' : 'var(--muted)',
                                }}
                              >
                                {line}
                              </div>
                            ))}
                        </div>
                      </div>
                    </div>
                  )
                )}
              </section>
            )}
          </div>
        </div>
      )}
    </aside>
  );
}
