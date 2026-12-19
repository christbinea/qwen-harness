import { useRef, useState, type DragEvent } from 'react';
import {
  BookMarked,
  Check,
  ChevronDown,
  ChevronRight,
  Clock,
  Cpu,
  Dices,
  Eye,
  File,
  FileCode,
  FilePlus,
  FileText,
  Folder,
  FolderOpen,
  FolderPlus,
  FolderUp,
  Globe,
  Image as ImageIcon,
  MessageSquare,
  Paperclip,
  Pencil,
  Pin,
  Plus,
  RefreshCw,
  Search,
  Trash2,
  Upload,
  Wrench,
  X,
} from 'lucide-react';
import type { FileTreeNode, MessageAttachment, SessionSummary, UiExperience, WorkbenchMode, WorkspaceSearchMatch } from '../types';
import { getRawFileUrl, isHtmlPath, isImagePath, searchWorkspaceFiles } from '../api';
import { basename, extractDroppedFiles, formatRelativeTime } from '../utils';

interface LeftRailProps {
  width: number;
  mode: WorkbenchMode;
  onModeChange: (mode: WorkbenchMode) => void;
  sessions: SessionSummary[];
  activeSessionId: string | null;
  runningSessionIds: Set<string>;
  approvalSessionIds: Set<string>;
  onSelectSession: (id: string) => void;
  onCreateSession: () => void;
  onRenameSession: (id: string, title: string) => void;
  onPinSession?: (id: string, pinned: boolean) => void;
  onDeleteSession: (id: string) => void;
  rpgSessions?: SessionSummary[];
  activeRpgSessionId?: string | null;
  onSelectRpgSession?: (id: string) => void;
  onCreateRpgSession?: () => void;
  onRenameRpgSession?: (id: string, title: string) => void;
  onPinRpgSession?: (id: string, pinned: boolean) => void;
  onDeleteRpgSession?: (id: string) => void;
  pinnedFiles?: string[];
  onTogglePinFile?: (relPath: string) => void;
  workspaceRoot: string;
  fileTree: FileTreeNode[];
  activeFilePath: string | null;
  hasRules: boolean;
  showMountForm: boolean;
  onToggleMountForm: (show: boolean) => void;
  onMountWorkspace: (path: string, createIfMissing: boolean) => Promise<void>;
  onRefreshFiles: () => void;
  onUploadEntries: (entries: Array<{ file: File; relativePath: string }>) => Promise<void>;
  onCreateFile: (relPath: string) => Promise<void>;
  onCreateFolder: (relPath: string) => Promise<void>;
  uiExperience?: UiExperience;
  isMobile?: boolean;
  onCloseMobile?: () => void;
  onOpenFileInInspector: (relPath: string) => void;
  onOpenHtmlPreview: (relPath: string) => void;
  onAttachToPrompt: (att: MessageAttachment) => void;
  onDeleteFile: (relPath: string) => Promise<void>;
}

const NAV_ITEMS: Array<{ id: WorkbenchMode; label: string; icon: typeof MessageSquare }> = [
  { id: 'harness', label: 'Harness', icon: MessageSquare },
  { id: 'rpg', label: '???', icon: Dices },
  { id: 'studio', label: 'Image studio', icon: ImageIcon },
  { id: 'memory', label: 'Memory', icon: BookMarked },
  { id: 'mcp', label: 'MCP & tools', icon: Wrench },
  { id: 'automations', label: 'Automations', icon: Clock },
  { id: 'compute', label: 'Compute', icon: Cpu },
];

function getFileIcon(node: FileTreeNode) {
  if (node.type === 'directory') return Folder;
  if (isImagePath(node.name, node.mime_type)) return ImageIcon;
  if (isHtmlPath(node.name)) return Globe;
  if (/\.(ts|tsx|js|jsx|py|css|json|rs|go|sh|ps1|yaml|yml|toml|sql)$/i.test(node.name)) {
    return FileCode;
  }
  if (/\.(md|txt|csv|log)$/i.test(node.name)) return FileText;
  return File;
}

interface TreeRowProps {
  node: FileTreeNode;
  depth: number;
  expandedDirs: Set<string>;
  activeFilePath: string | null;
  pinnedFiles?: string[];
  onToggleDir: (path: string) => void;
  onOpenFile: (path: string) => void;
  onOpenPreview: (path: string) => void;
  onAttach: (node: FileTreeNode) => void;
  onTogglePin?: (path: string) => void;
  onDelete: (path: string) => void;
}

function TreeRow({
  node,
  depth,
  expandedDirs,
  activeFilePath,
  pinnedFiles = [],
  onToggleDir,
  onOpenFile,
  onOpenPreview,
  onAttach,
  onTogglePin,
  onDelete,
}: TreeRowProps) {
  const isPinnedFile = pinnedFiles.includes(node.path);
  const isDir = node.type === 'directory';
  const isExpanded = expandedDirs.has(node.path);
  const isActive = !isDir && activeFilePath === node.path;
  const Icon = isDir ? (isExpanded ? FolderOpen : Folder) : getFileIcon(node);
  const isHtml = !isDir && isHtmlPath(node.name);

  return (
    <div>
      <div
        className="group flex items-center justify-between gap-1 py-1 pr-1.5 text-[13px] transition-colors"
        style={{
          paddingLeft: `${8 + depth * 14}px`,
          backgroundColor: isActive ? 'var(--surface-raised)' : 'transparent',
          color: isActive ? 'var(--ink)' : 'var(--ink-soft)',
          borderRadius: 'var(--r-sm)',
        }}
      >
        <button
          type="button"
          onClick={() => (isDir ? onToggleDir(node.path) : onOpenFile(node.path))}
          className="flex items-center gap-1.5 min-w-0 flex-1 text-left cursor-pointer truncate"
          title={node.path}
        >
          {isDir ? (
            <span style={{ color: 'var(--muted)' }} className="shrink-0">
              {isExpanded ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
            </span>
          ) : (
            <span className="w-[13px] shrink-0" />
          )}
          <Icon
            size={14}
            className="shrink-0"
            style={{ color: isActive ? 'var(--action)' : 'var(--muted)' }}
          />
          <span className="truncate">{node.name}</span>
        </button>

        <div className="flex items-center gap-0.5 opacity-0 group-hover:opacity-100 group-focus-within:opacity-100 transition-opacity shrink-0">
          <button
            type="button"
            className="btn-icon !w-6 !h-6"
            onClick={(e) => {
              e.stopPropagation();
              onAttach(node);
            }}
            aria-label={`Attach ${node.name} to prompt`}
            title="Attach to prompt"
          >
            <Paperclip size={12} />
          </button>
          {isHtml && (
            <button
              type="button"
              className="btn-icon !w-6 !h-6"
              onClick={(e) => {
                e.stopPropagation();
                onOpenPreview(node.path);
              }}
              aria-label={`Preview ${node.name}`}
              title="Open in live preview"
            >
              <Eye size={12} />
            </button>
          )}
          {!isDir && onTogglePin && (
            <button
              type="button"
              className="btn-icon !w-6 !h-6"
              onClick={(e) => {
                e.stopPropagation();
                onTogglePin(node.path);
              }}
              aria-label={isPinnedFile ? `Unpin ${node.name}` : `Pin ${node.name} to context`}
              title={isPinnedFile ? 'Unpin from context' : 'Pin to context'}
              style={isPinnedFile ? { color: 'var(--action)', opacity: 1 } : undefined}
            >
              <Pin size={12} />
            </button>
          )}
          {!isDir && (
            <button
              type="button"
              className="btn-icon !w-6 !h-6"
              onClick={(e) => {
                e.stopPropagation();
                onDelete(node.path);
              }}
              aria-label={`Delete ${node.name}`}
              title="Delete file"
            >
              <Trash2 size={12} />
            </button>
          )}
        </div>
      </div>

      {isDir && isExpanded && node.children && node.children.length > 0 && (
        <div>
          {node.children.map((child) => (
            <TreeRow
              key={child.path}
              node={child}
              depth={depth + 1}
              expandedDirs={expandedDirs}
              activeFilePath={activeFilePath}
              pinnedFiles={pinnedFiles}
              onToggleDir={onToggleDir}
              onOpenFile={onOpenFile}
              onOpenPreview={onOpenPreview}
              onAttach={onAttach}
              onTogglePin={onTogglePin}
              onDelete={onDelete}
            />
          ))}
        </div>
      )}
    </div>
  );
}

export function LeftRail({
  width,
  mode,
  onModeChange,
  sessions,
  activeSessionId,
  runningSessionIds,
  approvalSessionIds,
  onSelectSession,
  onCreateSession,
  onRenameSession,
  onPinSession,
  onDeleteSession,
  rpgSessions = [],
  activeRpgSessionId = null,
  onSelectRpgSession,
  onCreateRpgSession,
  onRenameRpgSession,
  onPinRpgSession,
  onDeleteRpgSession,
  pinnedFiles = [],
  onTogglePinFile,
  workspaceRoot,
  fileTree,
  activeFilePath,
  hasRules,
  showMountForm,
  onToggleMountForm,
  onMountWorkspace,
  onRefreshFiles,
  onUploadEntries,
  onCreateFile,
  onCreateFolder,
  onOpenFileInInspector,
  onOpenHtmlPreview,
  onAttachToPrompt,
  onDeleteFile,
  uiExperience = 'full',
  isMobile = false,
  onCloseMobile,
}: LeftRailProps) {
  const isSimple = uiExperience === 'simple';
  const [editingSessionId, setEditingSessionId] = useState<string | null>(null);
  const [editingTitle, setEditingTitle] = useState('');
  const [threadFilter, setThreadFilter] = useState('');
  const [mountPath, setMountPath] = useState(workspaceRoot);
  const [createIfMissing, setCreateIfMissing] = useState(false);
  const [mountError, setMountError] = useState<string | null>(null);
  const [mounting, setMounting] = useState(false);

  const [expandedDirs, setExpandedDirs] = useState<Set<string>>(() => new Set());
  const [isDragging, setIsDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState<string | null>(null);
  const [newEntryKind, setNewEntryKind] = useState<'file' | 'folder' | null>(null);
  const [newEntryPath, setNewEntryPath] = useState('');
  const [searchOpen, setSearchOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [searchMatches, setSearchMatches] = useState<WorkspaceSearchMatch[]>([]);
  const [searching, setSearching] = useState(false);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const folderInputRef = useRef<HTMLInputElement>(null);

  const toggleDir = (dirPath: string) => {
    setExpandedDirs((prev) => {
      const next = new Set(prev);
      if (next.has(dirPath)) next.delete(dirPath);
      else next.add(dirPath);
      return next;
    });
  };

  const handleMountSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!mountPath.trim()) return;
    setMounting(true);
    setMountError(null);
    try {
      await onMountWorkspace(mountPath.trim(), createIfMissing);
      onToggleMountForm(false);
    } catch (err) {
      setMountError(err instanceof Error ? err.message : 'Unable to mount directory');
    } finally {
      setMounting(false);
    }
  };

  const runUpload = async (entries: Array<{ file: File; relativePath: string }>) => {
    if (entries.length === 0) return;
    setUploading(true);
    setUploadStatus(null);
    try {
      await onUploadEntries(entries);
      setUploadStatus(`Uploaded ${entries.length} ${entries.length === 1 ? 'item' : 'items'}`);
      setTimeout(() => setUploadStatus(null), 2600);
    } catch (err) {
      setUploadStatus(err instanceof Error ? err.message : 'Upload failed');
    } finally {
      setUploading(false);
    }
  };

  const handleDrop = async (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
    const entries = await extractDroppedFiles(e.dataTransfer);
    await runUpload(entries);
  };

  const handleAttachNode = (node: FileTreeNode) => {
    const isImg = node.type === 'file' && isImagePath(node.name, node.mime_type);
    onAttachToPrompt({
      path: node.path,
      name: node.name,
      mime_type: node.mime_type,
      is_dir: node.type === 'directory',
      preview_url: isImg ? getRawFileUrl(node.path) : undefined,
    });
  };

  const startRename = (session: SessionSummary) => {
    setEditingSessionId(session.id);
    setEditingTitle(session.title);
  };

  const isRpgMode = mode === 'rpg';
  const displayedSessions = isRpgMode ? rpgSessions : sessions;
  const displayedActiveSessionId = isRpgMode ? activeRpgSessionId : activeSessionId;

  const commitRename = (id: string) => {
    const trimmed = editingTitle.trim();
    if (trimmed) {
      if (isRpgMode && onRenameRpgSession) onRenameRpgSession(id, trimmed);
      else onRenameSession(id, trimmed);
    }
    setEditingSessionId(null);
  };

  // Keep mount input synchronized when opened
  const openMountForm = () => {
    setMountPath(workspaceRoot);
    setMountError(null);
    onToggleMountForm(!showMountForm);
  };

  const visibleTree = fileTree.filter((n) => n.name !== '.harness');

  const visibleNavItems = isSimple
    ? NAV_ITEMS.filter((it) => it.id === 'harness' || it.id === 'rpg' || it.id === 'studio' || it.id === 'memory' || it.id === 'compute')
    : NAV_ITEMS;

  return (
    <aside
      aria-label="Workbench navigation and workspace"
      className="flex flex-col shrink-0 h-full overflow-hidden select-none"
      style={{
        width: isMobile ? '100%' : `${width}px`,
        backgroundColor: 'var(--surface)',
        borderRight: isMobile ? '1px solid var(--line-strong)' : undefined,
      }}
    >
      {/* Mode Navigation */}
      <nav aria-label="Workbench modes" className="p-2 space-y-0.5 shrink-0" style={{ borderBottom: '1px solid var(--line)' }}>
        {visibleNavItems.map((item) => {
          const Icon = item.icon;
          const active = mode === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => {
                onModeChange(item.id);
                if (isMobile) onCloseMobile?.();
              }}
              aria-current={active ? 'page' : undefined}
              className="w-full flex items-center gap-2.5 px-2.5 h-9 text-[13.5px] font-medium cursor-pointer transition-colors relative"
              style={{
                backgroundColor: active ? 'var(--surface-raised)' : 'transparent',
                color: active ? 'var(--ink)' : 'var(--muted)',
                borderRadius: 'var(--r-sm)',
              }}
            >
              {active && (
                <span
                  aria-hidden="true"
                  className="absolute left-0 top-1.5 bottom-1.5 w-[2px]"
                  style={{ backgroundColor: 'var(--action)' }}
                />
              )}
              <Icon size={15} style={{ color: active ? 'var(--action)' : 'var(--muted)' }} />
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>

      {/* Threads / Chronicles List */}
      <div
        className={isSimple || isRpgMode ? 'flex flex-col min-h-0 flex-1' : 'flex flex-col min-h-0 shrink-0 max-h-[36%]'}
        style={{ borderBottom: isSimple || isRpgMode ? 'none' : '1px solid var(--line)' }}
      >
        <div className="flex items-center justify-between px-3 py-2">
          <span className="text-[12.5px] font-medium" style={{ color: 'var(--muted)' }}>
            {isRpgMode ? '??? Chronicles' : 'Threads'}
          </span>
          <button
            type="button"
            onClick={() => {
              if (isRpgMode && onCreateRpgSession) onCreateRpgSession();
              else onCreateSession();
            }}
            className="inline-flex items-center gap-1 px-2 py-1 text-[12px] font-medium cursor-pointer transition-colors"
            style={{
              backgroundColor: 'var(--surface-raised)',
              border: '1px solid var(--line)',
              borderRadius: 'var(--r-sm)',
              color: 'var(--ink)',
            }}
            aria-label={isRpgMode ? 'Start new story' : 'Start new thread'}
          >
            <Plus size={12} />
            New
          </button>
        </div>

        <div className="px-2 pb-1.5">
          <input
            type="search"
            value={threadFilter}
            onChange={(e) => setThreadFilter(e.target.value)}
            placeholder={isRpgMode ? 'Filter stories...' : 'Filter threads...'}
            aria-label={isRpgMode ? 'Filter stories' : 'Filter threads'}
            className="field-input !py-1 !px-2 !text-[12px]"
          />
        </div>

        <div className="overflow-y-auto px-2 pb-2 space-y-0.5">
          {displayedSessions.length === 0 ? (
            <div className="px-2 py-2 text-[12.5px]" style={{ color: 'var(--muted)' }}>
              {isRpgMode ? 'No stories yet.' : 'No threads yet.'}
            </div>
          ) : (
            displayedSessions
              .filter((s) =>
                !threadFilter.trim()
                  ? true
                  : (s.title || 'Untitled thread').toLowerCase().includes(threadFilter.trim().toLowerCase()),
              )
              .map((session) => {
              const active = session.id === displayedActiveSessionId;
              const isEditing = editingSessionId === session.id;
              const isRunning = runningSessionIds.has(session.id);
              const needsApproval = approvalSessionIds.has(session.id);
              return (
                <div
                  key={session.id}
                  className="group flex items-center justify-between gap-1 px-2 py-1.5 transition-colors"
                  style={{
                    backgroundColor: active ? 'var(--surface-raised)' : 'transparent',
                    borderRadius: 'var(--r-sm)',
                    border: active ? '1px solid var(--line)' : '1px solid transparent',
                  }}
                >
                  {isEditing ? (
                    <div className="flex items-center gap-1 flex-1 min-w-0">
                      <input
                        type="text"
                        value={editingTitle}
                        onChange={(e) => setEditingTitle(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter') commitRename(session.id);
                          if (e.key === 'Escape') setEditingSessionId(null);
                        }}
                        autoFocus
                        aria-label="Rename thread"
                        className="field-input !py-0.5 !px-1.5 !text-[12.5px]"
                      />
                      <button
                        type="button"
                        className="btn-icon !w-6 !h-6"
                        onClick={() => commitRename(session.id)}
                        aria-label="Save thread title"
                      >
                        <Check size={12} />
                      </button>
                      <button
                        type="button"
                        className="btn-icon !w-6 !h-6"
                        onClick={() => setEditingSessionId(null)}
                        aria-label="Cancel rename"
                      >
                        <X size={12} />
                      </button>
                    </div>
                  ) : (
                    <>
                      <button
                        type="button"
                        onClick={() => {
                          if (isRpgMode && onSelectRpgSession) {
                            onSelectRpgSession(session.id);
                          } else {
                            onSelectSession(session.id);
                            if (mode !== 'harness') onModeChange('harness');
                          }
                          if (isMobile) onCloseMobile?.();
                        }}
                        className="flex flex-col min-w-0 flex-1 text-left cursor-pointer"
                      >
                        <span
                          className="text-[13px] truncate inline-flex items-center gap-1.5"
                          style={{
                            color: active ? 'var(--ink)' : 'var(--ink-soft)',
                            fontWeight: active ? 500 : 400,
                          }}
                        >
                          {(needsApproval || isRunning) && (
                            <span
                              className="w-1.5 h-1.5 rounded-full shrink-0"
                              style={{
                                backgroundColor: needsApproval ? 'var(--status-warn)' : 'var(--action)',
                              }}
                              title={needsApproval ? 'Awaiting approval' : 'Running'}
                            />
                          )}
                          {session.pinned && (
                            <Pin size={10} className="shrink-0" style={{ color: 'var(--action)' }} />
                          )}
                          <span className="truncate">{session.title || 'Untitled thread'}</span>
                        </span>
                        <span className="text-[11.5px] tabular-nums" style={{ color: 'var(--muted)' }}>
                          {formatRelativeTime(session.updated_at || session.created_at)}
                        </span>
                      </button>
                      <div className="flex items-center gap-0.5 opacity-0 group-hover:opacity-100 group-focus-within:opacity-100 transition-opacity shrink-0">
                        {(isRpgMode ? onPinRpgSession : onPinSession) && (
                          <button
                            type="button"
                            className="btn-icon !w-6 !h-6"
                            onClick={() => {
                              if (isRpgMode && onPinRpgSession) onPinRpgSession(session.id, !session.pinned);
                              else onPinSession?.(session.id, !session.pinned);
                            }}
                            aria-label={session.pinned ? `Unpin ${session.title}` : `Pin ${session.title}`}
                            title={session.pinned ? 'Unpin thread' : 'Pin thread'}
                            style={session.pinned ? { color: 'var(--action)' } : undefined}
                          >
                            <Pin size={12} />
                          </button>
                        )}
                        <button
                          type="button"
                          className="btn-icon !w-6 !h-6"
                          onClick={() => startRename(session)}
                          aria-label={`Rename ${session.title}`}
                          title="Rename thread"
                        >
                          <Pencil size={12} />
                        </button>
                        <button
                          type="button"
                          className="btn-icon !w-6 !h-6"
                          onClick={() => {
                            if (isRpgMode && onDeleteRpgSession) onDeleteRpgSession(session.id);
                            else onDeleteSession(session.id);
                          }}
                          aria-label={`Delete ${session.title}`}
                          title="Delete thread"
                        >
                          <Trash2 size={12} />
                        </button>
                      </div>
                    </>
                  )}
                </div>
              );
            })
          )}
        </div>
      </div>

      {/* Workspace & Files Tree (hidden in Simple & ??? RPG mode) */}
      {!isSimple && !isRpgMode && (
      <div
        className="flex flex-col flex-1 min-h-0"
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
            setIsDragging(false);
          }
        }}
        onDrop={handleDrop}
        style={{
          outline: isDragging ? '1px dashed var(--action)' : 'none',
          outlineOffset: '-4px',
        }}
      >
        {/* Crisp 2-Row Workspace Header (prevents label clipping at 268px) */}
        <div className="px-3 pt-2 pb-1.5 space-y-1.5 shrink-0">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5 min-w-0">
              <span
                className="font-mono-code text-[12.5px] font-medium truncate"
                style={{ color: 'var(--ink)' }}
                title={workspaceRoot || 'Workspace'}
              >
                {workspaceRoot ? basename(workspaceRoot) : 'Workspace'}
              </span>
              {hasRules && (
                <span
                  className="font-mono-code text-[10px] px-1 py-0.5 shrink-0"
                  style={{
                    backgroundColor: 'var(--surface-inset)',
                    border: '1px solid var(--line)',
                    borderRadius: '3px',
                    color: 'var(--action)',
                  }}
                  title="AGENTS.md rules active"
                >
                  RULES
                </span>
              )}
            </div>
            <div className="flex items-center gap-0.5 shrink-0">
              <button
                type="button"
                className="btn-icon !w-6 !h-6"
                onClick={openMountForm}
                aria-label="Mount local folder"
                title="Mount local folder"
              >
                <Folder size={13} />
              </button>
              <button
                type="button"
                className="btn-icon !w-6 !h-6"
                onClick={onRefreshFiles}
                aria-label="Refresh workspace files"
                title="Refresh files"
              >
                <RefreshCw size={13} />
              </button>
            </div>
          </div>

          <div className="grid grid-cols-3 gap-1">
            <button
              type="button"
              onClick={() => {
                setNewEntryKind((k) => (k === 'file' ? null : 'file'));
                setNewEntryPath('');
              }}
              className="btn-secondary !py-1 !px-1.5 !text-[11px] justify-center whitespace-nowrap"
              aria-label="New file"
              title="New file"
            >
              <FilePlus size={12} />
              <span>File</span>
            </button>
            <button
              type="button"
              onClick={() => {
                setNewEntryKind((k) => (k === 'folder' ? null : 'folder'));
                setNewEntryPath('');
              }}
              className="btn-secondary !py-1 !px-1.5 !text-[11px] justify-center whitespace-nowrap"
              aria-label="New folder"
              title="New folder"
            >
              <FolderPlus size={12} />
              <span>Folder</span>
            </button>
            <button
              type="button"
              onClick={() => setSearchOpen((v) => !v)}
              className="btn-secondary !py-1 !px-1.5 !text-[11px] justify-center whitespace-nowrap"
              aria-label="Search inside workspace"
              title="Search in workspace"
            >
              <Search size={12} />
              <span>Search</span>
            </button>
          </div>
        </div>

        {newEntryKind && (
          <form
            className="mx-2 mb-2 flex items-center gap-1"
            onSubmit={async (e) => {
              e.preventDefault();
              const trimmed = newEntryPath.trim();
              if (!trimmed) return;
              if (newEntryKind === 'file') {
                await onCreateFile(trimmed);
              } else {
                await onCreateFolder(trimmed);
              }
              setNewEntryKind(null);
              setNewEntryPath('');
            }}
          >
            <input
              type="text"
              autoFocus
              value={newEntryPath}
              onChange={(e) => setNewEntryPath(e.target.value)}
              placeholder={newEntryKind === 'file' ? 'path/to/file.ts' : 'path/to/folder'}
              className="field-input !py-1 !px-2 !text-[12px] font-mono-code flex-1"
            />
            <button type="submit" className="btn-primary !py-1 !px-2 !text-[11.5px]">
              Add
            </button>
          </form>
        )}

        {searchOpen && (
          <div className="mx-2 mb-2 space-y-1.5">
            <form
              className="flex items-center gap-1"
              onSubmit={async (e) => {
                e.preventDefault();
                if (!searchQuery.trim()) return;
                setSearching(true);
                try {
                  setSearchMatches(await searchWorkspaceFiles(searchQuery));
                } finally {
                  setSearching(false);
                }
              }}
            >
              <input
                type="search"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Find text across files..."
                className="field-input !py-1 !px-2 !text-[12px] flex-1"
              />
              <button type="submit" disabled={searching} className="btn-secondary !py-1 !px-2 !text-[11.5px]">
                {searching ? '...' : 'Go'}
              </button>
            </form>
            {searchMatches.length > 0 && (
              <div
                className="max-h-[140px] overflow-y-auto p-1 space-y-0.5"
                style={{
                  backgroundColor: 'var(--bg)',
                  border: '1px solid var(--line)',
                  borderRadius: 'var(--r-sm)',
                }}
              >
                {searchMatches.map((m, i) => (
                  <button
                    key={`${m.path}-${m.line}-${i}`}
                    type="button"
                    onClick={() => onOpenFileInInspector(m.path)}
                    className="w-full text-left px-1.5 py-1 hover:bg-[var(--surface-raised)] cursor-pointer"
                    style={{ borderRadius: '3px' }}
                  >
                    <div className="font-mono-code text-[11px] truncate" style={{ color: 'var(--action)' }}>
                      {m.path}:{m.line}
                    </div>
                    <div className="font-mono-code text-[11px] truncate" style={{ color: 'var(--muted)' }}>
                      {m.text}
                    </div>
                  </button>
                ))}
              </div>
            )}
          </div>
        )}

        {/* Inline Mount Folder Form */}
        {showMountForm && (
          <form
            onSubmit={handleMountSubmit}
            className="mx-2 mb-2 p-2.5 space-y-2 shrink-0"
            style={{
              backgroundColor: 'var(--bg)',
              border: '1px solid var(--line-strong)',
              borderRadius: 'var(--r-sm)',
            }}
          >
            <label htmlFor="mount-folder-input" className="block text-[12px] font-medium" style={{ color: 'var(--muted)' }}>
              Local folder path
            </label>
            <input
              id="mount-folder-input"
              type="text"
              value={mountPath}
              onChange={(e) => setMountPath(e.target.value)}
              placeholder="C:\path\to\project"
              className="field-input !text-[12.5px] !py-1.5 font-mono-code"
            />
            <label className="flex items-center gap-2 text-[12px] cursor-pointer" style={{ color: 'var(--ink-soft)' }}>
              <input
                type="checkbox"
                checked={createIfMissing}
                onChange={(e) => setCreateIfMissing(e.target.checked)}
              />
              Create folder if missing
            </label>
            {mountError && (
              <div className="text-[12px]" style={{ color: 'var(--status-err)' }}>
                {mountError}
              </div>
            )}
            <div className="flex items-center gap-1.5">
              <button type="submit" disabled={mounting} className="btn-primary !py-1.5 !px-2.5 !text-[12px] flex-1">
                {mounting ? 'Mounting...' : 'Mount folder'}
              </button>
              <button
                type="button"
                onClick={() => onToggleMountForm(false)}
                className="btn-secondary !py-1.5 !px-2.5 !text-[12px]"
              >
                Cancel
              </button>
            </div>
          </form>
        )}

        {/* Upload Bar (files, images, entire folders) */}
        <div className="px-2 pb-2 shrink-0">
          <input
            ref={fileInputRef}
            type="file"
            multiple
            className="hidden"
            aria-label="Upload files or images"
            onChange={(e) => {
              const files = Array.from(e.target.files ?? []).map((file) => ({
                file,
                relativePath: file.name,
              }));
              void runUpload(files);
              e.target.value = '';
            }}
          />
          <input
            ref={folderInputRef}
            type="file"
            multiple
            {...({ webkitdirectory: '', directory: '' } as Record<string, string>)}
            className="hidden"
            aria-label="Upload entire folder"
            onChange={(e) => {
              const files = Array.from(e.target.files ?? []).map((file) => {
                const withRel = file as File & { webkitRelativePath?: string };
                return {
                  file,
                  relativePath: withRel.webkitRelativePath || file.name,
                };
              });
              void runUpload(files);
              e.target.value = '';
            }}
          />

          <div
            className="p-2 flex flex-col gap-1.5 transition-colors"
            style={{
              backgroundColor: isDragging ? 'var(--surface-raised)' : 'var(--bg)',
              border: `1px dashed ${isDragging ? 'var(--action)' : 'var(--line-strong)'}`,
              borderRadius: 'var(--r-sm)',
            }}
          >
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                disabled={uploading}
                onClick={() => fileInputRef.current?.click()}
                className="btn-secondary !py-1.5 !px-2 !text-[12px] flex-1"
              >
                <Upload size={12} />
                Upload files
              </button>
              <button
                type="button"
                disabled={uploading}
                onClick={() => folderInputRef.current?.click()}
                className="btn-secondary !py-1.5 !px-2 !text-[12px] flex-1"
              >
                <FolderUp size={12} />
                Folder
              </button>
            </div>
            <div className="text-[11.5px] text-center" style={{ color: 'var(--muted)' }}>
              {uploading
                ? 'Uploading...'
                : uploadStatus
                  ? uploadStatus
                  : isDragging
                    ? 'Drop files, images, or folders'
                    : 'Drop images, files, or folders here'}
            </div>
          </div>
        </div>

        {/* File Tree Scroll Container */}
        <div className="flex-1 overflow-y-auto px-1.5 pb-3">
          {visibleTree.length === 0 ? (
            <div className="px-2.5 py-4 text-[12.5px]" style={{ color: 'var(--muted)' }}>
              Workspace is empty. Upload files or let the agent write code here.
            </div>
          ) : (
            visibleTree.map((node) => (
              <TreeRow
                key={node.path}
                node={node}
                depth={0}
                expandedDirs={expandedDirs}
                activeFilePath={activeFilePath}
                pinnedFiles={pinnedFiles}
                onToggleDir={toggleDir}
                onOpenFile={onOpenFileInInspector}
                onOpenPreview={onOpenHtmlPreview}
                onAttach={handleAttachNode}
                onTogglePin={onTogglePinFile}
                onDelete={(p) => void onDeleteFile(p)}
              />
            ))
          )}
        </div>
      </div>
      )}
    </aside>
  );
}
