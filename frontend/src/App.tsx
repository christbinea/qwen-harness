import { useCallback, useEffect, useRef, useState } from 'react';
import type {
  BrowserState,
  ChangesOverview,
  ChatMessage,
  ContextUsage,
  FileTreeNode,
  GeneratedImageItem,
  GitSummary,
  GpuStatus,
  HarnessConfig,
  HarnessMode,
  InspectorTab,
  MessageAttachment,
  PendingApproval,
  RpgCodexCategory,
  RpgCodexEntry,
  RpgIllustrateOptions,
  RpgSessionSettings,
  SessionPlan,
  SessionSummary,
  SkillInfo,
  SseEvent,
  StudioGrade,
  ToolCallItem,
  UiExperience,
  WorkflowInfo,
  WorkbenchMode,
} from './types';
import {
  approveToolCall,
  compactSession,
  consumeMagicConnectHash,
  createFolder,
  createMemory,
  createSession,
  deleteFile,
  deleteRpgBubbleImage,
  deleteRpgCodexEntry,
  deleteSession,
  extractRpgCodex,
  extractSessionMemories,
  forkSession,
  generateRpgCharacterPortrait,
  getBrowserState,
  getChangesOverview,
  getConfig,
  getFileContent,
  getFileTree,
  getGpuStatus,
  getRawFileUrl,
  getRemoteBackendConfig,
  getRpgSettings,
  getSession,
  getSessionExportUrl,
  getSessionPlan,
  getWorkspaceGit,
  getWorkspaceRules,
  illustrateRpgBubble,
  isHostedStaticOrigin,
  isHtmlPath,
  isImagePath,
  listImages,
  listRpgCodex,
  listSessions,
  listSkills,
  listWorkflows,
  pinSession,
  promoteImageToCharacterPortrait,
  renameSession,
  restoreCheckpoint,
  saveFileContent,
  selectWorkspace,
  stopRpgSession,
  stopSession,
  streamChat,
  streamRpgChat,
  truncateMessagesFrom,
  updateConfig,
  updateRpgCodexEntry,
  updateRpgSettings,
  uploadFiles,
  uploadRpgCharacterPortrait,
  createRpgCodexEntry,
} from './api';
import { TopBar } from './components/TopBar';
import { LeftRail } from './components/LeftRail';
import { HarnessView } from './components/HarnessView';
import { RpgView } from './components/RpgView';
import { ImageStudioView } from './components/ImageStudioView';
import { MemoryVaultView } from './components/MemoryVaultView';
import { McpToolsView, type McpSubTab } from './components/McpToolsView';
import { ComputeView } from './components/ComputeView';
import { InspectorDrawer } from './components/InspectorDrawer';
import { CommandPalette } from './components/CommandPalette';
import { AutomationsView } from './components/AutomationsView';
import { ToastHost, type ToastItem } from './components/ToastHost';
import { ShortcutsModal } from './components/ShortcutsModal';
import { collectHtmlFiles } from './utils';

export function App() {
  // Layout & shell state
  const [isMobile, setIsMobile] = useState<boolean>(() =>
    typeof window !== 'undefined' ? window.innerWidth < 768 : false,
  );
  const [uiExperience, setUiExperience] = useState<UiExperience>(() => {
    try {
      const saved = localStorage.getItem('qwen-harness-ui-mode');
      if (saved === 'simple' || saved === 'full') return saved;
    } catch {
      // Ignore
    }
    return typeof window !== 'undefined' && window.innerWidth < 768 ? 'simple' : 'full';
  });
  const [mode, setMode] = useState<WorkbenchMode>(() => {
    if (isHostedStaticOrigin() && !getRemoteBackendConfig().url && !window.location.hash.includes('backend=')) {
      return 'compute';
    }
    return 'harness';
  });
  const [grade, setGrade] = useState<StudioGrade>(() => {
    const saved = localStorage.getItem('qwen-harness-grade');
    return saved === 'light' ? 'light' : 'evening';
  });
  const [leftOpen, setLeftOpen] = useState<boolean>(() =>
    typeof window !== 'undefined' ? window.innerWidth >= 768 : true,
  );
  const [leftWidth, setLeftWidth] = useState(268);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [inspectorWidth, setInspectorWidth] = useState(460);
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>('editor');
  const [draggingPane, setDraggingPane] = useState<'left' | 'right' | null>(null);

  const handleUiExperienceChange = useCallback((next: UiExperience) => {
    setUiExperience(next);
    try {
      localStorage.setItem('qwen-harness-ui-mode', next);
    } catch {
      // Ignore
    }
    if (next === 'simple') {
      setInspectorOpen(false);
      setMode((cur) =>
        cur === 'mcp' || cur === 'automations' ? 'harness' : cur,
      );
    }
  }, []);

  useEffect(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return;
    const mq = window.matchMedia('(max-width: 767px)');
    const onChange = (e: MediaQueryListEvent) => {
      setIsMobile(e.matches);
      if (e.matches) setLeftOpen(false);
    };
    setIsMobile(mq.matches);
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);

  // Config & GPU state
  const [config, setConfig] = useState<HarnessConfig | null>(null);
  const [gpuStatus, setGpuStatus] = useState<GpuStatus | null>(null);

  // Sessions & Chat state
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);

  // Isolated RPG ("???") Story state
  const DEFAULT_RPG_SETTINGS: RpgSessionSettings = {
    session_id: '',
    premise: '',
    art_style:
      'cinematic dark fantasy illustration, dramatic chiaroscuro lighting, detailed brushwork, crisp facial fidelity, subtle film grain',
    negative_prompt:
      'blurry, deformed hands, extra limbs, inconsistent face, watermark, text overlay, lowres',
    aspect_ratio: '1:1',
    auto_track_memory: true,
    image_consistency_mode: 'omni',
    seed_base: null,
  };
  const [rpgSessions, setRpgSessions] = useState<SessionSummary[]>([]);
  const [activeRpgSessionId, setActiveRpgSessionId] = useState<string | null>(null);
  const [rpgMessages, setRpgMessages] = useState<ChatMessage[]>([]);
  const [rpgStreaming, setRpgStreaming] = useState(false);
  const [rpgCodex, setRpgCodex] = useState<RpgCodexEntry[]>([]);
  const [rpgSettings, setRpgSettings] = useState<RpgSessionSettings>(DEFAULT_RPG_SETTINGS);
  const [illustratingMsgIds, setIllustratingMsgIds] = useState<Set<string>>(() => new Set());
  const [generatingPortraitIds, setGeneratingPortraitIds] = useState<Set<string>>(() => new Set());
  const [syncingCodex, setSyncingCodex] = useState(false);
  const activeRpgSessionIdRef = useRef<string | null>(null);
  const rpgRunsRef = useRef<Map<string, { assistantMsg: ChatMessage; controller: AbortController }>>(new Map());
  const [pendingApproval, setPendingApproval] = useState<PendingApproval | null>(null);
  const [attachments, setAttachments] = useState<MessageAttachment[]>([]);
  const [enableThinking, setEnableThinking] = useState(false);
  const [useTools, setUseTools] = useState(true);
  const [useMemory, setUseMemory] = useState(true);
  const [temperature, setTemperature] = useState(0.7);
  const [maxTokens, setMaxTokens] = useState(8192);
  const [maxAgentSteps, setMaxAgentSteps] = useState(100);
  const [harnessMode, setHarnessMode] = useState<HarnessMode>('agent');
  const [plan, setPlan] = useState<SessionPlan>({ session_id: '', goal: '', steps: [] });
  const [contextUsage, setContextUsage] = useState<ContextUsage | null>(null);
  const [changesOverview, setChangesOverview] = useState<ChangesOverview | null>(null);
  const [gitSummary, setGitSummary] = useState<GitSummary | null>(null);
  const [skills, setSkills] = useState<SkillInfo[]>([]);
  const [workflows, setWorkflows] = useState<WorkflowInfo[]>([]);
  const [pinnedFiles, setPinnedFiles] = useState<string[]>([]);
  const [hasRules, setHasRules] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const [initialTerminalCmd, setInitialTerminalCmd] = useState<string | null>(null);
  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const [runningSessionIds, setRunningSessionIds] = useState<Set<string>>(() => new Set());
  const [approvalSessionIds, setApprovalSessionIds] = useState<Set<string>>(() => new Set());
  const [mcpSubTab, setMcpSubTab] = useState<McpSubTab>('tools');

  const addToast = useCallback((message: string, tone: ToastItem['tone'] = 'ok') => {
    const id = `toast-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
    setToasts((prev) => [...prev.slice(-3), { id, message, tone }]);
    setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 2800);
  }, []);

  const activeSessionIdRef = useRef<string | null>(null);
  const activeRunsRef = useRef<
    Map<
      string,
      {
        assistantMsg: ChatMessage;
        controller: AbortController;
        pendingApproval: PendingApproval | null;
      }
    >
  >(new Map());

  const syncRunBadges = useCallback(() => {
    const running = new Set<string>();
    const awaiting = new Set<string>();
    for (const [sid, run] of activeRunsRef.current.entries()) {
      running.add(sid);
      if (run.pendingApproval) awaiting.add(sid);
    }
    setRunningSessionIds(running);
    setApprovalSessionIds(awaiting);
  }, []);

  const refreshChanges = useCallback(async () => {
    try {
      const [overview, git] = await Promise.all([
        getChangesOverview().catch(() => null),
        getWorkspaceGit().catch(() => null),
      ]);
      if (overview) setChangesOverview(overview);
      if (git) setGitSummary(git);
    } catch {
      // Ignore
    }
  }, []);

  const refreshSkillsAndRules = useCallback(async () => {
    try {
      const [sk, wf, rules] = await Promise.all([
        listSkills().catch(() => [] as SkillInfo[]),
        listWorkflows().catch(() => [] as WorkflowInfo[]),
        getWorkspaceRules().catch(() => ({ path: 'AGENTS.md', content: '', exists: false })),
      ]);
      setSkills(sk);
      setWorkflows(wf);
      setHasRules(Boolean(rules.exists && rules.content.trim()));
    } catch {
      // Ignore
    }
  }, []);

  // Global keyboard shortcuts (Ctrl+K, Ctrl+/, Ctrl+B, Ctrl+I, Ctrl+`, Ctrl+Shift+N)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (!(e.ctrlKey || e.metaKey)) return;
      const key = e.key.toLowerCase();
      if (key === 'k') {
        e.preventDefault();
        setPaletteOpen((v) => !v);
      } else if (key === '/') {
        e.preventDefault();
        setShortcutsOpen((v) => !v);
      } else if (key === 'b') {
        e.preventDefault();
        setLeftOpen((v) => !v);
      } else if (key === 'i') {
        e.preventDefault();
        setInspectorOpen((v) => !v);
      } else if (e.key === '`') {
        e.preventDefault();
        setInspectorOpen(true);
        setInspectorTab('terminal');
      } else if (e.shiftKey && key === 'n') {
        e.preventDefault();
        void createSession('New thread').then((created) => {
          activeSessionIdRef.current = created.id;
          setActiveSessionId(created.id);
          setSessions((prev) => [created, ...prev]);
          setMessages([]);
          setMode('harness');
        });
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  // Workspace & File tree state
  const [workspaceRoot, setWorkspaceRoot] = useState('');
  const [fileTree, setFileTree] = useState<FileTreeNode[]>([]);
  const [showMountForm, setShowMountForm] = useState(false);

  // Inspector editor state
  const [openFilePath, setOpenFilePath] = useState<string | null>(null);
  const [fileContent, setFileContent] = useState('');
  const [savedFileContent, setSavedFileContent] = useState('');
  const [fileLoading, setFileLoading] = useState(false);
  const [fileError, setFileError] = useState<string | null>(null);

  // Inspector preview & browser state
  const [previewPath, setPreviewPath] = useState('');
  const [previewRevision, setPreviewRevision] = useState(1);
  const [browserState, setBrowserState] = useState<BrowserState | null>(null);

  // Image Studio state
  const [gallery, setGallery] = useState<GeneratedImageItem[]>([]);
  const [initialEditSource, setInitialEditSource] = useState<{ path: string; url: string } | null>(null);

  // Apply studio grade attribute & theme-color
  useEffect(() => {
    document.documentElement.dataset.grade = grade;
    localStorage.setItem('qwen-harness-grade', grade);
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) {
      meta.setAttribute('content', grade === 'light' ? '#fafafa' : '#09090b');
    }
  }, [grade]);

  // Pane drag resizing
  useEffect(() => {
    if (!draggingPane) return;
    const onMove = (e: PointerEvent) => {
      if (draggingPane === 'left') {
        const clamped = Math.max(210, Math.min(390, e.clientX));
        setLeftWidth(clamped);
      } else {
        const clamped = Math.max(320, Math.min(760, window.innerWidth - e.clientX));
        setInspectorWidth(clamped);
      }
    };
    const onUp = () => setDraggingPane(null);
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    return () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
    };
  }, [draggingPane]);

  const refreshGpu = useCallback(async () => {
    const status = await getGpuStatus();
    setGpuStatus(status);
    return status;
  }, []);

  const refreshFiles = useCallback(async () => {
    try {
      const tree = await getFileTree();
      if (tree.root) setWorkspaceRoot(tree.root);
      setFileTree(tree.items);
      setPreviewPath((prev) => {
        if (prev) return prev;
        const htmls = collectHtmlFiles(tree.items);
        return htmls[0] || '';
      });
    } catch {
      // Keep existing tree on transient failure
    }
  }, []);

  const refreshGallery = useCallback(async () => {
    try {
      const imgs = await listImages();
      setGallery(imgs);
    } catch {
      // Ignore transient errors
    }
  }, []);

  const refreshBrowser = useCallback(async () => {
    const st = await getBrowserState();
    setBrowserState(st);
  }, []);

  const refreshSessions = useCallback(async () => {
    try {
      const list = await listSessions('harness');
      setSessions(list);
      return list;
    } catch {
      return [];
    }
  }, []);

  const refreshRpgSessions = useCallback(async () => {
    try {
      const list = await listSessions('rpg');
      setRpgSessions(list);
      return list;
    } catch {
      return [];
    }
  }, []);

  const refreshRpgCodex = useCallback(async (sid: string) => {
    try {
      const entries = await listRpgCodex(sid, undefined, true);
      if (activeRpgSessionIdRef.current === sid) setRpgCodex(entries);
    } catch {
      // Ignore transient errors
    }
  }, []);

  const loadRpgSessionById = useCallback(async (id: string) => {
    activeRpgSessionIdRef.current = id;
    setActiveRpgSessionId(id);
    const activeRun = rpgRunsRef.current.get(id);
    setRpgStreaming(Boolean(activeRun));
    try {
      const [detail, codexEntries, cfg] = await Promise.all([
        getSession(id),
        listRpgCodex(id, undefined, true).catch(() => [] as RpgCodexEntry[]),
        getRpgSettings(id).catch(() => ({ ...DEFAULT_RPG_SETTINGS, session_id: id })),
      ]);
      if (activeRpgSessionIdRef.current !== id) return;
      const latestRun = rpgRunsRef.current.get(id);
      if (latestRun) {
        const base = detail.messages.filter((m) => m.id !== latestRun.assistantMsg.id);
        setRpgMessages([...base, latestRun.assistantMsg]);
        setRpgStreaming(true);
      } else {
        setRpgMessages(detail.messages);
        setRpgStreaming(false);
      }
      setRpgCodex(codexEntries);
      setRpgSettings(cfg);
    } catch {
      if (activeRpgSessionIdRef.current !== id) return;
      const latestRun = rpgRunsRef.current.get(id);
      setRpgMessages(latestRun ? [latestRun.assistantMsg] : []);
    }
  }, []);

  const loadSessionById = useCallback(async (id: string) => {
    activeSessionIdRef.current = id;
    setActiveSessionId(id);
    const activeRun = activeRunsRef.current.get(id);
    setIsStreaming(Boolean(activeRun));
    setPendingApproval(activeRun?.pendingApproval ?? null);
    try {
      const detail = await getSession(id);
      // Guard against out-of-order responses if user switched threads again
      if (activeSessionIdRef.current !== id) return;
      const latestRun = activeRunsRef.current.get(id);
      if (latestRun) {
        setMessages((prev) => {
          const base = detail.messages.filter((m) => m.id !== latestRun.assistantMsg.id);
          // Preserve any optimistic user message if backend hasn't flushed yet
          void prev;
          return [...base, latestRun.assistantMsg];
        });
        setIsStreaming(true);
        setPendingApproval(latestRun.pendingApproval);
      } else {
        setMessages(detail.messages);
        setIsStreaming(false);
        setPendingApproval(null);
      }
      setContextUsage(null);
      try {
        const planRes = await getSessionPlan(id);
        if (activeSessionIdRef.current === id) {
          setPlan(planRes);
        }
      } catch {
        if (activeSessionIdRef.current === id) {
          setPlan({ session_id: id, goal: '', steps: [] });
        }
      }
    } catch {
      if (activeSessionIdRef.current !== id) return;
      const latestRun = activeRunsRef.current.get(id);
      setMessages(latestRun ? [latestRun.assistantMsg] : []);
    }
  }, []);

  // Full backend hydration (used on boot and after remote connect)
  const hydrateAll = useCallback(async () => {
    try {
      const cfg = await getConfig();
      setConfig(cfg);
      setEnableThinking(Boolean(cfg.enable_thinking));
      setTemperature(typeof cfg.temperature === 'number' ? cfg.temperature : 0.7);
      setMaxTokens(typeof cfg.max_tokens === 'number' ? cfg.max_tokens : 8192);
      setMaxAgentSteps(typeof cfg.max_agent_steps === 'number' ? cfg.max_agent_steps : 100);
      if (cfg.harness_mode) setHarnessMode(cfg.harness_mode);
      if (cfg.active_workspace_path) setWorkspaceRoot(cfg.active_workspace_path);
    } catch {
      // Backend may still be booting or unconnected on GitHub Pages
    }

    const [sessList, rpgList] = await Promise.all([
      refreshSessions(),
      refreshRpgSessions(),
      refreshGpu(),
      refreshFiles(),
      refreshGallery(),
      refreshBrowser(),
      refreshChanges(),
      refreshSkillsAndRules(),
    ]);

    if (sessList.length > 0) {
      await loadSessionById(sessList[0].id);
    }
    if (rpgList.length > 0) {
      await loadRpgSessionById(rpgList[0].id);
    }
  }, [
    loadRpgSessionById,
    loadSessionById,
    refreshBrowser,
    refreshChanges,
    refreshFiles,
    refreshGallery,
    refreshGpu,
    refreshRpgSessions,
    refreshSessions,
    refreshSkillsAndRules,
  ]);

  // Initial load + Magic Connect hash parsing (#backend=...&token=...&ui=...)
  useEffect(() => {
    const magic = consumeMagicConnectHash();
    if (magic.uiMode) {
      setUiExperience(magic.uiMode);
    }
    if (magic.connected) {
      addToast('Connected to remote Colab Harness');
      setMode('harness');
    }
    void hydrateAll();
  }, [addToast, hydrateAll]);

  // Periodic GPU telemetry refresh
  useEffect(() => {
    const intervalMs = mode === 'compute' ? 5000 : 15000;
    const id = setInterval(() => {
      void refreshGpu();
    }, intervalMs);
    return () => clearInterval(id);
  }, [mode, refreshGpu]);

  // Open file in Inspector Editor
  const handleOpenFileInInspector = useCallback(async (relPath: string) => {
    setInspectorOpen(true);
    setInspectorTab('editor');
    setOpenFilePath(relPath);
    setFileError(null);

    if (isImagePath(relPath)) {
      setFileContent('');
      setSavedFileContent('');
      setFileLoading(false);
      return;
    }

    setFileLoading(true);
    try {
      const data = await getFileContent(relPath);
      setFileContent(data.content);
      setSavedFileContent(data.content);
    } catch (err) {
      setFileError(err instanceof Error ? err.message : 'Unable to read file');
      setFileContent('');
      setSavedFileContent('');
    } finally {
      setFileLoading(false);
    }
  }, []);

  const handleSaveOpenFile = async () => {
    if (!openFilePath) return;
    setFileError(null);
    try {
      await saveFileContent(openFilePath, fileContent);
      setSavedFileContent(fileContent);
      if (isHtmlPath(openFilePath) || previewPath) {
        setPreviewRevision((r) => r + 1);
      }
      await refreshFiles();
    } catch (err) {
      setFileError(err instanceof Error ? err.message : 'Unable to save file');
    }
  };

  const handleOpenHtmlPreview = useCallback((relPath: string) => {
    setPreviewPath(relPath);
    setPreviewRevision((r) => r + 1);
    setInspectorTab('preview');
    setInspectorOpen(true);
  }, []);

  const handleOpenBrowserInspector = useCallback(() => {
    setInspectorTab('browser');
    setInspectorOpen(true);
    void refreshBrowser();
  }, [refreshBrowser]);

  const handleOpenImageInStudio = useCallback((path: string, url: string) => {
    setInitialEditSource({ path, url });
    setMode('studio');
  }, []);

  // Attachments helpers
  const addAttachment = useCallback((att: MessageAttachment) => {
    setAttachments((prev) => {
      if (prev.some((p) => p.path === att.path)) return prev;
      return [...prev, att];
    });
  }, []);

  const handleAttachFromStudio = useCallback(
    (att: MessageAttachment) => {
      addAttachment(att);
      setMode('harness');
    },
    [addAttachment],
  );

  // Upload files/folders to workspace
  const handleUploadEntries = async (
    entries: Array<{ file: File; relativePath: string }>,
  ) => {
    await uploadFiles(entries);
    await refreshFiles();
  };

  const handleUploadAndAttach = async (
    entries: Array<{ file: File; relativePath: string }>,
  ) => {
    const res = await uploadFiles(entries);
    await refreshFiles();
    for (let i = 0; i < res.uploaded.length; i++) {
      const up = res.uploaded[i];
      const srcFile = entries[i]?.file;
      if (!up.path) continue;
      const mime = srcFile?.type || undefined;
      addAttachment({
        path: up.path,
        name: up.name || up.path.split('/').pop() || up.path,
        mime_type: mime,
        preview_url: isImagePath(up.path, mime) ? getRawFileUrl(up.path) : undefined,
      });
    }
  };

  const handleMountWorkspace = async (path: string, createIfMissing: boolean) => {
    const ws = await selectWorkspace(path, createIfMissing);
    if (ws.root) setWorkspaceRoot(ws.root);
    setOpenFilePath(null);
    setPreviewPath('');
    await Promise.all([refreshFiles(), refreshGallery()]);
  };

  const handleDeleteWorkspaceFile = async (relPath: string) => {
    await deleteFile(relPath);
    if (openFilePath === relPath) {
      setOpenFilePath(null);
      setFileContent('');
      setSavedFileContent('');
    }
    await refreshFiles();
  };

  // Session actions
  const handleCreateSession = async () => {
    try {
      const created = await createSession('New thread');
      setSessions((prev) => [created, ...prev]);
      activeSessionIdRef.current = created.id;
      setActiveSessionId(created.id);
      setMessages([]);
      setIsStreaming(false);
      setPendingApproval(null);
      setMode('harness');
    } catch {
      // Ignore if backend unreachable
    }
  };

  const handleRenameSession = async (id: string, title: string) => {
    try {
      const updated = await renameSession(id, title);
      setSessions((prev) => prev.map((s) => (s.id === id ? { ...s, title: updated.title || title } : s)));
    } catch {
      // Ignore
    }
  };

  const handleDeleteSession = async (id: string) => {
    try {
      const existingRun = activeRunsRef.current.get(id);
      if (existingRun) {
        existingRun.controller.abort();
        activeRunsRef.current.delete(id);
      }
      await deleteSession(id);
      const remaining = sessions.filter((s) => s.id !== id);
      setSessions(remaining);
      if (activeSessionId === id) {
        if (remaining.length > 0) {
          await loadSessionById(remaining[0].id);
        } else {
          activeSessionIdRef.current = null;
          setActiveSessionId(null);
          setMessages([]);
          setIsStreaming(false);
          setPendingApproval(null);
        }
      }
    } catch {
      // Ignore
    }
  };

  // Chat streaming handler
  const handleSendMessage = async (text: string, opts?: { activeSkills?: string[]; overrideMode?: HarnessMode }) => {
    const effectiveMode = opts?.overrideMode ?? harnessMode;
    let sessionId = activeSessionId;
    if (!sessionId) {
      const created = await createSession(text.slice(0, 48) || 'New thread');
      sessionId = created.id;
      activeSessionIdRef.current = sessionId;
      setActiveSessionId(sessionId);
      setSessions((prev) => [created, ...prev]);
    }

    // Abort any prior active stream on this same session before starting a new turn
    const priorRun = activeRunsRef.current.get(sessionId);
    if (priorRun) {
      priorRun.controller.abort();
      activeRunsRef.current.delete(sessionId);
    }

    const seenAtts = new Set<string>();
    const mergedAttachments: MessageAttachment[] = [];
    for (const pf of pinnedFiles) {
      if (!seenAtts.has(pf)) {
        seenAtts.add(pf);
        mergedAttachments.push({ path: pf, name: pf.split('/').pop() || pf });
      }
    }
    for (const att of attachments) {
      if (!seenAtts.has(att.path)) {
        seenAtts.add(att.path);
        mergedAttachments.push(att);
      }
    }
    const currentAttachments = mergedAttachments;
    setAttachments([]);

    const userMsg: ChatMessage = {
      id: `user-${Date.now()}`,
      role: 'user',
      content: text,
      attachments: currentAttachments.length > 0 ? currentAttachments : undefined,
      created_at: new Date().toISOString(),
    };

    const assistantId = `assistant-${Date.now() + 1}`;
    const assistantMsg: ChatMessage = {
      id: assistantId,
      role: 'assistant',
      content: '',
      thinking: '',
      tool_calls: [],
      images: [],
      memories: [],
      isStreaming: true,
      statusText: 'Connecting...',
      created_at: new Date().toISOString(),
    };

    const controller = new AbortController();
    const runRecord = {
      assistantMsg,
      controller,
      pendingApproval: null as PendingApproval | null,
    };
    activeRunsRef.current.set(sessionId, runRecord);
    syncRunBadges();

    if (activeSessionIdRef.current === sessionId) {
      setMessages((prev) => [...prev, userMsg, assistantMsg]);
      setIsStreaming(true);
      setPendingApproval(null);
    }

    const patchAssistant = (updater: (msg: ChatMessage) => ChatMessage) => {
      const nextMsg = updater(runRecord.assistantMsg);
      runRecord.assistantMsg = nextMsg;
      if (activeSessionIdRef.current === sessionId) {
        setMessages((prev) => {
          const exists = prev.some((m) => m.id === assistantId);
          return exists
            ? prev.map((m) => (m.id === assistantId ? nextMsg : m))
            : [...prev, nextMsg];
        });
      }
    };

    const setRunApproval = (
      updater:
        | PendingApproval
        | null
        | ((prev: PendingApproval | null) => PendingApproval | null),
    ) => {
      const nextVal =
        typeof updater === 'function' ? updater(runRecord.pendingApproval) : updater;
      runRecord.pendingApproval = nextVal;
      syncRunBadges();
      if (activeSessionIdRef.current === sessionId) {
        setPendingApproval(nextVal);
      }
    };

    const handleEvent = (evt: SseEvent) => {
      const { event, data } = evt;
      switch (event) {
        case 'status': {
          const statusMsg = String(data.message ?? data.status ?? data.text ?? '');
          patchAssistant((m) => ({ ...m, statusText: statusMsg || m.statusText }));
          break;
        }
        case 'thinking': {
          const delta = String(data.delta ?? data.text ?? data.content ?? '');
          if (delta) {
            patchAssistant((m) => ({
              ...m,
              thinking: (m.thinking ?? '') + delta,
              statusText: 'Reasoning...',
            }));
          }
          break;
        }
        case 'token': {
          const delta = String(data.delta ?? data.text ?? data.content ?? '');
          if (delta) {
            patchAssistant((m) => ({
              ...m,
              content: m.content + delta,
              statusText: 'Streaming...',
            }));
          }
          break;
        }
        case 'tool_call': {
          const callId = String(data.id ?? `tc-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`);
          const name = String(data.name ?? 'tool');
          const args = (data.arguments ?? {}) as Record<string, unknown> | string;
          const tc: ToolCallItem = {
            id: callId,
            name,
            arguments: args,
            category: typeof data.category === 'string' ? data.category : undefined,
            source: typeof data.source === 'string' ? data.source : undefined,
            status: 'running',
          };
          patchAssistant((m) => ({
            ...m,
            statusText: `Running ${name}...`,
            tool_calls: [...(m.tool_calls ?? []), tc],
          }));
          break;
        }
        case 'approval_required': {
          const approval: PendingApproval = {
            approval_id: typeof data.approval_id === 'string' ? data.approval_id : undefined,
            tool_call_id: typeof data.tool_call_id === 'string' ? data.tool_call_id : undefined,
            name: String(data.name ?? 'tool'),
            arguments: (data.arguments ?? {}) as Record<string, unknown> | string,
            reason: typeof data.reason === 'string' ? data.reason : undefined,
          };
          setRunApproval(approval);
          patchAssistant((m) => ({
            ...m,
            statusText: `Awaiting approval for ${approval.name}`,
            tool_calls: (m.tool_calls ?? []).map((tc) =>
              (approval.tool_call_id && tc.id === approval.tool_call_id) ||
              (tc.name === approval.name && tc.status === 'running')
                ? { ...tc, status: 'awaiting_approval' }
                : tc,
            ),
          }));
          break;
        }
        case 'tool_result': {
          const callId = String(data.id ?? data.tool_call_id ?? '');
          const name = String(data.name ?? '');
          const result = data.result;
          const okVal = data.ok === undefined ? true : Boolean(data.ok);
          const denied =
            typeof result === 'object' &&
            result !== null &&
            Boolean((result as Record<string, unknown>).denied);

          setRunApproval((prev) =>
            prev && (prev.tool_call_id === callId || prev.name === name) ? null : prev,
          );

          patchAssistant((m) => {
            const existing = m.tool_calls ?? [];
            let matched = false;
            const updated = existing.map((tc) => {
              if (
                !matched &&
                ((callId && tc.id === callId) ||
                  (!callId && tc.name === name && (tc.status === 'running' || tc.status === 'awaiting_approval')))
              ) {
                matched = true;
                return {
                  ...tc,
                  result,
                  ok: okVal,
                  duration_ms: typeof data.duration_ms === 'number' ? data.duration_ms : tc.duration_ms,
                  status: denied ? ('denied' as const) : okVal ? ('done' as const) : ('error' as const),
                };
              }
              return tc;
            });
            return {
              ...m,
              tool_calls: updated,
            };
          });

          // Auto-sync workspace / preview / browser / gallery when tools mutate state
          if (
            name === 'write_file' ||
            name === 'edit_file' ||
            name === 'multi_edit_file' ||
            name === 'move_file' ||
            name === 'delete_file' ||
            name === 'create_website_scaffold' ||
            name === 'git_commit' ||
            name === 'run_command'
          ) {
            void refreshFiles();
            void refreshChanges();
            setPreviewRevision((r) => r + 1);
          }
          if (name.startsWith('browser_')) {
            void refreshBrowser();
          }
          if (name.includes('image')) {
            void refreshGallery();
            void refreshFiles();
          }
          break;
        }
        case 'image': {
          const imgPath = String(data.path ?? '');
          const imgUrl = String(data.url ?? (imgPath ? getRawFileUrl(imgPath) : ''));
          if (imgUrl) {
            const imgItem: GeneratedImageItem = {
              path: imgPath,
              url: imgUrl,
              filename: imgPath.split('/').pop(),
              prompt: typeof data.prompt === 'string' ? data.prompt : undefined,
              seed: typeof data.seed === 'number' ? data.seed : null,
              width: typeof data.width === 'number' ? data.width : undefined,
              height: typeof data.height === 'number' ? data.height : undefined,
              elapsed_s: typeof data.elapsed_s === 'number' ? data.elapsed_s : undefined,
            };
            patchAssistant((m) => ({
              ...m,
              images: [...(m.images ?? []), imgItem],
            }));
            setGallery((prev) => [imgItem, ...prev.filter((g) => g.path !== imgItem.path)]);
          }
          break;
        }
        case 'memory': {
          const action = typeof data.action === 'string' ? data.action : 'saved';
          if (action === 'recalled') {
            const count =
              typeof data.count === 'number'
                ? data.count
                : Array.isArray(data.memories)
                  ? data.memories.length
                  : 0;
            if (count > 0) {
              patchAssistant((m) => ({
                ...m,
                memories: [
                  ...(m.memories ?? []),
                  {
                    action: 'recalled',
                    content: `Recalled ${count} ${count === 1 ? 'memory' : 'memories'} from vault`,
                  },
                ],
              }));
            }
          } else {
            const memObj =
              typeof data.memory === 'object' && data.memory !== null
                ? (data.memory as Record<string, unknown>)
                : data;
            const content = String(memObj.content ?? data.content ?? '');
            if (content) {
              patchAssistant((m) => ({
                ...m,
                memories: [
                  ...(m.memories ?? []),
                  {
                    id: (memObj.id ?? data.id) as string | number | undefined,
                    action,
                    content,
                    category: typeof memObj.category === 'string' ? memObj.category : undefined,
                  },
                ],
              }));
            }
          }
          break;
        }
        case 'plan': {
          const steps = Array.isArray(data.steps) ? data.steps : [];
          if (activeSessionIdRef.current === sessionId) {
            setPlan({
              session_id: sessionId,
              goal: String(data.goal ?? ''),
              steps: steps.map((s: Record<string, unknown>) => ({
                id: String(s.id ?? ''),
                title: String(s.title ?? ''),
                status: (s.status as SessionPlan['steps'][number]['status']) ?? 'pending',
              })),
              updated_at: typeof data.updated_at === 'string' ? data.updated_at : new Date().toISOString(),
            });
          }
          break;
        }
        case 'context_usage': {
          if (activeSessionIdRef.current === sessionId) {
            const est = Number(data.estimated_tokens ?? 0);
            const ctx = Number(data.ctx_size ?? 0);
            setContextUsage({
              estimated_tokens: est,
              ctx_size: ctx,
              percent: typeof data.percent === 'number' ? data.percent : ctx > 0 ? Math.round((est / ctx) * 100) : 0,
            });
          }
          break;
        }
        case 'checkpoint': {
          const cpId = typeof data.checkpoint_id === 'string' ? data.checkpoint_id : undefined;
          if (cpId) {
            patchAssistant((m) => ({ ...m, checkpoint_id: cpId }));
          }
          void refreshChanges();
          break;
        }
        case 'error': {
          const errMsg = String(data.error ?? data.message ?? data.detail ?? 'Stream error');
          patchAssistant((m) => ({ ...m, error: errMsg, isStreaming: false, statusText: undefined }));
          break;
        }
        case 'done': {
          patchAssistant((m) => ({ ...m, isStreaming: false, statusText: undefined }));
          break;
        }
        default:
          break;
      }
    };

    try {
      await streamChat(
        sessionId,
        {
          message: text,
          attachments: currentAttachments.map((a) => ({
            path: a.path,
            name: a.name,
            mime_type: a.mime_type,
          })),
          enable_thinking: enableThinking,
          use_tools: useTools,
          use_memory: useMemory,
          temperature,
          max_tokens: maxTokens,
          max_agent_steps: maxAgentSteps,
          harness_mode: effectiveMode,
          active_skills: opts?.activeSkills,
        },
        handleEvent,
        controller.signal,
      );
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        const message = err instanceof Error ? err.message : 'Connection interrupted';
        patchAssistant((m) => ({ ...m, error: message, isStreaming: false, statusText: undefined }));
      } else {
        patchAssistant((m) => ({ ...m, isStreaming: false, statusText: undefined }));
      }
    } finally {
      if (activeRunsRef.current.get(sessionId) === runRecord) {
        activeRunsRef.current.delete(sessionId);
      }
      patchAssistant((m) => ({ ...m, isStreaming: false, statusText: undefined }));
      setRunApproval(null);
      syncRunBadges();
      if (activeSessionIdRef.current === sessionId) {
        setIsStreaming(false);
      }
      void refreshSessions();
      void refreshFiles();
      void refreshChanges();
    }
  };

  const handleStopStreaming = () => {
    if (!activeSessionId) return;
    void stopSession(activeSessionId).catch(() => {});
    const activeRun = activeRunsRef.current.get(activeSessionId);
    if (activeRun) {
      activeRun.controller.abort();
    }
  };

  const handleApprove = async (approved: boolean, approveForSession = false) => {
    if (!activeSessionId || !pendingApproval) return;
    await approveToolCall(activeSessionId, approved, pendingApproval.approval_id, approveForSession);
    const activeRun = activeRunsRef.current.get(activeSessionId);
    if (activeRun) {
      activeRun.pendingApproval = null;
    }
    setPendingApproval(null);
    syncRunBadges();
  };

  const handleToggleThinking = () => {
    const next = !enableThinking;
    setEnableThinking(next);
    void updateConfig({ enable_thinking: next }).catch(() => {});
  };

  const handleHarnessModeChange = (next: HarnessMode) => {
    setHarnessMode(next);
    void updateConfig({ harness_mode: next }).catch(() => {});
  };

  const handleEditAndResend = async (messageId: string, newText: string) => {
    if (!activeSessionId || isStreaming) return;
    try {
      await truncateMessagesFrom(activeSessionId, messageId);
      await loadSessionById(activeSessionId);
      await handleSendMessage(newText);
    } catch {
      // Ignore
    }
  };

  const handleRegenerate = async (assistantMessageId: string) => {
    if (!activeSessionId || isStreaming) return;
    const idx = messages.findIndex((m) => m.id === assistantMessageId);
    if (idx < 0) return;
    let lastUserText = '';
    for (let i = idx - 1; i >= 0; i -= 1) {
      if (messages[i].role === 'user') {
        lastUserText = messages[i].content;
        break;
      }
    }
    if (!lastUserText) return;
    try {
      // Truncate from the preceding user message if available, else the assistant message
      const userIdx = messages
        .slice(0, idx)
        .map((m) => m.role)
        .lastIndexOf('user');
      const targetId = userIdx >= 0 ? messages[userIdx].id : assistantMessageId;
      await truncateMessagesFrom(activeSessionId, targetId);
      await loadSessionById(activeSessionId);
      await handleSendMessage(lastUserText);
    } catch {
      // Ignore
    }
  };

  const handleForkSession = async (upToMessageId?: string) => {
    if (!activeSessionId) return;
    try {
      const forked = await forkSession(activeSessionId, upToMessageId);
      await refreshSessions();
      await loadSessionById(forked.id);
      addToast('Forked thread');
    } catch {
      // Ignore
    }
  };

  const handleCompactSession = async () => {
    if (!activeSessionId || isStreaming) return;
    try {
      await compactSession(activeSessionId);
      await loadSessionById(activeSessionId);
      addToast('Thread context compacted');
    } catch {
      // Ignore
    }
  };

  const handleRestoreCheckpoint = async (checkpointId: string) => {
    try {
      await restoreCheckpoint(checkpointId);
      await refreshFiles();
      await refreshChanges();
      if (openFilePath) {
        void handleOpenFileInInspector(openFilePath);
      }
      addToast('Restored workspace checkpoint');
    } catch {
      // Ignore
    }
  };

  const handlePinSession = async (sessionId: string, pinned: boolean) => {
    try {
      await pinSession(sessionId, pinned);
      await refreshSessions();
      addToast(pinned ? 'Pinned thread' : 'Unpinned thread', 'info');
    } catch {
      // Ignore
    }
  };

  const handleTogglePinFile = (relPath: string) => {
    setPinnedFiles((prev) =>
      prev.includes(relPath) ? prev.filter((p) => p !== relPath) : [...prev, relPath],
    );
  };

  const handleRunInTerminal = (command: string) => {
    setInspectorOpen(true);
    setInspectorTab('terminal');
    setInitialTerminalCmd(command);
  };

  const handleSaveCode = async (relPath: string, code: string) => {
    await saveFileContent(relPath, code);
    await refreshFiles();
    addToast(`Saved ${relPath}`);
  };

  const handleRunSlashCommand = async (cmd: string, arg: string): Promise<boolean> => {
    const name = cmd.replace(/^\/+/, '').toLowerCase();
    switch (name) {
      case 'plan':
        handleHarnessModeChange('plan');
        if (arg) await handleSendMessage(arg, { overrideMode: 'plan' });
        return true;
      case 'agent':
        handleHarnessModeChange('agent');
        if (arg) await handleSendMessage(arg, { overrideMode: 'agent' });
        return true;
      case 'ask':
        handleHarnessModeChange('ask');
        if (arg) await handleSendMessage(arg, { overrideMode: 'ask' });
        return true;
      case 'compact':
        await handleCompactSession();
        return true;
      case 'fork':
        await handleForkSession();
        return true;
      case 'export':
        if (activeSessionId) {
          window.open(getSessionExportUrl(activeSessionId), '_blank', 'noopener');
        }
        return true;
      case 'new':
      case 'clear':
        await handleCreateSession();
        return true;
      case 'terminal':
        setInspectorOpen(true);
        setInspectorTab('terminal');
        return true;
      case 'diff':
      case 'changes':
        setInspectorOpen(true);
        setInspectorTab('changes');
        void refreshChanges();
        return true;
      case 'imagine':
        setMode('studio');
        return true;
      case 'remember':
        if (arg.trim()) {
          await createMemory({ content: arg.trim(), category: 'general', tags: [], pinned: true, source: 'slash' });
          addToast('Saved pinned memory');
        } else {
          setMode('memory');
        }
        return true;
      case 'hooks':
        setMcpSubTab('hooks');
        setMode('mcp');
        return true;
      case 'workflows':
        setMcpSubTab('skills');
        setMode('mcp');
        return true;
      case 'automations':
        setMode('automations');
        return true;
      default:
        return false;
    }
  };

  const handleCreateFile = async (relPath: string) => {
    try {
      await saveFileContent(relPath, '');
      await refreshFiles();
      await handleOpenFileInInspector(relPath);
    } catch {
      // Ignore
    }
  };

  const handleCreateFolder = async (relPath: string) => {
    try {
      await createFolder(relPath);
      await refreshFiles();
    } catch {
      // Ignore
    }
  };

  const handleSendTerminalToHarness = (text: string) => {
    setMode('harness');
    void handleSendMessage(text);
  };

  // ------------------------------------------------------------------
  // RPG ("???") Story Handlers
  // ------------------------------------------------------------------

  const handleCreateRpgSession = async () => {
    try {
      const created = await createSession('New story', 'rpg');
      setRpgSessions((prev) => [created, ...prev]);
      activeRpgSessionIdRef.current = created.id;
      setActiveRpgSessionId(created.id);
      setRpgMessages([]);
      setRpgStreaming(false);
      setRpgCodex([]);
      setRpgSettings({ ...DEFAULT_RPG_SETTINGS, session_id: created.id });
      setMode('rpg');
    } catch {
      addToast('Unable to create story thread', 'warn');
    }
  };

  const handleRenameRpgSession = async (id: string, title: string) => {
    try {
      const updated = await renameSession(id, title);
      setRpgSessions((prev) => prev.map((s) => (s.id === id ? { ...s, title: updated.title || title } : s)));
    } catch {
      // Ignore
    }
  };

  const handlePinRpgSession = async (id: string, pinned: boolean) => {
    try {
      await pinSession(id, pinned);
      await refreshRpgSessions();
    } catch {
      // Ignore
    }
  };

  const handleDeleteRpgSession = async (id: string) => {
    try {
      const run = rpgRunsRef.current.get(id);
      if (run) {
        run.controller.abort();
        rpgRunsRef.current.delete(id);
      }
      await deleteSession(id);
      const remaining = rpgSessions.filter((s) => s.id !== id);
      setRpgSessions(remaining);
      if (activeRpgSessionId === id) {
        if (remaining.length > 0) {
          await loadRpgSessionById(remaining[0].id);
        } else {
          activeRpgSessionIdRef.current = null;
          setActiveRpgSessionId(null);
          setRpgMessages([]);
          setRpgCodex([]);
          setRpgStreaming(false);
          setRpgSettings(DEFAULT_RPG_SETTINGS);
        }
      }
    } catch {
      // Ignore
    }
  };

  const ensureActiveRpgSession = async (titleHint = 'New story'): Promise<string> => {
    if (activeRpgSessionIdRef.current) return activeRpgSessionIdRef.current;
    const created = await createSession(titleHint.slice(0, 48) || 'New story', 'rpg');
    activeRpgSessionIdRef.current = created.id;
    setActiveRpgSessionId(created.id);
    setRpgSessions((prev) => [created, ...prev]);
    setRpgSettings((prev) => ({ ...prev, session_id: created.id }));
    return created.id;
  };

  const handleSendRpgMessage = async (text: string) => {
    const trimmed = text.trim();
    if (!trimmed) return;
    const sessionId = await ensureActiveRpgSession(trimmed);
    const prior = rpgRunsRef.current.get(sessionId);
    if (prior) {
      prior.controller.abort();
      rpgRunsRef.current.delete(sessionId);
    }

    let userTempId = `user-${Date.now()}`;
    let asstTempId = `assistant-${Date.now() + 1}`;
    const userMsg: ChatMessage = {
      id: userTempId,
      role: 'user',
      content: trimmed,
      created_at: new Date().toISOString(),
    };
    const asstMsg: ChatMessage = {
      id: asstTempId,
      role: 'assistant',
      content: '',
      thinking: '',
      images: [],
      isStreaming: true,
      statusText: 'Weaving scene...',
      created_at: new Date().toISOString(),
    };

    const controller = new AbortController();
    const runRecord = { assistantMsg: asstMsg, controller };
    rpgRunsRef.current.set(sessionId, runRecord);
    if (activeRpgSessionIdRef.current === sessionId) {
      setRpgMessages((prev) => [...prev, userMsg, asstMsg]);
      setRpgStreaming(true);
    }

    const patchAsst = (updater: (m: ChatMessage) => ChatMessage) => {
      const next = updater(runRecord.assistantMsg);
      runRecord.assistantMsg = next;
      if (activeRpgSessionIdRef.current === sessionId) {
        setRpgMessages((prev) =>
          prev.some((m) => m.id === asstTempId || m.id === next.id)
            ? prev.map((m) => (m.id === asstTempId || m.id === next.id ? next : m))
            : [...prev, next],
        );
      }
    };

    try {
      await streamRpgChat(
        sessionId,
        {
          message: trimmed,
          enable_thinking: enableThinking,
          temperature,
          max_tokens: Math.min(maxTokens, 4096),
        },
        (evt) => {
          const { event, data } = evt;
          if (event === 'message_saved' && typeof data.user_message_id === 'string') {
            const realUserId = data.user_message_id;
            const prevUserId = userTempId;
            userTempId = realUserId;
            if (activeRpgSessionIdRef.current === sessionId) {
              setRpgMessages((prev) =>
                prev.map((m) => (m.id === prevUserId ? { ...m, id: realUserId } : m)),
              );
            }
          } else if (event === 'status') {
            patchAsst((m) => ({ ...m, statusText: String(data.message ?? m.statusText ?? '') }));
          } else if (event === 'thinking') {
            const d = String(data.delta ?? '');
            if (d) patchAsst((m) => ({ ...m, thinking: (m.thinking ?? '') + d }));
          } else if (event === 'token') {
            const d = String(data.delta ?? '');
            if (d) patchAsst((m) => ({ ...m, content: m.content + d }));
          } else if (event === 'rpg_memory_update') {
            if (Array.isArray(data.entries)) {
              void refreshRpgCodex(sessionId);
            }
            addToast(`Story Codex updated (${String(data.changed ?? 1)})`);
          } else if (event === 'error') {
            patchAsst((m) => ({ ...m, isStreaming: false, error: String(data.message ?? 'Story stream error') }));
          } else if (event === 'done') {
            const realAsstId = typeof data.message_id === 'string' ? data.message_id : asstTempId;
            const oldAsstId = asstTempId;
            asstTempId = realAsstId;
            const meta = (data.meta && typeof data.meta === 'object' ? data.meta : undefined) as ChatMessage['meta'];
            const finalContent = typeof data.content === 'string' ? data.content : runRecord.assistantMsg.content;
            runRecord.assistantMsg = {
              ...runRecord.assistantMsg,
              id: realAsstId,
              content: finalContent,
              isStreaming: false,
              meta,
            };
            if (activeRpgSessionIdRef.current === sessionId) {
              setRpgMessages((prev) =>
                prev.map((m) => (m.id === oldAsstId ? runRecord.assistantMsg : m)),
              );
            }
          }
        },
        controller.signal,
      );
    } catch (err) {
      if ((err as Error)?.name !== 'AbortError') {
        patchAsst((m) => ({
          ...m,
          isStreaming: false,
          error: err instanceof Error ? err.message : 'Lost connection to Colab backend',
        }));
      }
    } finally {
      rpgRunsRef.current.delete(sessionId);
      if (activeRpgSessionIdRef.current === sessionId) {
        setRpgStreaming(false);
        setRpgMessages((prev) =>
          prev.map((m) => (m.id === asstTempId ? { ...m, isStreaming: false } : m)),
        );
      }
      void refreshRpgSessions();
    }
  };

  const handleStopRpg = () => {
    const sid = activeRpgSessionIdRef.current;
    if (!sid) return;
    const run = rpgRunsRef.current.get(sid);
    if (run) run.controller.abort();
    void stopRpgSession(sid).catch(() => {});
  };

  const handleRpgEditAndResend = async (messageId: string, newText: string) => {
    const sid = activeRpgSessionIdRef.current;
    if (!sid) return;
    try {
      await truncateMessagesFrom(sid, messageId, true);
      const idx = rpgMessages.findIndex((m) => m.id === messageId);
      if (idx >= 0) setRpgMessages((prev) => prev.slice(0, idx));
      await handleSendRpgMessage(newText);
    } catch {
      addToast('Unable to edit message', 'warn');
    }
  };

  const handleRpgRegenerate = async (assistantMessageId: string) => {
    const sid = activeRpgSessionIdRef.current;
    if (!sid) return;
    const idx = rpgMessages.findIndex((m) => m.id === assistantMessageId);
    if (idx <= 0) return;
    const prevUser = [...rpgMessages.slice(0, idx)].reverse().find((m) => m.role === 'user');
    if (!prevUser) return;
    await handleRpgEditAndResend(prevUser.id, prevUser.content);
  };

  const handleIllustrateRpgBubble = async (messageId: string, opts?: RpgIllustrateOptions) => {
    const sid = activeRpgSessionIdRef.current;
    if (!sid) return;
    setIllustratingMsgIds((prev) => new Set(prev).add(messageId));
    try {
      const res = await illustrateRpgBubble(sid, messageId, opts);
      if (res.message && activeRpgSessionIdRef.current === sid) {
        setRpgMessages((prev) => prev.map((m) => (m.id === messageId ? res.message! : m)));
      } else {
        setRpgMessages((prev) =>
          prev.map((m) =>
            m.id === messageId ? { ...m, images: [...(m.images ?? []), res.image] } : m,
          ),
        );
      }
      addToast(
        res.image.consistency_mode === 'omni'
          ? 'Scene rendered with Omni character refs'
          : 'Scene rendered for bubble',
      );
    } catch (err) {
      addToast(err instanceof Error ? err.message : 'Scene rendering failed', 'warn');
    } finally {
      setIllustratingMsgIds((prev) => {
        const next = new Set(prev);
        next.delete(messageId);
        return next;
      });
    }
  };

  const handleDeleteRpgBubbleImage = async (messageId: string, imageId: string) => {
    const sid = activeRpgSessionIdRef.current;
    if (!sid) return;
    try {
      const updated = await deleteRpgBubbleImage(sid, messageId, imageId);
      if (updated && activeRpgSessionIdRef.current === sid) {
        setRpgMessages((prev) => prev.map((m) => (m.id === messageId ? updated : m)));
      }
    } catch {
      addToast('Unable to remove image', 'warn');
    }
  };

  const handleCreateRpgCodexEntry = async (payload: {
    category: RpgCodexCategory;
    name: string;
    summary?: string;
    appearance?: string;
    attributes?: Record<string, unknown>;
    pinned?: boolean;
  }) => {
    const sid = await ensureActiveRpgSession('New story');
    const created = await createRpgCodexEntry({ ...payload, session_id: sid });
    setRpgCodex((prev) => [created, ...prev]);
    addToast(`Added ${created.name} to Codex`);
  };

  const handleUpdateRpgCodexEntry = async (
    entryId: string,
    patch: Partial<{
      category: RpgCodexCategory;
      name: string;
      summary: string;
      appearance: string;
      attributes: Record<string, unknown>;
      pinned: boolean;
    }>,
  ) => {
    const updated = await updateRpgCodexEntry(entryId, patch);
    setRpgCodex((prev) => prev.map((e) => (e.id === entryId ? updated : e)));
  };

  const handleDeleteRpgCodexEntry = async (entryId: string) => {
    await deleteRpgCodexEntry(entryId);
    setRpgCodex((prev) => prev.filter((e) => e.id !== entryId));
  };

  const handleGenerateRpgPortrait = async (entryId: string) => {
    setGeneratingPortraitIds((prev) => new Set(prev).add(entryId));
    try {
      const res = await generateRpgCharacterPortrait(entryId);
      setRpgCodex((prev) => prev.map((e) => (e.id === entryId ? res.entry : e)));
      addToast(`Reference portrait saved for ${res.entry.name}`);
    } catch (err) {
      addToast(err instanceof Error ? err.message : 'Portrait generation failed', 'warn');
    } finally {
      setGeneratingPortraitIds((prev) => {
        const next = new Set(prev);
        next.delete(entryId);
        return next;
      });
    }
  };

  const handleUploadRpgPortrait = async (entryId: string, file: File) => {
    try {
      const updated = await uploadRpgCharacterPortrait(entryId, file);
      setRpgCodex((prev) => prev.map((e) => (e.id === entryId ? updated : e)));
      addToast(`Uploaded portrait for ${updated.name}`);
    } catch (err) {
      addToast(err instanceof Error ? err.message : 'Upload failed', 'warn');
    }
  };

  const handlePromoteBubbleImage = async (entryId: string, imagePath: string) => {
    try {
      const updated = await promoteImageToCharacterPortrait(entryId, imagePath);
      setRpgCodex((prev) => prev.map((e) => (e.id === entryId ? updated : e)));
      addToast(`Pinned as reference portrait for ${updated.name}`);
    } catch (err) {
      addToast(err instanceof Error ? err.message : 'Unable to pin reference portrait', 'warn');
    }
  };

  const handleSyncRpgCodex = async () => {
    const sid = activeRpgSessionIdRef.current;
    if (!sid) return;
    setSyncingCodex(true);
    try {
      const res = await extractRpgCodex(sid);
      setRpgCodex(res.entries);
      addToast(`Synced ${res.added_or_updated} Codex entries`);
    } catch (err) {
      addToast(err instanceof Error ? err.message : 'Codex sync failed', 'warn');
    } finally {
      setSyncingCodex(false);
    }
  };

  const handleUpdateRpgSettings = async (
    patch: Partial<Omit<RpgSessionSettings, 'session_id' | 'updated_at'>>,
  ) => {
    const sid = await ensureActiveRpgSession('New story');
    const updated = await updateRpgSettings(sid, patch);
    setRpgSettings(updated);
    addToast('Story style saved');
  };

  const activeSession = sessions.find((s) => s.id === activeSessionId);
  const activeRpgSession = rpgSessions.find((s) => s.id === activeRpgSessionId);

  return (
    <div
      className={`h-[100dvh] w-screen flex flex-col overflow-hidden ${draggingPane ? 'select-none' : ''}`}
      style={{ backgroundColor: 'var(--bg)', color: 'var(--ink)' }}
    >
      <TopBar
        mode={mode}
        workspaceRoot={workspaceRoot}
        gpuStatus={gpuStatus}
        gitSummary={gitSummary}
        leftOpen={leftOpen}
        inspectorOpen={inspectorOpen}
        grade={grade}
        uiExperience={uiExperience}
        onUiExperienceChange={handleUiExperienceChange}
        onToggleLeft={() => setLeftOpen((v) => !v)}
        onToggleInspector={() => setInspectorOpen((v) => !v)}
        onToggleGrade={() => setGrade((g) => (g === 'evening' ? 'light' : 'evening'))}
        onOpenCompute={() => setMode('compute')}
        onOpenPalette={() => setPaletteOpen(true)}
        onOpenShortcuts={() => setShortcutsOpen(true)}
        onOpenChanges={() => {
          setInspectorOpen(true);
          setInspectorTab('changes');
          void refreshChanges();
        }}
        onOpenMountPrompt={() => {
          setLeftOpen(true);
          setShowMountForm(true);
        }}
      />

      {/* 3-Pane Resizable Workbench Body with Smooth Animated Drawers */}
      <div className="flex-1 flex min-h-0 overflow-hidden relative">
        {isMobile ? (
          <>
            <div
              aria-hidden="true"
              onClick={() => setLeftOpen(false)}
              className="drawer-backdrop"
              style={{
                opacity: leftOpen ? 1 : 0,
                pointerEvents: leftOpen ? 'auto' : 'none',
              }}
            />
            <div
              className="drawer-shell-mobile-left"
              aria-hidden={!leftOpen}
              inert={!leftOpen ? true : undefined}
              style={{
                transform: leftOpen ? 'translateX(0)' : 'translateX(-100%)',
                opacity: leftOpen ? 1 : 0.92,
                pointerEvents: leftOpen ? 'auto' : 'none',
              }}
            >
              <LeftRail
                width={leftWidth}
                mode={mode}
                onModeChange={setMode}
                uiExperience={uiExperience}
                isMobile={isMobile}
                onCloseMobile={() => setLeftOpen(false)}
                sessions={sessions}
                activeSessionId={activeSessionId}
                runningSessionIds={runningSessionIds}
                approvalSessionIds={approvalSessionIds}
                onSelectSession={(id) => void loadSessionById(id)}
                onCreateSession={() => void handleCreateSession()}
                onRenameSession={(id, title) => void handleRenameSession(id, title)}
                onPinSession={(id, pinned) => void handlePinSession(id, pinned)}
                onDeleteSession={(id) => void handleDeleteSession(id)}
                rpgSessions={rpgSessions}
                activeRpgSessionId={activeRpgSessionId}
                onSelectRpgSession={(id) => void loadRpgSessionById(id)}
                onCreateRpgSession={() => void handleCreateRpgSession()}
                onRenameRpgSession={(id, title) => void handleRenameRpgSession(id, title)}
                onPinRpgSession={(id, pinned) => void handlePinRpgSession(id, pinned)}
                onDeleteRpgSession={(id) => void handleDeleteRpgSession(id)}
                workspaceRoot={workspaceRoot}
                fileTree={fileTree}
                activeFilePath={openFilePath}
                pinnedFiles={pinnedFiles}
                onTogglePinFile={handleTogglePinFile}
                hasRules={hasRules}
                showMountForm={showMountForm}
                onToggleMountForm={setShowMountForm}
                onMountWorkspace={handleMountWorkspace}
                onRefreshFiles={() => void refreshFiles()}
                onUploadEntries={handleUploadEntries}
                onOpenFileInInspector={(p) => void handleOpenFileInInspector(p)}
                onOpenHtmlPreview={handleOpenHtmlPreview}
                onAttachToPrompt={addAttachment}
                onDeleteFile={handleDeleteWorkspaceFile}
                onCreateFile={handleCreateFile}
                onCreateFolder={handleCreateFolder}
              />
            </div>
          </>
        ) : (
          <>
            <div
              className="drawer-shell-desktop"
              data-dragging={draggingPane === 'left'}
              aria-hidden={!leftOpen}
              inert={!leftOpen ? true : undefined}
              style={{
                width: leftOpen ? `${leftWidth}px` : '0px',
                opacity: leftOpen ? 1 : 0,
                pointerEvents: leftOpen ? 'auto' : 'none',
              }}
            >
              <div
                className="drawer-inner-left"
                style={{
                  width: `${leftWidth}px`,
                  transform: leftOpen ? 'translateX(0)' : 'translateX(-14px)',
                }}
              >
                <LeftRail
                  width={leftWidth}
                  mode={mode}
                  onModeChange={setMode}
                  uiExperience={uiExperience}
                  isMobile={false}
                  sessions={sessions}
                  activeSessionId={activeSessionId}
                  runningSessionIds={runningSessionIds}
                  approvalSessionIds={approvalSessionIds}
                  onSelectSession={(id) => void loadSessionById(id)}
                  onCreateSession={() => void handleCreateSession()}
                  onRenameSession={(id, title) => void handleRenameSession(id, title)}
                  onPinSession={(id, pinned) => void handlePinSession(id, pinned)}
                  onDeleteSession={(id) => void handleDeleteSession(id)}
                  rpgSessions={rpgSessions}
                  activeRpgSessionId={activeRpgSessionId}
                  onSelectRpgSession={(id) => void loadRpgSessionById(id)}
                  onCreateRpgSession={() => void handleCreateRpgSession()}
                  onRenameRpgSession={(id, title) => void handleRenameRpgSession(id, title)}
                  onPinRpgSession={(id, pinned) => void handlePinRpgSession(id, pinned)}
                  onDeleteRpgSession={(id) => void handleDeleteRpgSession(id)}
                  workspaceRoot={workspaceRoot}
                  fileTree={fileTree}
                  activeFilePath={openFilePath}
                  pinnedFiles={pinnedFiles}
                  onTogglePinFile={handleTogglePinFile}
                  hasRules={hasRules}
                  showMountForm={showMountForm}
                  onToggleMountForm={setShowMountForm}
                  onMountWorkspace={handleMountWorkspace}
                  onRefreshFiles={() => void refreshFiles()}
                  onUploadEntries={handleUploadEntries}
                  onOpenFileInInspector={(p) => void handleOpenFileInInspector(p)}
                  onOpenHtmlPreview={handleOpenHtmlPreview}
                  onAttachToPrompt={addAttachment}
                  onDeleteFile={handleDeleteWorkspaceFile}
                  onCreateFile={handleCreateFile}
                  onCreateFolder={handleCreateFolder}
                />
              </div>
            </div>
            {leftOpen && (
              <div
                role="separator"
                aria-orientation="vertical"
                aria-label="Resize left navigation rail"
                className="pane-resizer"
                data-dragging={draggingPane === 'left'}
                onPointerDown={() => setDraggingPane('left')}
              />
            )}
          </>
        )}

        {/* Center Primary Canvas */}
        <main id="top" className="flex-1 flex min-w-0 min-h-0 overflow-hidden">
          <div key={mode} className="view-fade-in flex-1 flex min-w-0 min-h-0 overflow-hidden">
          {mode === 'harness' && (
            <HarnessView
              sessionId={activeSessionId}
              sessionTitle={activeSession?.title || 'New thread'}
              messages={messages}
              isStreaming={isStreaming}
              pendingApproval={pendingApproval}
              attachments={attachments}
              onRemoveAttachment={(path) =>
                setAttachments((prev) => prev.filter((a) => a.path !== path))
              }
              onUploadAndAttach={handleUploadAndAttach}
              onAttachFile={addAttachment}
              enableThinking={enableThinking}
              onToggleThinking={handleToggleThinking}
              useTools={useTools}
              onToggleTools={() => setUseTools((v) => !v)}
              useMemory={useMemory}
              onToggleMemory={() => setUseMemory((v) => !v)}
              harnessMode={harnessMode}
              onHarnessModeChange={handleHarnessModeChange}
              temperature={temperature}
              maxTokens={maxTokens}
              maxAgentSteps={maxAgentSteps}
              onTemperatureChange={setTemperature}
              onMaxTokensChange={(val) => {
                setMaxTokens(val);
                void updateConfig({ max_tokens: val }).catch(() => {});
              }}
              onMaxAgentStepsChange={(val) => {
                setMaxAgentSteps(val);
                void updateConfig({ max_agent_steps: val }).catch(() => {});
              }}
              onSendMessage={handleSendMessage}
              onStopStreaming={handleStopStreaming}
              onApprove={handleApprove}
              onEditAndResend={handleEditAndResend}
              onRegenerate={handleRegenerate}
              onForkSession={handleForkSession}
              onCompactSession={handleCompactSession}
              onRestoreCheckpoint={handleRestoreCheckpoint}
              onRunSlashCommand={handleRunSlashCommand}
              plan={plan}
              contextUsage={contextUsage}
              skills={skills}
              workflows={workflows}
              pinnedFiles={pinnedFiles}
              onUnpinFile={handleTogglePinFile}
              onRunInTerminal={handleRunInTerminal}
              onSaveCode={handleSaveCode}
              fileTree={fileTree}
              onOpenPreview={handleOpenHtmlPreview}
              onOpenFile={(p) => void handleOpenFileInInspector(p)}
              onOpenImageInStudio={handleOpenImageInStudio}
              onOpenBrowser={handleOpenBrowserInspector}
              gpuStatus={gpuStatus}
              onOpenCompute={() => setMode('compute')}
              workspaceRoot={workspaceRoot}
              uiExperience={uiExperience}
            />
          )}

          {mode === 'rpg' && (
            <RpgView
              sessionId={activeRpgSessionId}
              sessionTitle={activeRpgSession?.title || '???'}
              messages={rpgMessages}
              isStreaming={rpgStreaming}
              codex={rpgCodex}
              settings={rpgSettings}
              gpuStatus={gpuStatus}
              isMobile={isMobile}
              temperature={temperature}
              maxTokens={maxTokens}
              enableThinking={enableThinking}
              onTemperatureChange={setTemperature}
              onMaxTokensChange={(val) => {
                setMaxTokens(val);
                void updateConfig({ max_tokens: val }).catch(() => {});
              }}
              onToggleThinking={handleToggleThinking}
              onSendMessage={handleSendRpgMessage}
              onStopStreaming={handleStopRpg}
              onEditAndResend={handleRpgEditAndResend}
              onRegenerate={handleRpgRegenerate}
              onIllustrateBubble={handleIllustrateRpgBubble}
              onDeleteBubbleImage={handleDeleteRpgBubbleImage}
              onCreateCodexEntry={handleCreateRpgCodexEntry}
              onUpdateCodexEntry={handleUpdateRpgCodexEntry}
              onDeleteCodexEntry={handleDeleteRpgCodexEntry}
              onGeneratePortrait={handleGenerateRpgPortrait}
              onUploadPortrait={handleUploadRpgPortrait}
              onPromoteBubbleImage={handlePromoteBubbleImage}
              onSyncCodex={handleSyncRpgCodex}
              onUpdateSettings={handleUpdateRpgSettings}
              onOpenCompute={() => setMode('compute')}
              illustratingMsgIds={illustratingMsgIds}
              generatingPortraitIds={generatingPortraitIds}
              syncingCodex={syncingCodex}
            />
          )}

          {mode === 'studio' && (
            <ImageStudioView
              gallery={gallery}
              fileTree={fileTree}
              gpuStatus={gpuStatus}
              initialEditSource={initialEditSource}
              onClearInitialEditSource={() => setInitialEditSource(null)}
              onImageCreated={(img) => {
                setGallery((prev) => [img, ...prev.filter((g) => g.path !== img.path)]);
                void refreshFiles();
              }}
              onRefreshGallery={() => void refreshGallery()}
              onAttachToHarness={handleAttachFromStudio}
              onOpenCompute={() => setMode('compute')}
            />
          )}

          {mode === 'memory' && (
            <MemoryVaultView
              activeSessionId={activeSessionId}
              onExtractMemories={async (sid) => {
                const res = await extractSessionMemories(sid);
                return { saved: res.added };
              }}
            />
          )}

          {mode === 'mcp' && (
            <McpToolsView
              initialTab={mcpSubTab}
              onSkillsChanged={() => void refreshSkillsAndRules()}
              onWorkflowsChanged={() => void refreshSkillsAndRules()}
              onRulesChanged={() => {
                void refreshSkillsAndRules();
                addToast('Workspace rules saved');
              }}
            />
          )}

          {mode === 'automations' && (
            <AutomationsView
              onOpenSession={(sid) => {
                setMode('harness');
                void loadSessionById(sid);
              }}
              onNotify={(msg) => addToast(msg)}
            />
          )}

          {mode === 'compute' && (
            <ComputeView
              config={config}
              gpuStatus={gpuStatus}
              onConfigUpdated={setConfig}
              onRefreshGpu={refreshGpu}
              uiExperience={uiExperience}
              onUiExperienceChange={handleUiExperienceChange}
              onRemoteConnected={async () => {
                await hydrateAll();
                addToast('Connected to remote Colab Harness');
              }}
            />
          )}
          </div>
        </main>

        {/* Right Contextual Inspector Drawer (Smooth Animated) */}
        {isMobile ? (
          <div
            className="drawer-shell-mobile-right"
            aria-hidden={!inspectorOpen}
            inert={!inspectorOpen ? true : undefined}
            style={{
              transform: inspectorOpen ? 'translateX(0)' : 'translateX(100%)',
              opacity: inspectorOpen ? 1 : 0.92,
              pointerEvents: inspectorOpen ? 'auto' : 'none',
            }}
          >
            <InspectorDrawer
              width={inspectorWidth}
              isMobile={true}
              activeTab={inspectorTab}
              onTabChange={(tab) => {
                setInspectorTab(tab);
                if (tab === 'browser') void refreshBrowser();
              }}
              onClose={() => setInspectorOpen(false)}
              openFilePath={openFilePath}
              fileContent={fileContent}
              fileDirty={openFilePath !== null && fileContent !== savedFileContent}
              fileLoading={fileLoading}
              fileError={fileError}
              onFileContentChange={setFileContent}
              onSaveFile={handleSaveOpenFile}
              onReloadFile={() => {
                if (openFilePath) void handleOpenFileInInspector(openFilePath);
              }}
              fileTree={fileTree}
              previewPath={previewPath}
              onPreviewPathChange={(p) => {
                setPreviewPath(p);
                setPreviewRevision((r) => r + 1);
              }}
              previewRevision={previewRevision}
              onReloadPreview={() => setPreviewRevision((r) => r + 1)}
              browserState={browserState}
              onRefreshBrowser={() => void refreshBrowser()}
              changesOverview={changesOverview}
              onRefreshChanges={() => void refreshChanges()}
              onRestoreCheckpoint={handleRestoreCheckpoint}
              onSendTerminalToHarness={handleSendTerminalToHarness}
              initialTerminalCmd={initialTerminalCmd}
              onClearInitialTerminalCmd={() => setInitialTerminalCmd(null)}
              onEditImageInStudio={handleOpenImageInStudio}
              onAttachToPrompt={addAttachment}
            />
          </div>
        ) : (
          <>
            {inspectorOpen && (
              <div
                role="separator"
                aria-orientation="vertical"
                aria-label="Resize inspector drawer"
                className="pane-resizer"
                data-dragging={draggingPane === 'right'}
                onPointerDown={() => setDraggingPane('right')}
              />
            )}
            <div
              className="drawer-shell-desktop"
              data-dragging={draggingPane === 'right'}
              aria-hidden={!inspectorOpen}
              inert={!inspectorOpen ? true : undefined}
              style={{
                width: inspectorOpen ? `${inspectorWidth}px` : '0px',
                opacity: inspectorOpen ? 1 : 0,
                pointerEvents: inspectorOpen ? 'auto' : 'none',
              }}
            >
              <div
                className="drawer-inner-right"
                style={{
                  width: `${inspectorWidth}px`,
                  transform: inspectorOpen ? 'translateX(0)' : 'translateX(14px)',
                }}
              >
                <InspectorDrawer
                  width={inspectorWidth}
                  isMobile={false}
                  activeTab={inspectorTab}
                  onTabChange={(tab) => {
                    setInspectorTab(tab);
                    if (tab === 'browser') void refreshBrowser();
                  }}
                  onClose={() => setInspectorOpen(false)}
                  openFilePath={openFilePath}
                  fileContent={fileContent}
                  fileDirty={openFilePath !== null && fileContent !== savedFileContent}
                  fileLoading={fileLoading}
                  fileError={fileError}
                  onFileContentChange={setFileContent}
                  onSaveFile={handleSaveOpenFile}
                  onReloadFile={() => {
                    if (openFilePath) void handleOpenFileInInspector(openFilePath);
                  }}
                  fileTree={fileTree}
                  previewPath={previewPath}
                  onPreviewPathChange={(p) => {
                    setPreviewPath(p);
                    setPreviewRevision((r) => r + 1);
                  }}
                  previewRevision={previewRevision}
                  onReloadPreview={() => setPreviewRevision((r) => r + 1)}
                  browserState={browserState}
                  onRefreshBrowser={() => void refreshBrowser()}
                  changesOverview={changesOverview}
                  onRefreshChanges={() => void refreshChanges()}
                  onRestoreCheckpoint={handleRestoreCheckpoint}
                  onSendTerminalToHarness={handleSendTerminalToHarness}
                  initialTerminalCmd={initialTerminalCmd}
                  onClearInitialTerminalCmd={() => setInitialTerminalCmd(null)}
                  onEditImageInStudio={handleOpenImageInStudio}
                  onAttachToPrompt={addAttachment}
                />
              </div>
            </div>
          </>
        )}
      </div>

      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        sessions={sessions}
        fileTree={fileTree}
        workflows={workflows}
        onRunWorkflow={(wf) => {
          setMode('harness');
          handleHarnessModeChange(wf.mode);
          void handleSendMessage(wf.content.replace(/\{\{arg\}\}/g, 'the current workspace'));
        }}
        onSwitchMode={setMode}
        onNewThread={() => void handleCreateSession()}
        onSelectSession={(id) => {
          setMode('harness');
          void loadSessionById(id);
        }}
        onOpenFile={(p) => void handleOpenFileInInspector(p)}
        onOpenTerminal={() => {
          setInspectorOpen(true);
          setInspectorTab('terminal');
        }}
        onOpenChanges={() => {
          setInspectorOpen(true);
          setInspectorTab('changes');
          void refreshChanges();
        }}
        onToggleGrade={() => setGrade((g) => (g === 'evening' ? 'light' : 'evening'))}
        onCompactSession={() => void handleCompactSession()}
        onOpenMountPrompt={() => {
          setLeftOpen(true);
          setShowMountForm(true);
        }}
      />

      <ShortcutsModal open={shortcutsOpen} onClose={() => setShortcutsOpen(false)} />
      <ToastHost
        toasts={toasts}
        onDismiss={(id) => setToasts((prev) => prev.filter((t) => t.id !== id))}
      />
    </div>
  );
}
export default App;
