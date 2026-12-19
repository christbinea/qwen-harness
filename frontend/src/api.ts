import type {
  AutomationItem,
  AutomationRunItem,
  BrowserState,
  DiagnosticsInfo,
  ChangesOverview,
  ChatMessage,
  ChatStreamOptions,
  FileTreeNode,
  GeneratedImageItem,
  GitSummary,
  GpuStatus,
  HookItem,
  HarnessConfig,
  McpServerItem,
  MemoryItem,
  PersonaPreset,
  RpgCodexCategory,
  RpgCodexEntry,
  RpgIllustrateOptions,
  RpgSessionSettings,
  SessionDetail,
  SessionPlan,
  SessionSummary,
  SkillInfo,
  SseEvent,
  TerminalExecResult,
  ToolCallItem,
  ToolSpecItem,
  WorkflowInfo,
  WorkspaceInfo,
  WorkspaceSearchMatch,
} from './types';

const REMOTE_URL_KEY = 'qwen-harness-backend-url';
const REMOTE_TOKEN_KEY = 'qwen-harness-backend-token';
const UI_MODE_KEY = 'qwen-harness-ui-mode';

export function getRemoteBackendConfig(): { url: string; token: string } {
  try {
    return {
      url: (localStorage.getItem(REMOTE_URL_KEY) || '').trim().replace(/\/+$/, ''),
      token: (localStorage.getItem(REMOTE_TOKEN_KEY) || '').trim(),
    };
  } catch {
    return { url: '', token: '' };
  }
}

export function setRemoteBackendConfig(url: string, token: string): void {
  const cleanUrl = url.trim().replace(/\/+$/, '');
  const cleanToken = token.trim();
  if (cleanUrl) localStorage.setItem(REMOTE_URL_KEY, cleanUrl);
  else localStorage.removeItem(REMOTE_URL_KEY);
  if (cleanToken) localStorage.setItem(REMOTE_TOKEN_KEY, cleanToken);
  else localStorage.removeItem(REMOTE_TOKEN_KEY);
}

export function clearRemoteBackendConfig(): void {
  try {
    localStorage.removeItem(REMOTE_URL_KEY);
    localStorage.removeItem(REMOTE_TOKEN_KEY);
  } catch {
    // Ignore
  }
}

export function isHostedStaticOrigin(): boolean {
  try {
    return window.location.hostname.endsWith('.github.io');
  } catch {
    return false;
  }
}

export function consumeMagicConnectHash(): { connected: boolean; uiMode?: 'simple' | 'full' } {
  try {
    const rawHash = window.location.hash || '';
    if (!rawHash.includes('backend=') && !rawHash.includes('token=') && !rawHash.includes('ui=')) {
      return { connected: false };
    }
    const params = new URLSearchParams(rawHash.replace(/^#/, ''));
    const backend = (params.get('backend') || '').trim().replace(/\/+$/, '');
    const token = (params.get('token') || '').trim();
    const uiParam = (params.get('ui') || '').trim().toLowerCase();
    let connected = false;
    if (backend) {
      setRemoteBackendConfig(backend, token);
      connected = true;
    }
    let uiMode: 'simple' | 'full' | undefined;
    if (uiParam === 'simple' || uiParam === 'full') {
      uiMode = uiParam;
      localStorage.setItem(UI_MODE_KEY, uiMode);
    }
    window.history.replaceState(null, '', window.location.pathname + window.location.search);
    return { connected, uiMode };
  } catch {
    return { connected: false };
  }
}

export function apiUrl(path: string, includeQueryToken = false): string {
  const { url: base, token } = getRemoteBackendConfig();
  const isAbs = /^https?:\/\//i.test(path);
  let resolved = isAbs ? path : `${base}${path.startsWith('/') ? path : `/${path}`}`;
  if (includeQueryToken && token && !/[?&]token=/.test(resolved)) {
    const sep = resolved.includes('?') ? '&' : '?';
    resolved = `${resolved}${sep}token=${encodeURIComponent(token)}`;
  }
  return resolved;
}

export function resolveMediaUrl(rawUrl: string): string {
  if (!rawUrl) return '';
  if (/^(data:|blob:|https?:\/\/)/i.test(rawUrl)) return rawUrl;
  return apiUrl(rawUrl, true);
}

function getAuthHeaders(): Record<string, string> {
  const { token } = getRemoteBackendConfig();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

export async function testBackendConnection(
  url: string,
  token: string,
): Promise<{ ok: boolean; version?: string; workspace?: string; error?: string }> {
  const cleanUrl = url.trim().replace(/\/+$/, '');
  const cleanToken = token.trim();
  const target = `${cleanUrl}/api/health`;
  try {
    const res = await fetch(target, {
      headers: cleanToken ? { Authorization: `Bearer ${cleanToken}` } : {},
    });
    if (!res.ok) {
      return { ok: false, error: `HTTP ${res.status} — check URL and access token` };
    }
    const data = (await res.json()) as { ok?: boolean; version?: string; workspace?: string };
    return { ok: Boolean(data.ok), version: data.version, workspace: data.workspace };
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : 'Unable to reach backend' };
  }
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(apiUrl(url), {
    headers: {
      ...(init?.body instanceof FormData ? {} : { 'Content-Type': 'application/json' }),
      ...getAuthHeaders(),
      ...(init?.headers ?? {}),
    },
    ...init,
  });

  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const payload = await res.json();
      if (typeof payload?.detail === 'string') {
        detail = payload.detail;
      } else if (typeof payload?.error === 'string') {
        detail = payload.error;
      } else if (typeof payload?.message === 'string') {
        detail = payload.message;
      }
    } catch {
      try {
        const text = await res.text();
        if (text) detail = text.slice(0, 300);
      } catch {
        // Keep status fallback
      }
    }
    throw new Error(detail);
  }

  if (res.status === 204) {
    return {} as T;
  }
  return res.json() as Promise<T>;
}

export function getRawFileUrl(relPath: string, cacheBust?: string | number): string {
  const base = `/api/files/raw?path=${encodeURIComponent(relPath)}`;
  const path = cacheBust !== undefined ? `${base}&t=${encodeURIComponent(String(cacheBust))}` : base;
  return apiUrl(path, true);
}

export function getPreviewUrl(relPath: string, cacheBust?: string | number): string {
  const cleaned = relPath.replace(/^\/+/, '');
  const encoded = cleaned
    .split('/')
    .map((part) => encodeURIComponent(part))
    .join('/');
  const base = `/preview/${encoded}`;
  const path = cacheBust !== undefined ? `${base}?t=${encodeURIComponent(String(cacheBust))}` : base;
  return apiUrl(path, true);
}

export function isImagePath(path: string, mime?: string): boolean {
  if (mime && mime.startsWith('image/')) return true;
  return /\.(png|jpe?g|webp|gif|bmp|avif|svg)$/i.test(path);
}

export function isHtmlPath(path: string): boolean {
  return /\.html?$/i.test(path);
}

// Config
export function getConfig(): Promise<HarnessConfig> {
  return requestJson<HarnessConfig>('/api/config');
}

export function updateConfig(patch: Partial<HarnessConfig>): Promise<HarnessConfig> {
  return requestJson<HarnessConfig>('/api/config', {
    method: 'PUT',
    body: JSON.stringify(patch),
  });
}

// GPU / Compute
export async function getGpuStatus(): Promise<GpuStatus> {
  try {
    return await requestJson<GpuStatus>('/api/gpu/status');
  } catch (err) {
    return {
      connected: false,
      ok: false,
      gpu_name: 'Unavailable',
      vram_used_mb: 0,
      vram_total_mb: 0,
      gpu_util: 0,
      active_mode: 'idle',
      llm_model: '',
      image_model: '',
      llm_ready: false,
      image_ready: false,
      error: err instanceof Error ? err.message : 'Unable to reach harness backend',
    };
  }
}

export function setGpuMode(mode: 'llm' | 'image' | 'both'): Promise<GpuStatus> {
  return requestJson<GpuStatus>('/api/gpu/mode', {
    method: 'POST',
    body: JSON.stringify({ mode }),
  });
}

// Normalize backend stored messages cleanly into our UI shape
function normalizeMessages(raw: unknown): ChatMessage[] {
  if (!Array.isArray(raw)) return [];
  const out: ChatMessage[] = [];

  for (let i = 0; i < raw.length; i++) {
    const item = raw[i] as Record<string, unknown>;
    const role = String(item.role ?? 'assistant') as ChatMessage['role'];
    const id = String(item.id ?? `msg-${i}`);

    // If backend stores separate 'tool' role rows after an assistant message, attach result onto matching tool call
    if (role === 'tool' && out.length > 0) {
      const prev = out[out.length - 1];
      if (prev.role === 'assistant' && prev.tool_calls && prev.tool_calls.length > 0) {
        const callId = String(item.tool_call_id ?? item.call_id ?? '');
        const toolName = String(item.name ?? item.tool_name ?? '');
        let parsedResult: unknown = item.content ?? item.result ?? '';
        if (typeof parsedResult === 'string') {
          try {
            parsedResult = JSON.parse(parsedResult);
          } catch {
            // Leave string as-is
          }
        }
        const match =
          prev.tool_calls.find((tc) => callId && tc.id === callId) ??
          prev.tool_calls.find((tc) => toolName && tc.name === toolName && tc.result === undefined);
        if (match) {
          match.result = parsedResult;
          const okVal =
            typeof parsedResult === 'object' && parsedResult !== null && 'ok' in parsedResult
              ? Boolean((parsedResult as Record<string, unknown>).ok)
              : true;
          match.ok = okVal;
          match.status = okVal ? 'done' : 'error';
          continue;
        }
      }
    }

    const rawToolCalls = Array.isArray(item.tool_calls) ? item.tool_calls : [];
    const toolCalls: ToolCallItem[] = rawToolCalls.map((tc: unknown, idx: number) => {
      const rec = tc as Record<string, unknown>;
      const fn = (rec.function as Record<string, unknown> | undefined) ?? undefined;
      const name = String(rec.name ?? fn?.name ?? 'tool');
      let args: Record<string, unknown> | string = (rec.arguments ?? fn?.arguments ?? {}) as
        | Record<string, unknown>
        | string;
      if (typeof args === 'string') {
        try {
          args = JSON.parse(args) as Record<string, unknown>;
        } catch {
          // Keep raw string
        }
      }
      const hasResult = rec.result !== undefined && rec.result !== null;
      const okVal = rec.ok === undefined ? true : Boolean(rec.ok);
      return {
        id: String(rec.id ?? `tc-${i}-${idx}`),
        name,
        arguments: args,
        category: typeof rec.category === 'string' ? rec.category : undefined,
        source: typeof rec.source === 'string' ? rec.source : undefined,
        result: rec.result,
        ok: okVal,
        status: hasResult ? (okVal ? 'done' : 'error') : 'done',
      };
    });

    const rawImages = Array.isArray(item.images) ? item.images : [];
    const images: GeneratedImageItem[] = rawImages.map((img: unknown) => {
      const rec = img as Record<string, unknown>;
      const imgPath = String(rec.path ?? '');
      const imgUrl = resolveMediaUrl(String(rec.url ?? (imgPath ? getRawFileUrl(imgPath) : '')));
      return {
        id: typeof rec.id === 'string' ? rec.id : undefined,
        path: imgPath,
        url: imgUrl,
        filename: typeof rec.filename === 'string' ? rec.filename : undefined,
        prompt: typeof rec.prompt === 'string' ? rec.prompt : undefined,
        negative_prompt: typeof rec.negative_prompt === 'string' ? rec.negative_prompt : undefined,
        seed: typeof rec.seed === 'number' ? rec.seed : null,
        width: typeof rec.width === 'number' ? rec.width : undefined,
        height: typeof rec.height === 'number' ? rec.height : undefined,
        elapsed_s: typeof rec.elapsed_s === 'number' ? rec.elapsed_s : undefined,
        created_at: typeof rec.created_at === 'string' ? rec.created_at : undefined,
        source_path: typeof rec.source_path === 'string' ? rec.source_path : undefined,
        character_ids: Array.isArray(rec.character_ids) ? rec.character_ids.map(String) : undefined,
        character_names: Array.isArray(rec.character_names) ? rec.character_names.map(String) : undefined,
        reference_images: Array.isArray(rec.reference_images) ? rec.reference_images.map(String) : undefined,
        consistency_mode: typeof rec.consistency_mode === 'string' ? rec.consistency_mode : undefined,
        message_id: typeof rec.message_id === 'string' ? rec.message_id : undefined,
      };
    });

    const rawAttachments = Array.isArray(item.attachments) ? item.attachments : [];
    const attachments = rawAttachments.map((att: unknown) => {
      const rec = att as Record<string, unknown>;
      const attPath = String(rec.path ?? '');
      return {
        path: attPath,
        name: String(rec.name ?? attPath.split('/').pop() ?? attPath),
        mime_type: typeof rec.mime_type === 'string' ? rec.mime_type : undefined,
        preview_url: isImagePath(attPath, typeof rec.mime_type === 'string' ? rec.mime_type : undefined)
          ? getRawFileUrl(attPath)
          : undefined,
      };
    });

    out.push({
      id,
      role,
      content: typeof item.content === 'string' ? item.content : '',
      thinking: typeof item.thinking === 'string' ? item.thinking : undefined,
      attachments: attachments.length > 0 ? attachments : undefined,
      tool_calls: toolCalls.length > 0 ? toolCalls : undefined,
      images: images.length > 0 ? images : undefined,
      created_at: typeof item.created_at === 'string' ? item.created_at : undefined,
    });
  }

  return out;
}

// Sessions
export async function listSessions(kind?: 'harness' | 'rpg'): Promise<SessionSummary[]> {
  const path = kind ? `/api/sessions?kind=${encodeURIComponent(kind)}` : '/api/sessions';
  const data = await requestJson<{ sessions?: SessionSummary[] } | SessionSummary[]>(path);
  return Array.isArray(data) ? data : (data.sessions ?? []);
}

export async function createSession(title?: string, kind: 'harness' | 'rpg' = 'harness'): Promise<SessionSummary> {
  return requestJson<SessionSummary>('/api/sessions', {
    method: 'POST',
    body: JSON.stringify({ ...(title ? { title } : {}), kind }),
  });
}

export async function getSession(sessionId: string): Promise<SessionDetail> {
  const data = await requestJson<Record<string, unknown>>(`/api/sessions/${encodeURIComponent(sessionId)}`);
  return {
    id: String(data.id ?? sessionId),
    title: String(data.title ?? 'Untitled thread'),
    workspace_path: typeof data.workspace_path === 'string' ? data.workspace_path : undefined,
    kind: data.kind === 'rpg' ? 'rpg' : 'harness',
    created_at: String(data.created_at ?? ''),
    updated_at: String(data.updated_at ?? ''),
    messages: normalizeMessages(data.messages),
  };
}

export function renameSession(sessionId: string, title: string): Promise<SessionSummary> {
  return requestJson<SessionSummary>(`/api/sessions/${encodeURIComponent(sessionId)}`, {
    method: 'PATCH',
    body: JSON.stringify({ title }),
  });
}

export function pinSession(sessionId: string, pinned: boolean): Promise<SessionSummary> {
  return requestJson<SessionSummary>(`/api/sessions/${encodeURIComponent(sessionId)}`, {
    method: 'PATCH',
    body: JSON.stringify({ pinned }),
  });
}

export function deleteSession(sessionId: string): Promise<unknown> {
  return requestJson(`/api/sessions/${encodeURIComponent(sessionId)}`, {
    method: 'DELETE',
  });
}

export function approveToolCall(
  sessionId: string,
  approved: boolean,
  approvalId?: string,
  approveForSession = false,
): Promise<unknown> {
  return requestJson(`/api/sessions/${encodeURIComponent(sessionId)}/approve`, {
    method: 'POST',
    body: JSON.stringify({
      approved,
      ...(approvalId ? { approval_id: approvalId } : {}),
      ...(approveForSession ? { approve_for_session: true } : {}),
    }),
  });
}

export function stopSession(sessionId: string): Promise<unknown> {
  return requestJson(`/api/sessions/${encodeURIComponent(sessionId)}/stop`, {
    method: 'POST',
    body: JSON.stringify({}),
  });
}

// SSE streaming chat
export async function streamChat(
  sessionId: string,
  options: ChatStreamOptions,
  onEvent: (evt: SseEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(apiUrl(`/api/sessions/${encodeURIComponent(sessionId)}/chat`), {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
      ...getAuthHeaders(),
    },
    body: JSON.stringify(options),
    signal,
  });

  if (!res.ok) {
    let detail = `Chat request failed (${res.status})`;
    try {
      const payload = await res.json();
      if (typeof payload?.detail === 'string') detail = payload.detail;
      else if (typeof payload?.error === 'string') detail = payload.error;
    } catch {
      // Ignore parse error
    }
    throw new Error(detail);
  }

  if (!res.body) {
    throw new Error('Streaming response body unavailable');
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';

  const flushFrame = (frame: string) => {
    const lines = frame.split(/\r?\n/);
    let eventName = 'message';
    const dataLines: string[] = [];

    for (const line of lines) {
      if (!line || line.startsWith(':')) continue;
      if (line.startsWith('event:')) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trimStart());
      }
    }

    if (dataLines.length === 0) return;
    const rawData = dataLines.join('\n');
    let parsed: Record<string, unknown>;
    try {
      const obj = JSON.parse(rawData);
      parsed = typeof obj === 'object' && obj !== null ? (obj as Record<string, unknown>) : { value: obj };
    } catch {
      parsed = { text: rawData };
    }

    onEvent({ event: eventName, data: parsed });
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let sepIndex = buffer.search(/\r?\n\r?\n/);
    while (sepIndex !== -1) {
      const frame = buffer.slice(0, sepIndex);
      const match = buffer.slice(sepIndex).match(/^\r?\n\r?\n/);
      buffer = buffer.slice(sepIndex + (match ? match[0].length : 2));
      if (frame.trim()) {
        flushFrame(frame);
      }
      sepIndex = buffer.search(/\r?\n\r?\n/);
    }
  }

  if (buffer.trim()) {
    flushFrame(buffer);
  }
}

// Workspace & Files
function normalizeWorkspace(data: Record<string, unknown>): WorkspaceInfo {
  return {
    root: String(data.root ?? data.path ?? ''),
    name: typeof data.name === 'string' ? data.name : undefined,
    exists: typeof data.exists === 'boolean' ? data.exists : undefined,
    file_count: typeof data.file_count === 'number' ? data.file_count : undefined,
  };
}

export async function getWorkspace(): Promise<WorkspaceInfo> {
  const data = await requestJson<Record<string, unknown>>('/api/workspace');
  return normalizeWorkspace(data);
}

export async function selectWorkspace(path: string, createIfMissing = false): Promise<WorkspaceInfo> {
  const data = await requestJson<Record<string, unknown>>('/api/workspace/select', {
    method: 'POST',
    body: JSON.stringify({ path, create_if_missing: createIfMissing }),
  });
  return normalizeWorkspace(data);
}

function normalizeTreeNodes(raw: unknown): FileTreeNode[] {
  if (!Array.isArray(raw)) return [];
  return raw.map((item) => {
    const rec = item as Record<string, unknown>;
    const isDir = rec.type === 'directory' || rec.type === 'dir' || Boolean(rec.is_dir) || Array.isArray(rec.children);
    return {
      name: String(rec.name ?? ''),
      path: String(rec.path ?? rec.rel_path ?? rec.name ?? ''),
      type: isDir ? 'directory' : 'file',
      size: typeof rec.size === 'number' ? rec.size : undefined,
      modified_at: typeof rec.modified_at === 'string' ? rec.modified_at : undefined,
      mime_type: typeof rec.mime_type === 'string' ? rec.mime_type : undefined,
      children: isDir ? normalizeTreeNodes(rec.children) : undefined,
    };
  });
}

export async function getFileTree(): Promise<{ root: string; items: FileTreeNode[] }> {
  const data = await requestJson<Record<string, unknown>>('/api/files/tree');
  const rawItems = data.items ?? data.tree ?? data.children ?? [];
  return {
    root: String(data.root ?? ''),
    items: normalizeTreeNodes(rawItems),
  };
}

export async function getFileContent(relPath: string): Promise<{ path: string; content: string; size?: number }> {
  const data = await requestJson<Record<string, unknown>>(
    `/api/files/content?path=${encodeURIComponent(relPath)}`,
  );
  return {
    path: String(data.path ?? relPath),
    content: String(data.content ?? ''),
    size: typeof data.size === 'number' ? data.size : undefined,
  };
}

export function saveFileContent(relPath: string, content: string): Promise<unknown> {
  return requestJson('/api/files/content', {
    method: 'PUT',
    body: JSON.stringify({ path: relPath, content }),
  });
}

export async function uploadFiles(
  entries: Array<{ file: File; relativePath?: string }>,
  targetDir = '',
): Promise<{ uploaded: Array<{ path: string; name?: string; size?: number }> }> {
  const form = new FormData();
  const relPaths: string[] = [];
  for (const entry of entries) {
    form.append('files', entry.file, entry.file.name);
    relPaths.push(entry.relativePath || entry.file.name);
  }
  form.append('relative_paths', JSON.stringify(relPaths));
  if (targetDir) {
    form.append('target_dir', targetDir);
  }

  const res = await requestJson<Record<string, unknown>>('/api/files/upload', {
    method: 'POST',
    body: form,
  });

  const rawList = Array.isArray(res.uploaded)
    ? res.uploaded
    : Array.isArray(res.files)
      ? res.files
      : [];

  return {
    uploaded: rawList.map((item: unknown) => {
      if (typeof item === 'string') return { path: item };
      const rec = item as Record<string, unknown>;
      return {
        path: String(rec.path ?? rec.rel_path ?? ''),
        name: typeof rec.name === 'string' ? rec.name : undefined,
        size: typeof rec.size === 'number' ? rec.size : undefined,
      };
    }),
  };
}

export function deleteFile(relPath: string): Promise<unknown> {
  return requestJson(`/api/files?path=${encodeURIComponent(relPath)}`, {
    method: 'DELETE',
  });
}

// Images (Qwen-Image-2.1 Studio)
function normalizeImage(raw: unknown): GeneratedImageItem {
  const rec = raw as Record<string, unknown>;
  const path = String(rec.path ?? rec.rel_path ?? '');
  const url = resolveMediaUrl(String(rec.url ?? (path ? getRawFileUrl(path) : '')));
  return {
    id: rec.id !== undefined ? String(rec.id) : path || url,
    path,
    url,
    filename: typeof rec.filename === 'string' ? rec.filename : path.split('/').pop(),
    prompt: typeof rec.prompt === 'string' ? rec.prompt : undefined,
    negative_prompt: typeof rec.negative_prompt === 'string' ? rec.negative_prompt : undefined,
    seed: typeof rec.seed === 'number' ? rec.seed : null,
    width: typeof rec.width === 'number' ? rec.width : undefined,
    height: typeof rec.height === 'number' ? rec.height : undefined,
    elapsed_s: typeof rec.elapsed_s === 'number' ? rec.elapsed_s : undefined,
    created_at: typeof rec.created_at === 'string' ? rec.created_at : undefined,
  };
}

export async function listImages(): Promise<GeneratedImageItem[]> {
  const data = await requestJson<{ images?: unknown[] } | unknown[]>('/api/images');
  const list = Array.isArray(data) ? data : (data.images ?? []);
  return list.map(normalizeImage);
}

export interface GenerateImageParams {
  prompt: string;
  negative_prompt?: string;
  width: number;
  height: number;
  steps: number;
  guidance_scale: number;
  seed?: number | null;
  turbo: boolean;
}

export async function generateImage(params: GenerateImageParams): Promise<GeneratedImageItem> {
  const data = await requestJson<Record<string, unknown>>('/api/images/generate', {
    method: 'POST',
    body: JSON.stringify({
      prompt: params.prompt,
      negative_prompt: params.negative_prompt ?? '',
      width: params.width,
      height: params.height,
      steps: params.steps,
      guidance_scale: params.guidance_scale,
      seed: params.seed ?? null,
      turbo: params.turbo,
    }),
  });
  return normalizeImage(data.image ?? data);
}

export interface EditImageParams extends GenerateImageParams {
  image_path?: string;
  file?: File;
}

export async function editImage(params: EditImageParams): Promise<GeneratedImageItem> {
  if (params.file) {
    const form = new FormData();
    form.append('file', params.file);
    form.append('prompt', params.prompt);
    form.append('negative_prompt', params.negative_prompt ?? '');
    form.append('width', String(params.width));
    form.append('height', String(params.height));
    form.append('steps', String(params.steps));
    form.append('guidance_scale', String(params.guidance_scale));
    form.append('turbo', String(params.turbo));
    if (params.seed !== undefined && params.seed !== null) {
      form.append('seed', String(params.seed));
    }
    const data = await requestJson<Record<string, unknown>>('/api/images/edit', {
      method: 'POST',
      body: form,
    });
    return normalizeImage(data.image ?? data);
  }

  const data = await requestJson<Record<string, unknown>>('/api/images/edit', {
    method: 'POST',
    body: JSON.stringify({
      prompt: params.prompt,
      image_path: params.image_path,
      negative_prompt: params.negative_prompt ?? '',
      width: params.width,
      height: params.height,
      steps: params.steps,
      guidance_scale: params.guidance_scale,
      seed: params.seed ?? null,
      turbo: params.turbo,
    }),
  });
  return normalizeImage(data.image ?? data);
}

// Memory Vault
function normalizeMemory(raw: unknown): MemoryItem {
  const rec = raw as Record<string, unknown>;
  let tags: string[] = [];
  if (Array.isArray(rec.tags)) {
    tags = rec.tags.map((t) => String(t));
  } else if (typeof rec.tags === 'string') {
    try {
      const parsed = JSON.parse(rec.tags);
      if (Array.isArray(parsed)) tags = parsed.map((t) => String(t));
    } catch {
      tags = rec.tags
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);
    }
  }
  return {
    id: (rec.id as string | number) ?? '',
    content: String(rec.content ?? ''),
    category: String(rec.category ?? 'general'),
    tags,
    pinned: Boolean(rec.pinned),
    source: String(rec.source ?? 'user'),
    created_at: String(rec.created_at ?? ''),
    updated_at: String(rec.updated_at ?? ''),
  };
}

export async function listMemories(params?: {
  q?: string;
  category?: string;
  pinned_only?: boolean;
}): Promise<MemoryItem[]> {
  const query = new URLSearchParams();
  if (params?.q) query.set('q', params.q);
  if (params?.category && params.category !== 'all') query.set('category', params.category);
  if (params?.pinned_only) query.set('pinned_only', 'true');
  const qs = query.toString();
  const data = await requestJson<{ memories?: unknown[]; items?: unknown[] } | unknown[]>(
    `/api/memory${qs ? `?${qs}` : ''}`,
  );
  const list = Array.isArray(data) ? data : (data.memories ?? data.items ?? []);
  return list.map(normalizeMemory);
}

export async function createMemory(payload: {
  content: string;
  category: string;
  tags: string[];
  pinned: boolean;
  source?: string;
}): Promise<MemoryItem> {
  const data = await requestJson<Record<string, unknown>>('/api/memory', {
    method: 'POST',
    body: JSON.stringify({ ...payload, source: payload.source ?? 'user' }),
  });
  return normalizeMemory(data.memory ?? data);
}

export async function updateMemory(
  id: string | number,
  patch: Partial<{ content: string; category: string; tags: string[]; pinned: boolean }>,
): Promise<MemoryItem> {
  const data = await requestJson<Record<string, unknown>>(`/api/memory/${encodeURIComponent(String(id))}`, {
    method: 'PATCH',
    body: JSON.stringify(patch),
  });
  return normalizeMemory(data.memory ?? data);
}

export function deleteMemory(id: string | number): Promise<unknown> {
  return requestJson(`/api/memory/${encodeURIComponent(String(id))}`, {
    method: 'DELETE',
  });
}

// MCP & Tools
function normalizeMcpServer(raw: unknown): McpServerItem {
  const rec = raw as Record<string, unknown>;
  const cfg = (typeof rec.config === 'object' && rec.config !== null
    ? (rec.config as Record<string, unknown>)
    : rec);
  const status = typeof rec.status === 'string' ? rec.status : 'disconnected';
  return {
    name: String(rec.name ?? ''),
    transport: typeof rec.transport === 'string' ? rec.transport : cfg.url ? 'http' : 'stdio',
    command: typeof cfg.command === 'string' ? cfg.command : undefined,
    args: Array.isArray(cfg.args) ? cfg.args.map((a) => String(a)) : undefined,
    env: typeof cfg.env === 'object' && cfg.env !== null ? (cfg.env as Record<string, string>) : undefined,
    url: typeof cfg.url === 'string' ? cfg.url : undefined,
    headers:
      typeof cfg.headers === 'object' && cfg.headers !== null
        ? (cfg.headers as Record<string, string>)
        : undefined,
    enabled: rec.enabled !== undefined ? Boolean(rec.enabled) : Boolean(cfg.enabled ?? true),
    connected: Boolean(rec.connected) || status === 'connected',
    status,
    tool_count: typeof rec.tool_count === 'number' ? rec.tool_count : Array.isArray(rec.tools) ? rec.tools.length : 0,
    tools: Array.isArray(rec.tools) ? rec.tools.map((t) => String(t)) : [],
    error: typeof rec.error === 'string' ? rec.error : null,
  };
}

export async function listMcpServers(): Promise<McpServerItem[]> {
  const data = await requestJson<{ servers?: unknown[] } | unknown[]>('/api/mcp/servers');
  const list = Array.isArray(data) ? data : (data.servers ?? []);
  return list.map(normalizeMcpServer);
}

export async function addMcpServer(payload: {
  name: string;
  command?: string;
  args?: string[];
  env?: Record<string, string>;
  url?: string;
  headers?: Record<string, string>;
  enabled?: boolean;
}): Promise<McpServerItem> {
  const data = await requestJson<unknown>('/api/mcp/servers', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
  return normalizeMcpServer(data);
}

export async function updateMcpServer(
  name: string,
  payload: Partial<McpServerItem>,
): Promise<McpServerItem> {
  const data = await requestJson<unknown>(`/api/mcp/servers/${encodeURIComponent(name)}`, {
    method: 'PUT',
    body: JSON.stringify(payload),
  });
  return normalizeMcpServer(data);
}

export function deleteMcpServer(name: string): Promise<unknown> {
  return requestJson(`/api/mcp/servers/${encodeURIComponent(name)}`, {
    method: 'DELETE',
  });
}

export async function reconnectMcpServer(name: string): Promise<McpServerItem> {
  const data = await requestJson<unknown>(`/api/mcp/servers/${encodeURIComponent(name)}/reconnect`, {
    method: 'POST',
    body: JSON.stringify({}),
  });
  return normalizeMcpServer(data);
}

export function importAntigravityMcp(): Promise<Record<string, unknown>> {
  return requestJson<Record<string, unknown>>('/api/mcp/import-antigravity', {
    method: 'POST',
    body: JSON.stringify({}),
  });
}

export async function listTools(): Promise<ToolSpecItem[]> {
  const data = await requestJson<{ tools?: ToolSpecItem[] } | ToolSpecItem[]>('/api/tools');
  return Array.isArray(data) ? data : (data.tools ?? []);
}

export function updateToolPolicy(
  name: string,
  patch: { enabled?: boolean; require_approval?: boolean },
): Promise<ToolSpecItem> {
  return requestJson<ToolSpecItem>(`/api/tools/${encodeURIComponent(name)}`, {
    method: 'PATCH',
    body: JSON.stringify(patch),
  });
}

// Browser live state
export async function getBrowserState(): Promise<BrowserState> {
  try {
    const state = await requestJson<BrowserState>('/api/browser/state');
    return {
      ...state,
      screenshot_url: state.screenshot_url ? resolveMediaUrl(state.screenshot_url) : null,
    };
  } catch (err) {
    return {
      active: false,
      url: '',
      title: '',
      screenshot_url: null,
      error: err instanceof Error ? err.message : 'Browser state unavailable',
    };
  }
}

export function navigateBrowser(url: string): Promise<Record<string, unknown>> {
  return requestJson<Record<string, unknown>>('/api/browser/navigate', {
    method: 'POST',
    body: JSON.stringify({ url }),
  });
}

// Personas
export async function listPersonas(): Promise<Record<string, PersonaPreset>> {
  const data = await requestJson<{ personas: Record<string, PersonaPreset> }>('/api/personas');
  return data.personas ?? {};
}

// Session Plan, Fork, Truncate, Compact, Extract, Export
export function getSessionPlan(sessionId: string): Promise<SessionPlan> {
  return requestJson<SessionPlan>(`/api/sessions/${encodeURIComponent(sessionId)}/plan`);
}

export function forkSession(
  sessionId: string,
  upToMessageId?: string,
  title?: string,
): Promise<SessionDetail> {
  return requestJson<SessionDetail>(`/api/sessions/${encodeURIComponent(sessionId)}/fork`, {
    method: 'POST',
    body: JSON.stringify({ up_to_message_id: upToMessageId, title }),
  });
}

export function truncateMessagesFrom(
  sessionId: string,
  messageId: string,
  inclusive = true,
): Promise<{ ok: boolean; removed: number }> {
  return requestJson(
    `/api/sessions/${encodeURIComponent(sessionId)}/messages/${encodeURIComponent(messageId)}?inclusive=${inclusive}`,
    { method: 'DELETE' },
  );
}

export function compactSession(sessionId: string): Promise<Record<string, unknown>> {
  return requestJson(`/api/sessions/${encodeURIComponent(sessionId)}/compact`, {
    method: 'POST',
    body: JSON.stringify({}),
  });
}

export function extractSessionMemories(sessionId: string): Promise<{ ok: boolean; added: number; memories: MemoryItem[] }> {
  return requestJson(`/api/sessions/${encodeURIComponent(sessionId)}/extract-memories`, {
    method: 'POST',
    body: JSON.stringify({}),
  });
}

export function getSessionExportUrl(sessionId: string): string {
  return apiUrl(`/api/sessions/${encodeURIComponent(sessionId)}/export`, true);
}

// Checkpoints & Git Changes
export function getChangesOverview(sessionId?: string | null): Promise<ChangesOverview> {
  const qs = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : '';
  return requestJson<ChangesOverview>(`/api/changes${qs}`);
}

export function restoreCheckpoint(checkpointId: string): Promise<Record<string, unknown>> {
  return requestJson(`/api/checkpoints/${encodeURIComponent(checkpointId)}/restore`, {
    method: 'POST',
    body: JSON.stringify({}),
  });
}

export async function getWorkspaceGit(): Promise<GitSummary> {
  try {
    return await requestJson<GitSummary>('/api/workspace/git');
  } catch {
    return { is_git: false, branch: '', dirty_count: 0 };
  }
}

// Workspace rules, folders, search
export function getWorkspaceRules(): Promise<{ path: string; exists: boolean; content: string }> {
  return requestJson('/api/workspace/rules');
}

export function updateWorkspaceRules(content: string): Promise<{ path: string; exists: boolean; content: string }> {
  return requestJson('/api/workspace/rules', {
    method: 'PUT',
    body: JSON.stringify({ content }),
  });
}

export function createFolder(path: string): Promise<{ ok: boolean; path: string }> {
  return requestJson('/api/files/mkdir', {
    method: 'POST',
    body: JSON.stringify({ path }),
  });
}

export async function searchWorkspaceFiles(query: string): Promise<WorkspaceSearchMatch[]> {
  if (!query.trim()) return [];
  const data = await requestJson<{ matches: WorkspaceSearchMatch[] }>(
    `/api/files/search?q=${encodeURIComponent(query)}`,
  );
  return data.matches ?? [];
}

// Skills
export async function listSkills(): Promise<SkillInfo[]> {
  const data = await requestJson<{ skills: SkillInfo[] }>('/api/skills');
  return data.skills ?? [];
}

export function createSkill(payload: { name: string; description: string; content: string }): Promise<SkillInfo> {
  return requestJson('/api/skills', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function installSkillFromGit(url: string): Promise<{ ok: boolean; skills: SkillInfo[] }> {
  return requestJson('/api/skills/install-git', {
    method: 'POST',
    body: JSON.stringify({ url }),
  });
}

export function deleteSkill(name: string): Promise<{ ok: boolean }> {
  return requestJson(`/api/skills/${encodeURIComponent(name)}`, {
    method: 'DELETE',
  });
}

// Terminal
export function execTerminalCommand(command: string, cwd = '.'): Promise<TerminalExecResult> {
  return requestJson('/api/terminal/exec', {
    method: 'POST',
    body: JSON.stringify({ command, cwd }),
  });
}

export async function streamTerminalCommand(
  command: string,
  onEvent: (evt: SseEvent) => void,
  cwd = '.',
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(apiUrl('/api/terminal/stream'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
    body: JSON.stringify({ command, cwd }),
    signal,
  });
  if (!res.ok) {
    const text = await res.text().catch(() => res.statusText);
    throw new Error(text || `Terminal error ${res.status}`);
  }
  const reader = res.body?.getReader();
  if (!reader) return;
  const decoder = new TextDecoder();
  let buffer = '';
  let currentEvent = 'message';
  let dataLines: string[] = [];

  const flush = () => {
    if (dataLines.length === 0) return;
    const raw = dataLines.join('\n');
    dataLines = [];
    try {
      onEvent({ event: currentEvent, data: JSON.parse(raw) as Record<string, unknown> });
    } catch {
      onEvent({ event: currentEvent, data: { raw } });
    }
    currentEvent = 'message';
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split(/\r?\n/);
    buffer = lines.pop() ?? '';
    for (const line of lines) {
      if (line === '') {
        flush();
      } else if (line.startsWith('event:')) {
        currentEvent = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trimStart());
      }
    }
  }
  flush();
}

export function killTerminalRun(runId: string): Promise<{ ok: boolean; killed: boolean }> {
  return requestJson(`/api/terminal/kill/${encodeURIComponent(runId)}`, {
    method: 'POST',
    body: JSON.stringify({}),
  });
}

// Lifecycle Hooks
export async function listHooks(): Promise<HookItem[]> {
  const data = await requestJson<{ hooks?: HookItem[] }>('/api/hooks');
  return data.hooks ?? [];
}

export async function listHookTemplates(): Promise<HookItem[]> {
  const data = await requestJson<{ templates?: HookItem[] }>('/api/hooks/templates');
  return data.templates ?? [];
}

export function saveHooks(hooks: HookItem[]): Promise<{ ok: boolean; hooks: HookItem[] }> {
  return requestJson('/api/hooks', {
    method: 'PUT',
    body: JSON.stringify({ hooks }),
  });
}

// Saved Workflows
export async function listWorkflows(): Promise<WorkflowInfo[]> {
  const data = await requestJson<{ workflows?: WorkflowInfo[] }>('/api/workflows');
  return data.workflows ?? [];
}

export function createWorkflow(payload: {
  name: string;
  description: string;
  content: string;
  mode?: string;
}): Promise<WorkflowInfo> {
  return requestJson('/api/workflows', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function deleteWorkflow(name: string): Promise<{ ok: boolean }> {
  return requestJson(`/api/workflows/${encodeURIComponent(name)}`, {
    method: 'DELETE',
  });
}

// Scheduled Automations
export async function listAutomations(): Promise<AutomationItem[]> {
  const data = await requestJson<{ automations?: AutomationItem[] }>('/api/automations');
  return data.automations ?? [];
}

export function createAutomation(payload: {
  name: string;
  prompt: string;
  interval_minutes: number;
  harness_mode?: string;
  enabled?: boolean;
}): Promise<AutomationItem> {
  return requestJson('/api/automations', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function updateAutomation(
  id: string,
  patch: Partial<Pick<AutomationItem, 'name' | 'prompt' | 'interval_minutes' | 'harness_mode' | 'enabled'>>,
): Promise<AutomationItem> {
  return requestJson(`/api/automations/${encodeURIComponent(id)}`, {
    method: 'PATCH',
    body: JSON.stringify(patch),
  });
}

export function deleteAutomation(id: string): Promise<{ ok: boolean }> {
  return requestJson(`/api/automations/${encodeURIComponent(id)}`, {
    method: 'DELETE',
  });
}

export function runAutomationNow(id: string): Promise<{ ok: boolean; session_id?: string }> {
  return requestJson(`/api/automations/${encodeURIComponent(id)}/run`, {
    method: 'POST',
    body: JSON.stringify({}),
  });
}

export async function listAutomationRuns(id: string): Promise<AutomationRunItem[]> {
  const data = await requestJson<{ runs?: AutomationRunItem[] }>(`/api/automations/${encodeURIComponent(id)}/runs`);
  return data.runs ?? [];
}

export function getDiagnostics(): Promise<DiagnosticsInfo> {
  return requestJson('/api/diagnostics');
}

// Memory Export / Import & Image Prompt Enhance
export function exportMemories(): Promise<{ memories: MemoryItem[] }> {
  return requestJson('/api/memory/export');
}

export function importMemories(memories: unknown[]): Promise<{ ok: boolean; added: number }> {
  return requestJson('/api/memory/import', {
    method: 'POST',
    body: JSON.stringify({ memories }),
  });
}

export function enhanceImagePrompt(prompt: string, mode = 'generate'): Promise<{ ok: boolean; prompt: string }> {
  return requestJson('/api/images/enhance-prompt', {
    method: 'POST',
    body: JSON.stringify({ prompt, mode }),
  });
}

// ------------------------------------------------------------------
// RPG Story Mode ("???") API Client
// ------------------------------------------------------------------

function normalizeRpgEntry(raw: Record<string, unknown>): RpgCodexEntry {
  const refPath = String(raw.reference_image_path ?? '');
  const refUrl = refPath ? resolveMediaUrl(String(raw.reference_image_url || getRawFileUrl(refPath))) : '';
  return {
    id: String(raw.id ?? ''),
    session_id: String(raw.session_id ?? ''),
    category: (String(raw.category ?? 'character') as RpgCodexCategory),
    name: String(raw.name ?? ''),
    summary: String(raw.summary ?? ''),
    appearance: String(raw.appearance ?? ''),
    attributes: (raw.attributes && typeof raw.attributes === 'object' ? raw.attributes : {}) as Record<string, unknown>,
    reference_image_path: refPath,
    reference_image_url: refUrl,
    pinned: Boolean(raw.pinned),
    created_at: String(raw.created_at ?? ''),
    updated_at: String(raw.updated_at ?? ''),
  };
}

export async function streamRpgChat(
  sessionId: string,
  options: { message: string; enable_thinking?: boolean; temperature?: number; max_tokens?: number },
  onEvent: (evt: SseEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(apiUrl(`/api/rpg/sessions/${encodeURIComponent(sessionId)}/chat`), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream', ...getAuthHeaders() },
    body: JSON.stringify(options),
    signal,
  });

  if (!res.ok) {
    let detail = `RPG stream failed (${res.status})`;
    try {
      const payload = await res.json();
      if (typeof payload?.detail === 'string') detail = payload.detail;
      else if (typeof payload?.error === 'string') detail = payload.error;
    } catch {
      // keep status fallback
    }
    throw new Error(detail);
  }

  const reader = res.body?.getReader();
  if (!reader) throw new Error('Readable stream unavailable');

  const decoder = new TextDecoder();
  let buffer = '';

  const processBlock = (rawBlock: string) => {
    const block = rawBlock.trim();
    if (!block) return;
    let eventName = 'message';
    const dataLines: string[] = [];
    for (const rawLine of block.split('\n')) {
      const line = rawLine.trimEnd();
      if (!line || line.startsWith(':')) continue;
      if (line.startsWith('event:')) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trimStart());
      }
    }
    if (dataLines.length === 0) return;
    const rawData = dataLines.join('\n');
    if (rawData === '[DONE]') {
      onEvent({ event: 'done', data: {} });
      return;
    }
    try {
      const parsed = JSON.parse(rawData);
      if (parsed && typeof parsed === 'object') {
        onEvent({ event: eventName, data: parsed as Record<string, unknown> });
      }
    } catch {
      onEvent({ event: eventName, data: { text: rawData } });
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    buffer = buffer.replace(/\r\n/g, '\n');
    let boundaryIdx = buffer.indexOf('\n\n');
    while (boundaryIdx !== -1) {
      const block = buffer.slice(0, boundaryIdx);
      buffer = buffer.slice(boundaryIdx + 2);
      processBlock(block);
      boundaryIdx = buffer.indexOf('\n\n');
    }
  }
  if (buffer.trim()) processBlock(buffer);
}

export function stopRpgSession(sessionId: string): Promise<{ ok: boolean; stopped: boolean }> {
  return requestJson(`/api/rpg/sessions/${encodeURIComponent(sessionId)}/stop`, {
    method: 'POST',
  });
}

export function getRpgSettings(sessionId: string): Promise<RpgSessionSettings> {
  return requestJson(`/api/rpg/sessions/${encodeURIComponent(sessionId)}/settings`);
}

export function updateRpgSettings(
  sessionId: string,
  patch: Partial<Omit<RpgSessionSettings, 'session_id' | 'updated_at'>>,
): Promise<RpgSessionSettings> {
  return requestJson(`/api/rpg/sessions/${encodeURIComponent(sessionId)}/settings`, {
    method: 'PUT',
    body: JSON.stringify(patch),
  });
}

export async function listRpgCodex(
  sessionId?: string,
  category?: RpgCodexCategory,
  includeGlobal = true,
): Promise<RpgCodexEntry[]> {
  const qs = new URLSearchParams();
  if (sessionId !== undefined) qs.set('session_id', sessionId);
  if (category) qs.set('category', category);
  qs.set('include_global', includeGlobal ? 'true' : 'false');
  const data = await requestJson<{ entries?: Record<string, unknown>[] }>(`/api/rpg/codex?${qs.toString()}`);
  return (data.entries ?? []).map(normalizeRpgEntry);
}

export async function createRpgCodexEntry(payload: {
  session_id: string;
  category: RpgCodexCategory;
  name: string;
  summary?: string;
  appearance?: string;
  attributes?: Record<string, unknown>;
  reference_image_path?: string;
  pinned?: boolean;
}): Promise<RpgCodexEntry> {
  const data = await requestJson<Record<string, unknown>>('/api/rpg/codex', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
  return normalizeRpgEntry(data);
}

export async function updateRpgCodexEntry(
  entryId: string,
  patch: Partial<{
    category: RpgCodexCategory;
    name: string;
    summary: string;
    appearance: string;
    attributes: Record<string, unknown>;
    reference_image_path: string;
    pinned: boolean;
  }>,
): Promise<RpgCodexEntry> {
  const data = await requestJson<Record<string, unknown>>(`/api/rpg/codex/${encodeURIComponent(entryId)}`, {
    method: 'PATCH',
    body: JSON.stringify(patch),
  });
  return normalizeRpgEntry(data);
}

export function deleteRpgCodexEntry(entryId: string): Promise<{ ok: boolean }> {
  return requestJson(`/api/rpg/codex/${encodeURIComponent(entryId)}`, {
    method: 'DELETE',
  });
}

export async function generateRpgCharacterPortrait(
  entryId: string,
  opts?: { custom_prompt?: string; seed?: number | null; steps?: number; turbo?: boolean },
): Promise<{ entry: RpgCodexEntry; image: GeneratedImageItem }> {
  const data = await requestJson<{ entry: Record<string, unknown>; image: Record<string, unknown> }>(
    `/api/rpg/codex/${encodeURIComponent(entryId)}/portrait`,
    {
      method: 'POST',
      body: JSON.stringify(opts ?? {}),
    },
  );
  const imgPath = String(data.image?.path ?? '');
  return {
    entry: normalizeRpgEntry(data.entry),
    image: {
      id: typeof data.image?.id === 'string' ? data.image.id : undefined,
      path: imgPath,
      url: resolveMediaUrl(String(data.image?.url ?? (imgPath ? getRawFileUrl(imgPath) : ''))),
      prompt: typeof data.image?.prompt === 'string' ? data.image.prompt : undefined,
      seed: typeof data.image?.seed === 'number' ? data.image.seed : null,
      width: typeof data.image?.width === 'number' ? data.image.width : undefined,
      height: typeof data.image?.height === 'number' ? data.image.height : undefined,
    },
  };
}

export async function uploadRpgCharacterPortrait(entryId: string, file: File): Promise<RpgCodexEntry> {
  const form = new FormData();
  form.append('file', file);
  const data = await requestJson<{ entry: Record<string, unknown> }>(
    `/api/rpg/codex/${encodeURIComponent(entryId)}/portrait/upload`,
    { method: 'POST', body: form },
  );
  return normalizeRpgEntry(data.entry);
}

export async function promoteImageToCharacterPortrait(entryId: string, imagePath: string): Promise<RpgCodexEntry> {
  const data = await requestJson<{ entry: Record<string, unknown> }>(
    `/api/rpg/codex/${encodeURIComponent(entryId)}/portrait/upload`,
    {
      method: 'POST',
      body: JSON.stringify({ image_path: imagePath }),
    },
  );
  return normalizeRpgEntry(data.entry);
}

export async function extractRpgCodex(sessionId: string): Promise<{ ok: boolean; added_or_updated: number; entries: RpgCodexEntry[] }> {
  const data = await requestJson<{ ok: boolean; added_or_updated: number; entries?: Record<string, unknown>[] }>(
    `/api/rpg/sessions/${encodeURIComponent(sessionId)}/codex/extract`,
    { method: 'POST', body: JSON.stringify({}) },
  );
  return {
    ok: Boolean(data.ok),
    added_or_updated: Number(data.added_or_updated ?? 0),
    entries: (data.entries ?? []).map(normalizeRpgEntry),
  };
}

export async function illustrateRpgBubble(
  sessionId: string,
  messageId: string,
  opts?: RpgIllustrateOptions,
): Promise<{ image: GeneratedImageItem; message: ChatMessage | null }> {
  const data = await requestJson<{ image: Record<string, unknown>; message?: Record<string, unknown> | null }>(
    `/api/rpg/sessions/${encodeURIComponent(sessionId)}/messages/${encodeURIComponent(messageId)}/illustrate`,
    {
      method: 'POST',
      body: JSON.stringify(opts ?? {}),
    },
  );
  const rawImg = data.image ?? {};
  const imgPath = String(rawImg.path ?? '');
  const image: GeneratedImageItem = {
    id: typeof rawImg.id === 'string' ? rawImg.id : undefined,
    path: imgPath,
    url: resolveMediaUrl(String(rawImg.url ?? (imgPath ? getRawFileUrl(imgPath) : ''))),
    filename: typeof rawImg.filename === 'string' ? rawImg.filename : undefined,
    prompt: typeof rawImg.prompt === 'string' ? rawImg.prompt : undefined,
    negative_prompt: typeof rawImg.negative_prompt === 'string' ? rawImg.negative_prompt : undefined,
    seed: typeof rawImg.seed === 'number' ? rawImg.seed : null,
    width: typeof rawImg.width === 'number' ? rawImg.width : undefined,
    height: typeof rawImg.height === 'number' ? rawImg.height : undefined,
    elapsed_s: typeof rawImg.elapsed_s === 'number' ? rawImg.elapsed_s : undefined,
    created_at: typeof rawImg.created_at === 'string' ? rawImg.created_at : undefined,
    character_ids: Array.isArray(rawImg.character_ids) ? rawImg.character_ids.map(String) : undefined,
    character_names: Array.isArray(rawImg.character_names) ? rawImg.character_names.map(String) : undefined,
    reference_images: Array.isArray(rawImg.reference_images) ? rawImg.reference_images.map(String) : undefined,
    consistency_mode: typeof rawImg.consistency_mode === 'string' ? rawImg.consistency_mode : undefined,
    message_id: typeof rawImg.message_id === 'string' ? rawImg.message_id : messageId,
  };
  const msgList = data.message ? normalizeMessages([data.message]) : [];
  return { image, message: msgList[0] ?? null };
}

export async function deleteRpgBubbleImage(
  sessionId: string,
  messageId: string,
  imageId: string,
): Promise<ChatMessage | null> {
  const data = await requestJson<{ ok: boolean; message?: Record<string, unknown> }>(
    `/api/rpg/sessions/${encodeURIComponent(sessionId)}/messages/${encodeURIComponent(messageId)}/images/${encodeURIComponent(imageId)}`,
    { method: 'DELETE' },
  );
  const msgList = data.message ? normalizeMessages([data.message]) : [];
  return msgList[0] ?? null;
}
