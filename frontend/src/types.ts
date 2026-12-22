export type WorkbenchMode = 'harness' | 'studio' | 'studio3d' | 'memory' | 'mcp' | 'automations' | 'compute';
export type TrellisPipelineType = '512' | '1024_cascade' | '1536_cascade';
export type InspectorTab = 'editor' | 'preview' | 'browser' | 'terminal' | 'changes';
export type StudioGrade = 'evening' | 'light';
export type HarnessMode = 'agent' | 'plan' | 'ask';
export type UiExperience = 'simple' | 'full';

export interface HarnessConfig {
  colab_base_url: string;
  colab_api_key: string;
  active_workspace_path: string;
  auto_approve_shell: boolean;
  auto_approve_browser: boolean;
  default_system_prompt: string;
  temperature: number;
  max_tokens: number;
  max_agent_steps?: number;
  enable_thinking: boolean;
  harness_mode?: HarnessMode;
  active_persona?: string;
}

export interface GpuStatus {
  connected: boolean;
  ok: boolean;
  gpu_name: string;
  vram_used_mb: number;
  vram_total_mb: number;
  gpu_util: number;
  active_mode: 'llm' | 'image' | '3d' | 'both' | 'idle' | string;
  llm_model: string;
  image_model: string;
  model_3d?: string;
  llm_ready: boolean;
  image_ready: boolean;
  trellis_ready?: boolean;
  trellis_installed?: boolean;
  llm_ctx_size?: number | null;
  error?: string | null;
}

export interface SessionSummary {
  id: string;
  title: string;
  workspace_path?: string;
  pinned?: boolean;
  created_at: string;
  updated_at: string;
  message_count?: number;
}

export interface MessageAttachment {
  path: string;
  name: string;
  mime_type?: string;
  is_dir?: boolean;
  preview_url?: string;
}

export interface ToolCallItem {
  id: string;
  name: string;
  arguments: Record<string, unknown> | string;
  category?: string;
  source?: string;
  status: 'running' | 'awaiting_approval' | 'done' | 'error' | 'denied';
  result?: unknown;
  ok?: boolean;
  duration_ms?: number;
}

export interface GeneratedImageItem {
  id?: string;
  path: string;
  url: string;
  filename?: string;
  prompt?: string;
  negative_prompt?: string;
  seed?: number | null;
  width?: number;
  height?: number;
  elapsed_s?: number;
  created_at?: string;
  source_path?: string;
}

export interface Generated3DModelItem {
  id: string;
  filename: string;
  path: string;
  url: string;
  source_path?: string | null;
  source_url?: string | null;
  model: string;
  pipeline_type: TrellisPipelineType | string;
  texture_size: number;
  decimation_target: number;
  remesh: boolean;
  seed?: number | null;
  vertices: number;
  faces: number;
  size_bytes: number;
  elapsed_s?: number | null;
  note?: string | null;
  created_at: string;
}

export interface Model3DGenerateOptions {
  image_path?: string;
  file?: File;
  pipeline_type?: TrellisPipelineType | 'auto';
  texture_size?: number;
  decimation_target?: number;
  remesh?: boolean;
  preprocess_image?: boolean;
  seed?: number | null;
  ss_guidance_strength?: number;
  ss_sampling_steps?: number;
  slat_guidance_strength?: number;
  slat_sampling_steps?: number;
}

export interface Model3DJobRecord {
  job_id: string;
  status: 'queued' | 'running' | 'done' | 'error' | string;
  stage: string;
  elapsed_s?: number;
  source_url?: string | null;
  model?: Generated3DModelItem | null;
  error?: string | null;
}

export interface MemoryEventItem {
  id?: string | number;
  action?: string;
  content: string;
  category?: string;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant' | 'system' | 'tool';
  content: string;
  thinking?: string;
  attachments?: MessageAttachment[];
  tool_calls?: ToolCallItem[];
  images?: GeneratedImageItem[];
  memories?: MemoryEventItem[];
  checkpoint_id?: string;
  meta?: {
    elapsed_s?: number;
    tokens_per_sec?: number;
    estimated_tokens?: number;
    ctx_size?: number;
    reason?: string;
    harness_mode?: string;
    compacted?: boolean;
  };
  created_at?: string;
  isStreaming?: boolean;
  statusText?: string;
  error?: string;
}

export interface SessionDetail extends SessionSummary {
  messages: ChatMessage[];
}

export interface PendingApproval {
  approval_id?: string;
  tool_call_id?: string;
  name: string;
  arguments: Record<string, unknown> | string;
  reason?: string;
}

export interface FileTreeNode {
  name: string;
  path: string;
  type: 'file' | 'directory';
  size?: number;
  modified_at?: string;
  mime_type?: string;
  children?: FileTreeNode[];
}

export interface WorkspaceInfo {
  root: string;
  name?: string;
  exists?: boolean;
  file_count?: number;
}

export interface MemoryItem {
  id: string | number;
  content: string;
  category: string;
  tags: string[];
  pinned: boolean;
  source: string;
  created_at: string;
  updated_at: string;
}

export interface McpServerItem {
  name: string;
  transport?: 'stdio' | 'http' | string;
  command?: string;
  args?: string[];
  env?: Record<string, string>;
  url?: string;
  headers?: Record<string, string>;
  enabled: boolean;
  connected?: boolean;
  status?: string;
  tool_count?: number;
  tools?: string[];
  error?: string | null;
}

export interface ToolSpecItem {
  name: string;
  description: string;
  category: string;
  source: string;
  enabled: boolean;
  require_approval: boolean;
  read_only?: boolean;
  parameters?: Record<string, unknown>;
}

export interface PlanStep {
  id: string;
  title: string;
  status: 'pending' | 'in_progress' | 'done' | 'skipped' | 'failed';
}

export interface SessionPlan {
  session_id: string;
  goal: string;
  steps: PlanStep[];
  updated_at?: string;
}

export interface CheckpointFileEntry {
  path: string;
  action: string;
  diff: string;
}

export interface CheckpointSummary {
  id: string;
  session_id: string;
  message_id: string;
  label: string;
  created_at: string;
  file_count: number;
  files: CheckpointFileEntry[];
}

export interface GitOverview {
  is_git: boolean;
  branch: string;
  dirty_files: string[];
  diff: string;
}

export interface ChangesOverview {
  checkpoints: CheckpointSummary[];
  git: GitOverview;
}

export interface GitSummary {
  is_git: boolean;
  branch: string;
  dirty_count: number;
}

export interface SkillInfo {
  name: string;
  description: string;
  path: string;
  source: 'workspace' | 'builtin' | 'external' | string;
  editable: boolean;
  content?: string;
}

export interface PersonaPreset {
  label: string;
  description: string;
  system_prompt: string;
}

export interface ContextUsage {
  estimated_tokens: number;
  ctx_size: number;
  percent: number;
}

export interface TerminalExecResult {
  ok: boolean;
  exit_code: number;
  stdout: string;
  stderr: string;
  timed_out?: boolean;
  truncated?: boolean;
  cwd?: string;
  error?: string;
}

export interface WorkspaceSearchMatch {
  path: string;
  line: number;
  text: string;
}

export interface BrowserState {
  active: boolean;
  url: string;
  title: string;
  screenshot_url: string | null;
  screenshot_path?: string | null;
  updated_at?: string | null;
  error?: string | null;
}

export interface ChatStreamOptions {
  message: string;
  attachments?: Array<{ path: string; name?: string; mime_type?: string }>;
  enable_thinking?: boolean;
  use_tools?: boolean;
  use_memory?: boolean;
  temperature?: number;
  max_tokens?: number;
  max_agent_steps?: number;
  harness_mode?: HarnessMode;
  active_skills?: string[];
}

export interface HookItem {
  id: string;
  name: string;
  event: 'PreToolUse' | 'PostToolUse' | 'Stop' | string;
  matcher: string;
  command: string;
  enabled: boolean;
  timeout: number;
}

export interface WorkflowInfo {
  name: string;
  description: string;
  mode: HarnessMode;
  content: string;
  source: 'workspace' | 'builtin' | string;
  editable: boolean;
}

export interface AutomationItem {
  id: string;
  name: string;
  prompt: string;
  interval_minutes: number;
  enabled: boolean;
  harness_mode: HarnessMode;
  last_run_at?: string | null;
  next_run_at?: string | null;
  last_status?: string;
  last_session_id?: string;
  created_at: string;
}

export interface AutomationRunItem {
  id: string;
  automation_id: string;
  session_id: string;
  status: string;
  summary: string;
  started_at: string;
  finished_at: string;
}

export interface DiagnosticsInfo {
  version: string;
  workspace_root: string;
  db_size_bytes: number;
  colab_latency_ms: number | null;
  llm_ctx_size: number | null;
  counts: {
    sessions: number;
    messages: number;
    memories: number;
    checkpoints: number;
    automations: number;
    tools: number;
    enabled_tools: number;
    skills: number;
    workflows: number;
    hooks: number;
  };
}

export interface SseEvent {
  event: string;
  data: Record<string, unknown>;
}
