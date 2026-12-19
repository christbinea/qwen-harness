import { useEffect, useState } from 'react';
import {
  BookOpen,
  Download,
  FileText,
  Plug,
  Plus,
  RefreshCw,
  Save,
  Search,
  Trash2,
} from 'lucide-react';
import type { HarnessMode, HookItem, McpServerItem, SkillInfo, ToolSpecItem, WorkflowInfo } from '../types';
import {
  addMcpServer,
  createSkill,
  createWorkflow,
  deleteMcpServer,
  deleteSkill,
  deleteWorkflow,
  getWorkspaceRules,
  importAntigravityMcp,
  installSkillFromGit,
  listHookTemplates,
  listHooks,
  listMcpServers,
  listSkills,
  listTools,
  listWorkflows,
  reconnectMcpServer,
  saveHooks,
  updateMcpServer,
  updateToolPolicy,
  updateWorkspaceRules,
} from '../api';

export type McpSubTab = 'tools' | 'skills' | 'hooks';

interface McpToolsViewProps {
  initialTab?: McpSubTab;
  onSkillsChanged?: () => void;
  onWorkflowsChanged?: () => void;
  onRulesChanged?: () => void;
}

export function McpToolsView({ initialTab = 'tools', onSkillsChanged, onWorkflowsChanged, onRulesChanged }: McpToolsViewProps) {
  const [subTab, setSubTab] = useState<McpSubTab>(initialTab);
  const [servers, setServers] = useState<McpServerItem[]>([]);
  const [tools, setTools] = useState<ToolSpecItem[]>([]);
  const [skills, setSkills] = useState<SkillInfo[]>([]);
  const [hooks, setHooks] = useState<HookItem[]>([]);
  const [hookTemplates, setHookTemplates] = useState<HookItem[]>([]);
  const [newHookName, setNewHookName] = useState('');
  const [newHookEvent, setNewHookEvent] = useState<'PreToolUse' | 'PostToolUse' | 'Stop'>('PreToolUse');
  const [newHookMatcher, setNewHookMatcher] = useState('*');
  const [newHookCmd, setNewHookCmd] = useState('');
  const [rulesPath, setRulesPath] = useState('AGENTS.md');
  const [rulesContent, setRulesContent] = useState('');
  const [savedRulesContent, setSavedRulesContent] = useState('');
  const [savingRules, setSavingRules] = useState(false);

  // Skill creation / git install
  const [showAddSkill, setShowAddSkill] = useState(false);
  const [skillName, setSkillName] = useState('');
  const [skillDesc, setSkillDesc] = useState('');
  const [skillBody, setSkillBody] = useState('');
  const [gitUrl, setGitUrl] = useState('');
  const [installingGit, setInstallingGit] = useState(false);

  // Workflows state
  const [workflows, setWorkflows] = useState<WorkflowInfo[]>([]);
  const [showAddWf, setShowAddWf] = useState(false);
  const [wfName, setWfName] = useState('');
  const [wfDesc, setWfDesc] = useState('');
  const [wfMode, setWfMode] = useState<HarnessMode>('agent');
  const [wfContent, setWfContent] = useState('');

  const persistHooks = async (next: HookItem[], msg?: string) => {
    setError(null);
    try {
      const res = await saveHooks(next);
      setHooks(res.hooks);
      if (msg) setNotice(msg);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to save hooks');
    }
  };
  useEffect(() => {
    setSubTab(initialTab);
  }, [initialTab]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const [importing, setImporting] = useState(false);
  const [reconnectingName, setReconnectingName] = useState<string | null>(null);

  // Add MCP Server form
  const [showAddForm, setShowAddForm] = useState(false);
  const [transport, setTransport] = useState<'stdio' | 'http'>('stdio');
  const [serverName, setServerName] = useState('');
  const [command, setCommand] = useState('');
  const [argsText, setArgsText] = useState('');
  const [envText, setEnvText] = useState('');
  const [httpUrl, setHttpUrl] = useState('');
  const [headersText, setHeadersText] = useState('');
  const [addingServer, setAddingServer] = useState(false);

  // Tool filters
  const [toolSearch, setToolSearch] = useState('');
  const [toolCategory, setToolCategory] = useState('all');

  const refreshAll = async () => {
    setLoading(true);
    setError(null);
    try {
      const [srvList, toolList, skillList, wfList, rulesRes, hookList, tplList] = await Promise.all([
        listMcpServers(),
        listTools(),
        listSkills().catch(() => [] as SkillInfo[]),
        listWorkflows().catch(() => [] as WorkflowInfo[]),
        getWorkspaceRules().catch(() => ({ path: 'AGENTS.md', content: '', exists: false })),
        listHooks().catch(() => [] as HookItem[]),
        listHookTemplates().catch(() => [] as HookItem[]),
      ]);
      setServers(srvList);
      setTools(toolList);
      setSkills(skillList);
      setWorkflows(wfList);
      setRulesPath(rulesRes.path || 'AGENTS.md');
      setRulesContent(rulesRes.content || '');
      setSavedRulesContent(rulesRes.content || '');
      setHooks(hookList);
      setHookTemplates(tplList);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load MCP servers and tools');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void refreshAll();
  }, []);

  const handleImportAntigravity = async () => {
    setImporting(true);
    setError(null);
    setNotice(null);
    try {
      const res = await importAntigravityMcp();
      const imported = Array.isArray(res.imported)
        ? res.imported.length
        : typeof res.imported_count === 'number'
          ? res.imported_count
          : null;
      setNotice(
        imported !== null
          ? `Imported ${imported} MCP ${imported === 1 ? 'server' : 'servers'} from Antigravity config.`
          : 'Completed Antigravity MCP import.',
      );
      await refreshAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Antigravity MCP import failed');
    } finally {
      setImporting(false);
    }
  };

  const parseKeyValueLines = (text: string): Record<string, string> => {
    const out: Record<string, string> = {};
    for (const rawLine of text.split('\n')) {
      const line = rawLine.trim();
      if (!line) continue;
      const idx = line.indexOf('=');
      if (idx > 0) {
        out[line.slice(0, idx).trim()] = line.slice(idx + 1).trim();
      }
    }
    return out;
  };

  const handleAddServer = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleanName = serverName.trim();
    if (!cleanName) return;

    setAddingServer(true);
    setError(null);
    setNotice(null);
    try {
      if (transport === 'stdio') {
        const args = argsText
          .split(/\r?\n/)
          .map((s) => s.trim())
          .filter(Boolean);
        const env = parseKeyValueLines(envText);
        await addMcpServer({
          name: cleanName,
          command: command.trim(),
          args,
          env: Object.keys(env).length > 0 ? env : undefined,
          enabled: true,
        });
      } else {
        const headers = parseKeyValueLines(headersText);
        await addMcpServer({
          name: cleanName,
          url: httpUrl.trim(),
          headers: Object.keys(headers).length > 0 ? headers : undefined,
          enabled: true,
        });
      }

      setServerName('');
      setCommand('');
      setArgsText('');
      setEnvText('');
      setHttpUrl('');
      setHeadersText('');
      setShowAddForm(false);
      setNotice(`Added MCP server "${cleanName}".`);
      await refreshAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to add MCP server');
    } finally {
      setAddingServer(false);
    }
  };

  const handleReconnect = async (name: string) => {
    setReconnectingName(name);
    setError(null);
    try {
      await reconnectMcpServer(name);
      await refreshAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : `Failed to reconnect ${name}`);
    } finally {
      setReconnectingName(null);
    }
  };

  const handleToggleServerEnabled = async (srv: McpServerItem) => {
    setError(null);
    try {
      await updateMcpServer(srv.name, { enabled: !srv.enabled });
      await refreshAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : `Failed to toggle ${srv.name}`);
    }
  };

  const handleDeleteServer = async (name: string) => {
    setError(null);
    try {
      await deleteMcpServer(name);
      await refreshAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : `Failed to remove ${name}`);
    }
  };

  const handleToggleTool = async (
    tool: ToolSpecItem,
    field: 'enabled' | 'require_approval',
  ) => {
    const nextVal = !tool[field];
    // Optimistic update
    setTools((prev) =>
      prev.map((t) => (t.name === tool.name ? { ...t, [field]: nextVal } : t)),
    );
    try {
      await updateToolPolicy(tool.name, { [field]: nextVal });
    } catch (err) {
      // Revert on failure
      setTools((prev) =>
        prev.map((t) => (t.name === tool.name ? { ...t, [field]: tool[field] } : t)),
      );
      setError(err instanceof Error ? err.message : `Unable to update ${tool.name}`);
    }
  };

  const categories = ['all', ...Array.from(new Set(tools.map((t) => t.category))).sort()];
  const filteredTools = tools.filter((t) => {
    if (toolCategory !== 'all' && t.category !== toolCategory) return false;
    if (toolSearch.trim()) {
      const q = toolSearch.toLowerCase();
      return (
        t.name.toLowerCase().includes(q) ||
        t.description.toLowerCase().includes(q) ||
        t.source.toLowerCase().includes(q)
      );
    }
    return true;
  });

  return (
    <div className="flex flex-col flex-1 min-w-0 h-full overflow-hidden" style={{ backgroundColor: 'var(--bg)' }}>
      {/* Header */}
      <div
        className="h-11 px-5 flex items-center justify-between gap-3 shrink-0"
        style={{ borderBottom: '1px solid var(--line)' }}
      >
        <div className="flex items-center gap-3 min-w-0">
          <h1 className="text-[14.5px] font-medium m-0 shrink-0" style={{ color: 'var(--ink)' }}>
            MCP &amp; tools
          </h1>
          <div
            role="tablist"
            aria-label="MCP and customization sections"
            className="inline-flex items-center p-0.5 gap-0.5"
            style={{
              backgroundColor: 'var(--surface)',
              border: '1px solid var(--line)',
              borderRadius: 'var(--r-sm)',
            }}
          >
            {(
              [
                { id: 'tools', label: `MCP & Tools (${tools.filter((t) => t.enabled).length})` },
                { id: 'skills', label: `Skills & Workflows (${skills.length})` },
                { id: 'hooks', label: `Hooks & Rules (${hooks.filter((h) => h.enabled).length})` },
              ] as const
            ).map((t) => {
              const active = subTab === t.id;
              return (
                <button
                  key={t.id}
                  role="tab"
                  type="button"
                  aria-selected={active}
                  onClick={() => setSubTab(t.id)}
                  className="px-2.5 py-1 text-[12px] font-medium cursor-pointer transition-colors whitespace-nowrap"
                  style={{
                    backgroundColor: active ? 'var(--surface-raised)' : 'transparent',
                    color: active ? 'var(--ink)' : 'var(--muted)',
                    borderRadius: '3px',
                  }}
                >
                  {t.label}
                </button>
              );
            })}
          </div>
        </div>

        <button
          type="button"
          className="btn-icon"
          onClick={() => void refreshAll()}
          aria-label="Refresh MCP servers and tools"
          title="Refresh"
        >
          <RefreshCw size={14} />
        </button>
      </div>

      {/* Scrollable Body */}
      <div className="flex-1 overflow-y-auto px-5 py-5">
        <div className="max-w-[940px] mx-auto space-y-8">
          {error && (
            <div
              className="p-3 text-[13px]"
              style={{
                backgroundColor: 'var(--status-err-bg)',
                border: '1px solid color-mix(in oklab, var(--status-err) 35%, transparent)',
                borderRadius: 'var(--r-sm)',
                color: 'var(--status-err)',
              }}
            >
              {error}
            </div>
          )}

          {notice && (
            <div
              className="p-3 text-[13px]"
              style={{
                backgroundColor: 'var(--status-ok-bg)',
                border: '1px solid color-mix(in oklab, var(--status-ok) 35%, transparent)',
                borderRadius: 'var(--r-sm)',
                color: 'var(--status-ok)',
              }}
            >
              {notice}
            </div>
          )}

          {/* SECTION 1: MCP SERVERS */}
          {subTab === 'tools' && (
          <>
          <section aria-label="MCP servers" className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-[16px] font-medium m-0" style={{ color: 'var(--ink)' }}>
                  MCP servers
                </h2>
                <p className="text-[13px] m-0 mt-0.5" style={{ color: 'var(--muted)' }}>
                  Connect local stdio or remote Streamable HTTP Model Context Protocol servers.
                </p>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={importing}
                  onClick={() => void handleImportAntigravity()}
                  className="btn-secondary !py-1.5 !px-3 !text-[12.5px]"
                >
                  <Download size={13} />
                  {importing ? 'Importing...' : 'Import from Antigravity'}
                </button>
                <button
                  type="button"
                  onClick={() => setShowAddForm((v) => !v)}
                  className="btn-primary !py-1.5 !px-3 !text-[12.5px]"
                >
                  <Plus size={14} />
                  Add server
                </button>
              </div>
            </div>

            {/* Inline Add MCP Server Form */}
            {showAddForm && (
              <form
                onSubmit={(e) => void handleAddServer(e)}
                className="p-4 space-y-3.5"
                style={{
                  backgroundColor: 'var(--surface)',
                  border: '1px solid var(--line-strong)',
                  borderRadius: 'var(--r-md)',
                }}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-[13.5px] font-medium" style={{ color: 'var(--ink)' }}>
                    Register MCP server
                  </span>
                  <div
                    className="inline-flex p-0.5"
                    style={{
                      backgroundColor: 'var(--bg)',
                      border: '1px solid var(--line)',
                      borderRadius: 'var(--r-sm)',
                    }}
                  >
                    <button
                      type="button"
                      onClick={() => setTransport('stdio')}
                      className="px-2.5 py-1 text-[12px] font-medium cursor-pointer"
                      style={{
                        backgroundColor: transport === 'stdio' ? 'var(--surface-raised)' : 'transparent',
                        color: transport === 'stdio' ? 'var(--ink)' : 'var(--muted)',
                        borderRadius: '3px',
                      }}
                    >
                      Stdio command
                    </button>
                    <button
                      type="button"
                      onClick={() => setTransport('http')}
                      className="px-2.5 py-1 text-[12px] font-medium cursor-pointer"
                      style={{
                        backgroundColor: transport === 'http' ? 'var(--surface-raised)' : 'transparent',
                        color: transport === 'http' ? 'var(--ink)' : 'var(--muted)',
                        borderRadius: '3px',
                      }}
                    >
                      Streamable HTTP
                    </button>
                  </div>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div className="space-y-1">
                    <label htmlFor="mcp-name" className="block text-[12.5px]" style={{ color: 'var(--muted)' }}>
                      Server name
                    </label>
                    <input
                      id="mcp-name"
                      type="text"
                      value={serverName}
                      onChange={(e) => setServerName(e.target.value)}
                      placeholder="filesystem-ext"
                      className="field-input font-mono-code"
                      required
                    />
                  </div>

                  {transport === 'stdio' ? (
                    <div className="space-y-1">
                      <label htmlFor="mcp-command" className="block text-[12.5px]" style={{ color: 'var(--muted)' }}>
                        Executable command
                      </label>
                      <input
                        id="mcp-command"
                        type="text"
                        value={command}
                        onChange={(e) => setCommand(e.target.value)}
                        placeholder="npx or uvx or python"
                        className="field-input font-mono-code"
                        required
                      />
                    </div>
                  ) : (
                    <div className="space-y-1">
                      <label htmlFor="mcp-url" className="block text-[12.5px]" style={{ color: 'var(--muted)' }}>
                        Endpoint URL
                      </label>
                      <input
                        id="mcp-url"
                        type="url"
                        value={httpUrl}
                        onChange={(e) => setHttpUrl(e.target.value)}
                        placeholder="https://mcp.example/v1"
                        className="field-input font-mono-code"
                        required
                      />
                    </div>
                  )}
                </div>

                {transport === 'stdio' ? (
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <div className="space-y-1">
                      <label htmlFor="mcp-args" className="block text-[12.5px]" style={{ color: 'var(--muted)' }}>
                        Arguments (one per line)
                      </label>
                      <textarea
                        id="mcp-args"
                        rows={3}
                        value={argsText}
                        onChange={(e) => setArgsText(e.target.value)}
                        placeholder={'-y\n@modelcontextprotocol/server-everything'}
                        className="field-input font-mono-code !text-[12.5px]"
                      />
                    </div>
                    <div className="space-y-1">
                      <label htmlFor="mcp-env" className="block text-[12.5px]" style={{ color: 'var(--muted)' }}>
                        Environment variables (KEY=VALUE per line)
                      </label>
                      <textarea
                        id="mcp-env"
                        rows={3}
                        value={envText}
                        onChange={(e) => setEnvText(e.target.value)}
                        placeholder="API_TOKEN=..."
                        className="field-input font-mono-code !text-[12.5px]"
                      />
                    </div>
                  </div>
                ) : (
                  <div className="space-y-1">
                    <label htmlFor="mcp-headers" className="block text-[12.5px]" style={{ color: 'var(--muted)' }}>
                      Headers (Key=Value per line)
                    </label>
                    <textarea
                      id="mcp-headers"
                      rows={2}
                      value={headersText}
                      onChange={(e) => setHeadersText(e.target.value)}
                      placeholder="Authorization=Bearer ..."
                      className="field-input font-mono-code !text-[12.5px]"
                    />
                  </div>
                )}

                <div className="flex items-center justify-end gap-2">
                  <button
                    type="button"
                    className="btn-secondary"
                    onClick={() => setShowAddForm(false)}
                  >
                    Cancel
                  </button>
                  <button type="submit" disabled={addingServer} className="btn-primary">
                    {addingServer ? 'Connecting...' : 'Save & connect'}
                  </button>
                </div>
              </form>
            )}

            {/* MCP Server Ledger */}
            <div style={{ borderTop: '1px solid var(--line)' }}>
              {loading ? (
                <div className="py-6 text-[13px]" style={{ color: 'var(--muted)' }}>
                  Loading MCP servers...
                </div>
              ) : servers.length === 0 ? (
                <div className="py-6 text-[13.5px]" style={{ color: 'var(--muted)' }}>
                  No MCP servers registered yet. Add a stdio/HTTP server or import from Antigravity.
                </div>
              ) : (
                servers.map((srv) => {
                  const isConnected = srv.connected || srv.status === 'connected';
                  const toolCount = srv.tool_count ?? srv.tools?.length ?? 0;
                  const endpoint = srv.url || [srv.command, ...(srv.args ?? [])].filter(Boolean).join(' ');
                  return (
                    <div
                      key={srv.name}
                      className="py-3 flex flex-wrap items-center justify-between gap-3"
                      style={{ borderBottom: '1px solid var(--line)' }}
                    >
                      <div className="space-y-1 min-w-0 flex-1">
                        <div className="flex items-center gap-2.5 flex-wrap">
                          <span
                            className="w-2 h-2 rounded-full shrink-0"
                            style={{
                              backgroundColor: isConnected
                                ? 'var(--status-ok)'
                                : srv.error
                                  ? 'var(--status-err)'
                                  : 'var(--status-warn)',
                            }}
                          />
                          <Plug size={13} style={{ color: 'var(--muted)' }} />
                          <span className="font-mono-code text-[13.5px] font-medium" style={{ color: 'var(--ink)' }}>
                            {srv.name}
                          </span>
                          <span
                            className="text-[11.5px] font-mono-code px-1.5 py-0.5"
                            style={{
                              backgroundColor: 'var(--surface)',
                              border: '1px solid var(--line)',
                              borderRadius: '3px',
                              color: 'var(--muted)',
                            }}
                          >
                            {srv.transport || (srv.url ? 'http' : 'stdio')}
                          </span>
                          <span className="text-[12px] font-mono-code tabular-nums" style={{ color: 'var(--ink-soft)' }}>
                            {toolCount} {toolCount === 1 ? 'tool' : 'tools'}
                          </span>
                        </div>
                        {endpoint && (
                          <div className="text-[12px] font-mono-code truncate" style={{ color: 'var(--muted)' }}>
                            {endpoint}
                          </div>
                        )}
                        {srv.error && (
                          <div className="text-[12px]" style={{ color: 'var(--status-err)' }}>
                            {srv.error}
                          </div>
                        )}
                      </div>

                      <div className="flex items-center gap-2 shrink-0">
                        <button
                          type="button"
                          role="switch"
                          aria-checked={srv.enabled}
                          aria-label={`Enable MCP server ${srv.name}`}
                          onClick={() => void handleToggleServerEnabled(srv)}
                          className="m-switch"
                          title={srv.enabled ? 'Disable server' : 'Enable server'}
                        >
                          <span className="m-switch-knob" />
                        </button>
                        <button
                          type="button"
                          disabled={reconnectingName === srv.name}
                          onClick={() => void handleReconnect(srv.name)}
                          className="btn-secondary !py-1.5 !px-2.5 !text-[12px]"
                        >
                          <RefreshCw size={12} />
                          {reconnectingName === srv.name ? 'Reconnecting...' : 'Reconnect'}
                        </button>
                        <button
                          type="button"
                          className="btn-icon"
                          onClick={() => void handleDeleteServer(srv.name)}
                          aria-label={`Remove MCP server ${srv.name}`}
                          title="Remove server"
                        >
                          <Trash2 size={14} />
                        </button>
                      </div>
                    </div>
                  );
                })
              )}
            </div>
          </section>

          {/* SECTION 2: BUILT-IN & MCP TOOL POLICIES */}
          <section aria-label="Tool policies" className="space-y-3">
            <div className="flex flex-wrap items-end justify-between gap-3">
              <div>
                <h2 className="text-[16px] font-medium m-0" style={{ color: 'var(--ink)' }}>
                  Tool policies
                </h2>
                <p className="text-[13px] m-0 mt-0.5" style={{ color: 'var(--muted)' }}>
                  Enable or disable individual tools and require explicit approval before execution.
                </p>
              </div>

              <div className="relative w-full sm:w-[240px]">
                <Search
                  size={14}
                  className="absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none"
                  style={{ color: 'var(--muted)' }}
                />
                <input
                  type="search"
                  value={toolSearch}
                  onChange={(e) => setToolSearch(e.target.value)}
                  placeholder="Filter tools..."
                  aria-label="Filter tools"
                  className="field-input !pl-9 !py-1.5 !text-[13px]"
                />
              </div>
            </div>

            <div className="flex items-center gap-1.5 flex-wrap">
              {categories.map((cat) => {
                const active = toolCategory === cat;
                return (
                  <button
                    key={cat}
                    type="button"
                    onClick={() => setToolCategory(cat)}
                    className="px-2.5 py-1 text-[12px] font-medium cursor-pointer transition-colors"
                    style={{
                      backgroundColor: active ? 'var(--surface-raised)' : 'transparent',
                      border: `1px solid ${active ? 'var(--action)' : 'var(--line)'}`,
                      borderRadius: 'var(--r-sm)',
                      color: active ? 'var(--ink)' : 'var(--muted)',
                    }}
                  >
                    {cat === 'all' ? 'All' : cat}
                  </button>
                );
              })}
            </div>

            {/* Tool Registry Table */}
            <div className="overflow-x-auto" style={{ borderTop: '1px solid var(--line)' }}>
              <table className="w-full border-collapse text-left">
                <thead>
                  <tr style={{ borderBottom: '1px solid var(--line-strong)', color: 'var(--muted)' }}>
                    <th className="py-2.5 pr-3 text-[12.5px] font-medium">Tool</th>
                    <th className="py-2.5 px-3 text-[12.5px] font-medium">Category</th>
                    <th className="py-2.5 px-3 text-[12.5px] font-medium text-center">Enabled</th>
                    <th className="py-2.5 pl-3 text-[12.5px] font-medium text-center">Require approval</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredTools.map((tool) => (
                    <tr key={tool.name} style={{ borderBottom: '1px solid var(--line)' }}>
                      <td className="py-3 pr-3 align-top">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span className="font-mono-code text-[13px] font-medium" style={{ color: 'var(--ink)' }}>
                            {tool.name}
                          </span>
                          {tool.source !== 'builtin' && (
                            <span
                              className="font-mono-code text-[11px] px-1.5 py-0.5"
                              style={{
                                backgroundColor: 'var(--surface)',
                                border: '1px solid var(--line)',
                                borderRadius: '3px',
                                color: 'var(--muted)',
                              }}
                            >
                              {tool.source}
                            </span>
                          )}
                        </div>
                        <p className="text-[12.5px] m-0 mt-0.5 max-w-[480px]" style={{ color: 'var(--muted)' }}>
                          {tool.description}
                        </p>
                      </td>
                      <td className="py-3 px-3 align-top">
                        <span className="font-mono-code text-[12px]" style={{ color: 'var(--ink-soft)' }}>
                          {tool.category}
                        </span>
                      </td>
                      <td className="py-3 px-3 align-top text-center">
                        <button
                          type="button"
                          role="switch"
                          aria-checked={tool.enabled}
                          aria-label={`Enable ${tool.name}`}
                          onClick={() => void handleToggleTool(tool, 'enabled')}
                          className="m-switch"
                        >
                          <span className="m-switch-knob" />
                        </button>
                      </td>
                      <td className="py-3 pl-3 align-top text-center">
                        <button
                          type="button"
                          role="switch"
                          aria-checked={tool.require_approval}
                          aria-label={`Require approval for ${tool.name}`}
                          onClick={() => void handleToggleTool(tool, 'require_approval')}
                          className="m-switch"
                        >
                          <span className="m-switch-knob" />
                        </button>
                      </td>
                    </tr>
                  ))}
                  {!loading && filteredTools.length === 0 && (
                    <tr>
                      <td colSpan={4} className="py-6 text-[13px]" style={{ color: 'var(--muted)' }}>
                        No tools match your filter.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </section>
          </>
          )}

          {/* Skills Section */}
          {subTab === 'skills' && (
          <section className="space-y-4">
            <div className="flex items-center justify-between gap-3 flex-wrap pt-2">
              <div>
                <h2 className="text-[14px] font-medium m-0 flex items-center gap-2" style={{ color: 'var(--ink)' }}>
                  <BookOpen size={15} style={{ color: 'var(--accent)' }} />
                  Skills &amp; workspace rules
                </h2>
                <p className="text-[12.5px] m-0 mt-0.5" style={{ color: 'var(--muted)' }}>
                  Invoke skills via <span className="font-mono-code">/skill-name</span> in the Harness composer. Workspace rules from <span className="font-mono-code">{rulesPath}</span> are injected into every prompt.
                </p>
              </div>
              <button
                type="button"
                onClick={() => setShowAddSkill((v) => !v)}
                className="btn-secondary !py-1.5 !px-3 !text-[12.5px]"
              >
                <Plus size={14} />
                New skill
              </button>
            </div>

            {showAddSkill && (
              <div className="surface-card p-4 space-y-3">
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div>
                    <label className="block text-[11px] uppercase tracking-[0.04em] mb-1" style={{ color: 'var(--muted)' }}>
                      Skill name (slug)
                    </label>
                    <input
                      type="text"
                      value={skillName}
                      onChange={(e) => setSkillName(e.target.value)}
                      placeholder="api-reviewer"
                      className="input-base font-mono-code text-[12.5px]"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] uppercase tracking-[0.04em] mb-1" style={{ color: 'var(--muted)' }}>
                      Description
                    </label>
                    <input
                      type="text"
                      value={skillDesc}
                      onChange={(e) => setSkillDesc(e.target.value)}
                      placeholder="Review REST endpoints for validation and edge cases"
                      className="input-base text-[12.5px]"
                    />
                  </div>
                </div>
                <div>
                  <label className="block text-[11px] uppercase tracking-[0.04em] mb-1" style={{ color: 'var(--muted)' }}>
                    Instructions (SKILL.md body)
                  </label>
                  <textarea
                    value={skillBody}
                    onChange={(e) => setSkillBody(e.target.value)}
                    rows={4}
                    placeholder="Step-by-step instructions the agent should follow when this skill is invoked..."
                    className="input-base font-mono-code text-[12px]"
                  />
                </div>
                <div className="flex items-center justify-end gap-2">
                  <button
                    type="button"
                    onClick={() => setShowAddSkill(false)}
                    className="btn-secondary !py-1 !px-2.5 !text-[12px]"
                  >
                    Cancel
                  </button>
                  <button
                    type="button"
                    disabled={!skillName.trim()}
                    onClick={async () => {
                      setError(null);
                      try {
                        await createSkill({
                          name: skillName.trim(),
                          description: skillDesc.trim(),
                          content: skillBody.trim(),
                        });
                        setSkillName('');
                        setSkillDesc('');
                        setSkillBody('');
                        setShowAddSkill(false);
                        await refreshAll();
                        onSkillsChanged?.();
                      } catch (err) {
                        setError(err instanceof Error ? err.message : 'Failed to create skill');
                      }
                    }}
                    className="btn-primary !py-1 !px-3 !text-[12px]"
                  >
                    Create skill
                  </button>
                </div>
              </div>
            )}

            {/* Install skill from Git */}
            <div className="surface-card p-3 flex items-center gap-2 flex-wrap">
              <input
                type="text"
                value={gitUrl}
                onChange={(e) => setGitUrl(e.target.value)}
                placeholder="Install skill from Git URL (e.g. https://github.com/org/skill.git)"
                className="field-input flex-1 min-w-[240px] font-mono-code text-[12px]"
              />
              <button
                type="button"
                disabled={!gitUrl.trim() || installingGit}
                onClick={async () => {
                  setInstallingGit(true);
                  setError(null);
                  try {
                    const res = await installSkillFromGit(gitUrl.trim());
                    setNotice(`Installed ${res.skills.length} skill(s) from Git.`);
                    setGitUrl('');
                    await refreshAll();
                    onSkillsChanged?.();
                  } catch (err) {
                    setError(err instanceof Error ? err.message : 'Git install failed');
                  } finally {
                    setInstallingGit(false);
                  }
                }}
                className="btn-secondary !py-1.5 !px-3 !text-[12px] shrink-0"
              >
                <Download size={13} />
                {installingGit ? 'Installing…' : 'Install from Git'}
              </button>
            </div>

            {/* Installed skills list */}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              {skills.map((sk) => (
                <div key={`${sk.source}:${sk.name}`} className="surface-card px-3.5 py-2.5 flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="font-mono-code text-[12.5px] font-medium" style={{ color: 'var(--ink)' }}>
                        /{sk.name}
                      </span>
                      <span
                        className="text-[10.5px] font-mono-code px-1.5 py-0.5 rounded-[4px]"
                        style={{ backgroundColor: 'var(--bg-elevated)', color: 'var(--muted)' }}
                      >
                        {sk.source}
                      </span>
                    </div>
                    <p className="text-[12px] m-0 mt-1 line-clamp-2" style={{ color: 'var(--muted)' }}>
                      {sk.description || 'No description'}
                    </p>
                  </div>
                  {sk.source === 'workspace' && (
                    <button
                      type="button"
                      onClick={async () => {
                        try {
                          await deleteSkill(sk.name);
                          await refreshAll();
                          onSkillsChanged?.();
                        } catch (err) {
                          setError(err instanceof Error ? err.message : 'Delete failed');
                        }
                      }}
                      className="btn-icon !w-7 !h-7 shrink-0"
                      title="Delete workspace skill"
                    >
                      <Trash2 size={13} />
                    </button>
                  )}
                </div>
              ))}
              {!loading && skills.length === 0 && (
                <div className="text-[12.5px] py-3" style={{ color: 'var(--muted)' }}>
                  No skills discovered yet.
                </div>
              )}
            </div>

            {/* Saved Slash Workflows Section */}
            <div className="pt-4 space-y-3" style={{ borderTop: '1px solid var(--line)' }}>
              <div className="flex items-center justify-between gap-3 flex-wrap">
                <div>
                  <h3 className="text-[14px] font-medium m-0" style={{ color: 'var(--ink)' }}>
                    Saved slash workflows
                  </h3>
                  <p className="text-[12.5px] m-0 mt-0.5" style={{ color: 'var(--muted)' }}>
                    Invoke via <span className="font-mono-code">/workflow-name arg</span> in the Harness composer (supports <span className="font-mono-code">{'{{arg}}'}</span>).
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setShowAddWf((v) => !v)}
                  className="btn-secondary !py-1.5 !px-3 !text-[12px]"
                >
                  <Plus size={13} />
                  New workflow
                </button>
              </div>

              {showAddWf && (
                <div className="surface-card p-4 space-y-3">
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
                    <input
                      type="text"
                      value={wfName}
                      onChange={(e) => setWfName(e.target.value)}
                      placeholder="Slug (e.g. security-audit)"
                      className="field-input !text-[12.5px] font-mono-code"
                    />
                    <input
                      type="text"
                      value={wfDesc}
                      onChange={(e) => setWfDesc(e.target.value)}
                      placeholder="Short description"
                      className="field-input !text-[12.5px]"
                    />
                    <select
                      value={wfMode}
                      onChange={(e) => setWfMode(e.target.value as HarnessMode)}
                      className="field-input !text-[12.5px] font-mono-code"
                    >
                      <option value="agent">agent</option>
                      <option value="plan">plan</option>
                      <option value="ask">ask</option>
                    </select>
                  </div>
                  <textarea
                    rows={3}
                    value={wfContent}
                    onChange={(e) => setWfContent(e.target.value)}
                    placeholder="Prompt template (use {{arg}} for arguments)..."
                    className="field-input !text-[12px] font-mono-code"
                  />
                  <div className="flex items-center justify-end gap-2">
                    <button type="button" onClick={() => setShowAddWf(false)} className="btn-secondary !py-1 !px-2.5 !text-[12px]">
                      Cancel
                    </button>
                    <button
                      type="button"
                      disabled={!wfName.trim() || !wfContent.trim()}
                      onClick={async () => {
                        setError(null);
                        try {
                          await createWorkflow({
                            name: wfName.trim(),
                            description: wfDesc.trim(),
                            content: wfContent.trim(),
                            mode: wfMode,
                          });
                          setWfName('');
                          setWfDesc('');
                          setWfContent('');
                          setShowAddWf(false);
                          await refreshAll();
                          onWorkflowsChanged?.();
                        } catch (err) {
                          setError(err instanceof Error ? err.message : 'Failed to save workflow');
                        }
                      }}
                      className="btn-primary !py-1 !px-3 !text-[12px]"
                    >
                      Save workflow
                    </button>
                  </div>
                </div>
              )}

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                {workflows.map((wf) => (
                  <div key={`${wf.source}:${wf.name}`} className="surface-card px-3.5 py-2.5 flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex items-center gap-2 flex-wrap">
                        <span className="font-mono-code text-[12.5px] font-medium" style={{ color: 'var(--ink)' }}>
                          /{wf.name}
                        </span>
                        <span
                          className="text-[10.5px] font-mono-code px-1.5 py-0.5"
                          style={{
                            backgroundColor: 'var(--surface-inset)',
                            border: '1px solid var(--line)',
                            borderRadius: '3px',
                            color: 'var(--action)',
                          }}
                        >
                          {wf.mode}
                        </span>
                        <span className="text-[10.5px] font-mono-code" style={{ color: 'var(--muted)' }}>
                          {wf.source}
                        </span>
                      </div>
                      <p className="text-[12px] m-0 mt-1 line-clamp-2" style={{ color: 'var(--muted)' }}>
                        {wf.description}
                      </p>
                    </div>
                    {wf.editable && (
                      <button
                        type="button"
                        onClick={async () => {
                          try {
                            await deleteWorkflow(wf.name);
                            await refreshAll();
                            onWorkflowsChanged?.();
                          } catch (err) {
                            setError(err instanceof Error ? err.message : 'Delete failed');
                          }
                        }}
                        className="btn-icon !w-7 !h-7 shrink-0"
                        title="Delete workspace workflow"
                      >
                        <Trash2 size={13} />
                      </button>
                    )}
                  </div>
                ))}
              </div>
            </div>
          </section>
          )}

          {/* Lifecycle Hooks & AGENTS.md Rules Section */}
          {subTab === 'hooks' && (
          <section className="space-y-5">
            <div className="space-y-3">
              <div className="flex items-center justify-between gap-3 flex-wrap">
                <div>
                  <h2 className="text-[15px] font-medium m-0" style={{ color: 'var(--ink)' }}>
                    Lifecycle hooks
                  </h2>
                  <p className="text-[12.5px] m-0 mt-0.5" style={{ color: 'var(--muted)' }}>
                    Run shell commands on <span className="font-mono-code">PreToolUse</span> (exit non-zero to block), <span className="font-mono-code">PostToolUse</span>, or <span className="font-mono-code">Stop</span>. Stored in <span className="font-mono-code">.harness/hooks.json</span>.
                  </p>
                </div>
                {hookTemplates.length > 0 && (
                  <div className="flex items-center gap-1.5 flex-wrap">
                    {hookTemplates.map((tpl) => (
                      <button
                        key={tpl.id}
                        type="button"
                        onClick={() => {
                          const exists = hooks.some((h) => h.name === tpl.name && h.command === tpl.command);
                          if (exists) return;
                          void persistHooks(
                            [...hooks, { ...tpl, id: `hook-${Date.now().toString(36)}` }],
                            `Added hook template "${tpl.name}".`,
                          );
                        }}
                        className="btn-secondary !py-1 !px-2 !text-[11.5px]"
                      >
                        <Plus size={11} />
                        {tpl.name}
                      </button>
                    ))}
                  </div>
                )}
              </div>

              {/* Add Hook Form */}
              <div className="surface-card p-3.5 space-y-2.5">
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                  <input
                    type="text"
                    value={newHookName}
                    onChange={(e) => setNewHookName(e.target.value)}
                    placeholder="Hook name (e.g. Lint Python)"
                    className="field-input !py-1.5 !text-[12.5px]"
                  />
                  <select
                    value={newHookEvent}
                    onChange={(e) => setNewHookEvent(e.target.value as 'PreToolUse' | 'PostToolUse' | 'Stop')}
                    className="field-input !py-1.5 !text-[12.5px] font-mono-code"
                  >
                    <option value="PreToolUse">PreToolUse</option>
                    <option value="PostToolUse">PostToolUse</option>
                    <option value="Stop">Stop</option>
                  </select>
                  <input
                    type="text"
                    value={newHookMatcher}
                    onChange={(e) => setNewHookMatcher(e.target.value)}
                    placeholder="Tool matcher regex (or *)"
                    className="field-input !py-1.5 !text-[12.5px] font-mono-code"
                  />
                </div>
                <div className="flex items-center gap-2">
                  <input
                    type="text"
                    value={newHookCmd}
                    onChange={(e) => setNewHookCmd(e.target.value)}
                    placeholder="Shell command (receives HARNESS_TOOL_NAME, HARNESS_HOOK_PAYLOAD)"
                    className="field-input !py-1.5 !text-[12.5px] font-mono-code flex-1"
                  />
                  <button
                    type="button"
                    disabled={!newHookCmd.trim()}
                    onClick={() => {
                      const nextHook: HookItem = {
                        id: `hook-${Date.now().toString(36)}`,
                        name: newHookName.trim() || newHookCmd.trim().slice(0, 32),
                        event: newHookEvent,
                        matcher: newHookMatcher.trim() || '*',
                        command: newHookCmd.trim(),
                        enabled: true,
                        timeout: 15,
                      };
                      setNewHookName('');
                      setNewHookCmd('');
                      void persistHooks([...hooks, nextHook], `Added hook "${nextHook.name}".`);
                    }}
                    className="btn-primary !py-1.5 !px-3 !text-[12px]"
                  >
                    Add hook
                  </button>
                </div>
              </div>

              {/* Active Hooks List */}
              {hooks.length > 0 && (
                <div className="space-y-2">
                  {hooks.map((h) => (
                    <div
                      key={h.id}
                      className="surface-card px-3.5 py-2.5 flex items-center justify-between gap-3"
                    >
                      <div className="min-w-0 space-y-0.5">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span className="text-[13px] font-medium" style={{ color: 'var(--ink)' }}>
                            {h.name}
                          </span>
                          <span
                            className="font-mono-code text-[11px] px-1.5 py-0.5"
                            style={{
                              backgroundColor: 'var(--surface-inset)',
                              border: '1px solid var(--line)',
                              borderRadius: '3px',
                              color: 'var(--action)',
                            }}
                          >
                            {h.event}
                          </span>
                          <span className="font-mono-code text-[11.5px]" style={{ color: 'var(--muted)' }}>
                            /{h.matcher}/
                          </span>
                        </div>
                        <div className="font-mono-code text-[11.5px] truncate" style={{ color: 'var(--muted)' }}>
                          {h.command}
                        </div>
                      </div>
                      <div className="flex items-center gap-2 shrink-0">
                        <button
                          type="button"
                          role="switch"
                          aria-checked={h.enabled}
                          aria-label={`Enable hook ${h.name}`}
                          onClick={() =>
                            void persistHooks(
                              hooks.map((x) => (x.id === h.id ? { ...x, enabled: !x.enabled } : x)),
                            )
                          }
                          className="m-switch"
                        >
                          <span className="m-switch-knob" />
                        </button>
                        <button
                          type="button"
                          onClick={() =>
                            void persistHooks(
                              hooks.filter((x) => x.id !== h.id),
                              `Removed hook "${h.name}".`,
                            )
                          }
                          className="btn-icon !w-7 !h-7"
                          aria-label={`Delete hook ${h.name}`}
                        >
                          <Trash2 size={13} />
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* AGENTS.md / Workspace Rules Editor */}
            <div className="surface-card p-4 space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <FileText size={14} style={{ color: 'var(--accent)' }} />
                  <span className="font-mono-code text-[12.5px] font-medium" style={{ color: 'var(--ink)' }}>
                    {rulesPath}
                  </span>
                  {rulesContent !== savedRulesContent && (
                    <span className="text-[11px]" style={{ color: 'var(--status-warn)' }}>
                      unsaved
                    </span>
                  )}
                </div>
                <button
                  type="button"
                  disabled={savingRules || rulesContent === savedRulesContent}
                  onClick={async () => {
                    setSavingRules(true);
                    setError(null);
                    try {
                      const res = await updateWorkspaceRules(rulesContent);
                      setRulesPath(res.path);
                      setSavedRulesContent(res.content);
                      setNotice(`Saved workspace rules to ${res.path}`);
                      onRulesChanged?.();
                    } catch (err) {
                      setError(err instanceof Error ? err.message : 'Failed to save workspace rules');
                    } finally {
                      setSavingRules(false);
                    }
                  }}
                  className="btn-primary !py-1 !px-3 !text-[12px]"
                >
                  <Save size={12} />
                  {savingRules ? 'Saving…' : 'Save rules'}
                </button>
              </div>
              <textarea
                value={rulesContent}
                onChange={(e) => setRulesContent(e.target.value)}
                rows={6}
                placeholder="# Workspace Rules (AGENTS.md)&#10;- Coding conventions, test commands, architecture notes..."
                className="field-input font-mono-code text-[12px] leading-relaxed"
              />
            </div>
          </section>
          )}
        </div>
      </div>
    </div>
  );
}
