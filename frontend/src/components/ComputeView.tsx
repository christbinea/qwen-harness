import { useEffect, useState } from 'react';
import {
  Activity,
  Check,
  Copy,
  Cpu,
  Eye,
  EyeOff,
  RefreshCw,
} from 'lucide-react';
import type { DiagnosticsInfo, GpuStatus, HarnessConfig, PersonaPreset, UiExperience } from '../types';
import {
  clearRemoteBackendConfig,
  getDiagnostics,
  getRemoteBackendConfig,
  isHostedStaticOrigin,
  listPersonas,
  setGpuMode,
  setRemoteBackendConfig,
  testBackendConnection,
  updateConfig,
} from '../api';

interface ComputeViewProps {
  config: HarnessConfig | null;
  gpuStatus: GpuStatus | null;
  onConfigUpdated: (cfg: HarnessConfig) => void;
  onRefreshGpu: () => Promise<GpuStatus>;
  uiExperience?: UiExperience;
  onUiExperienceChange?: (next: UiExperience) => void;
  onRemoteConnected?: () => Promise<void>;
}

export function ComputeView({
  config,
  gpuStatus,
  onConfigUpdated,
  onRefreshGpu,
  uiExperience = 'full',
  onUiExperienceChange,
  onRemoteConnected,
}: ComputeViewProps) {
  const savedRemote = getRemoteBackendConfig();
  const [remoteUrl, setRemoteUrl] = useState(savedRemote.url);
  const [remoteToken, setRemoteToken] = useState(savedRemote.token);
  const [showRemoteToken, setShowRemoteToken] = useState(false);
  const [testingRemote, setTestingRemote] = useState(false);
  const [remoteMsg, setRemoteMsg] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null);
  const hostedOnPages = isHostedStaticOrigin();
  const [baseUrl, setBaseUrl] = useState(config?.colab_base_url ?? '');
  const [apiKey, setApiKey] = useState(config?.colab_api_key ?? '');
  const [showKey, setShowKey] = useState(false);
  const [autoApproveShell, setAutoApproveShell] = useState(config?.auto_approve_shell ?? false);
  const [autoApproveBrowser, setAutoApproveBrowser] = useState(config?.auto_approve_browser ?? true);
  const [activePersona, setActivePersona] = useState(config?.active_persona ?? 'default');
  const [systemPrompt, setSystemPrompt] = useState(config?.default_system_prompt ?? '');
  const [personas, setPersonas] = useState<Record<string, PersonaPreset>>({});
  const [diagnostics, setDiagnostics] = useState<DiagnosticsInfo | null>(null);
  const [copiedDiag, setCopiedDiag] = useState(false);

  const [saving, setSaving] = useState(false);
  const [switchingMode, setSwitchingMode] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  const [feedback, setFeedback] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null);

  const refreshDiagnostics = () => {
    void getDiagnostics().then(setDiagnostics).catch(() => {});
  };

  useEffect(() => {
    void listPersonas().then(setPersonas).catch(() => {});
    refreshDiagnostics();
  }, []);

  useEffect(() => {
    const latest = getRemoteBackendConfig();
    if (!remoteUrl && latest.url) setRemoteUrl(latest.url);
    if (!remoteToken && latest.token) setRemoteToken(latest.token);
  }, [config, gpuStatus, remoteUrl, remoteToken]);

  useEffect(() => {
    if (!config) return;
    setBaseUrl(config.colab_base_url || '');
    setApiKey(config.colab_api_key || '');
    setAutoApproveShell(Boolean(config.auto_approve_shell));
    setAutoApproveBrowser(Boolean(config.auto_approve_browser));
    setActivePersona(config.active_persona || 'default');
    setSystemPrompt(config.default_system_prompt || '');
  }, [config]);

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setFeedback(null);
    try {
      const updated = await updateConfig({
        colab_base_url: baseUrl.trim().replace(/\/+$/, ''),
        colab_api_key: apiKey.trim(),
        auto_approve_shell: autoApproveShell,
        auto_approve_browser: autoApproveBrowser,
        active_persona: activePersona,
        default_system_prompt: systemPrompt,
      });
      onConfigUpdated(updated);
      const status = await onRefreshGpu();
      if (status.connected && status.ok) {
        setFeedback({
          kind: 'ok',
          text: `Connected to ${status.gpu_name} (${(status.vram_total_mb / 1024).toFixed(0)} GB VRAM).`,
        });
      } else {
        setFeedback({
          kind: 'err',
          text: status.error || 'Configuration saved, but the Colab GPU bridge did not respond.',
        });
      }
    } catch (err) {
      setFeedback({
        kind: 'err',
        text: err instanceof Error ? err.message : 'Unable to save configuration',
      });
    } finally {
      setSaving(false);
    }
  };

  const handleRefresh = async () => {
    setRefreshing(true);
    try {
      await onRefreshGpu();
    } finally {
      setRefreshing(false);
    }
  };

  const handleModeSwitch = async (mode: 'llm' | 'image' | '3d' | 'both') => {
    setSwitchingMode(mode);
    setFeedback(null);
    try {
      await setGpuMode(mode);
      await onRefreshGpu();
      setFeedback({ kind: 'ok', text: `GPU bridge switched to "${mode}" mode.` });
    } catch (err) {
      setFeedback({
        kind: 'err',
        text: err instanceof Error ? err.message : `Failed to switch GPU mode to ${mode}`,
      });
    } finally {
      setSwitchingMode(null);
    }
  };

  const connected = Boolean(gpuStatus?.connected && gpuStatus?.ok);
  const vramTotal = gpuStatus?.vram_total_mb || 0;
  const vramUsed = gpuStatus?.vram_used_mb || 0;
  const vramPct = vramTotal > 0 ? Math.min(100, Math.round((vramUsed / vramTotal) * 100)) : 0;

  return (
    <div className="flex flex-col flex-1 min-w-0 h-full overflow-hidden" style={{ backgroundColor: 'var(--bg)' }}>
      {/* Header */}
      <div
        className="h-11 px-5 flex items-center justify-between gap-3 shrink-0"
        style={{ borderBottom: '1px solid var(--line)' }}
      >
        <h1 className="text-[14.5px] font-medium m-0" style={{ color: 'var(--ink)' }}>
          Compute bridge
        </h1>
        <button
          type="button"
          disabled={refreshing}
          onClick={() => void handleRefresh()}
          className="btn-secondary !py-1 !px-2.5 !text-[12px]"
        >
          <RefreshCw size={12} />
          {refreshing ? 'Checking...' : 'Check bridge'}
        </button>
      </div>

      {/* Content */}
      <div className="flex-1 overflow-y-auto px-4 sm:px-5 py-5">
        <div className="max-w-[820px] mx-auto space-y-6">
          {/* Phone & Remote Harness Connection Card (GitHub Pages / Option B) */}
          <section
            aria-label="Phone and remote harness connection"
            className="p-4 sm:p-5 space-y-4"
            style={{
              backgroundColor: 'var(--surface)',
              border: '1px solid var(--line)',
              borderRadius: 'var(--r-md)',
            }}
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-[15px] font-medium m-0" style={{ color: 'var(--ink)' }}>
                  Phone &amp; remote harness link
                </h2>
                <p className="text-[12.5px] m-0 mt-0.5" style={{ color: 'var(--muted)' }}>
                  {hostedOnPages
                    ? 'You are on GitHub Pages. Connect to your Google Colab Cell 6 tunnel URL to use Qwen Harness from your laptop or phone.'
                    : 'Optional: connect this UI to a remote Colab Cell 6 harness backend, or leave blank to use your local PC.'}
                </p>
              </div>
              {onUiExperienceChange && (
                <div
                  className="inline-flex items-center p-0.5 gap-0.5"
                  style={{
                    backgroundColor: 'var(--bg)',
                    border: '1px solid var(--line)',
                    borderRadius: 'var(--r-sm)',
                  }}
                >
                  {(['simple', 'full'] as const).map((m) => (
                    <button
                      key={m}
                      type="button"
                      onClick={() => onUiExperienceChange(m)}
                      className="px-2.5 py-1 text-[12px] font-medium cursor-pointer"
                      style={{
                        backgroundColor: uiExperience === m ? 'var(--surface-raised)' : 'transparent',
                        color: uiExperience === m ? 'var(--action)' : 'var(--muted)',
                        borderRadius: '3px',
                      }}
                    >
                      {m === 'simple' ? 'Simple mode' : 'Full harness'}
                    </button>
                  ))}
                </div>
              )}
            </div>

            {hostedOnPages && !savedRemote.url && (
              <div
                className="p-3 text-[12.5px] space-y-1"
                style={{
                  backgroundColor: 'var(--bg)',
                  border: '1px solid var(--line)',
                  borderRadius: 'var(--r-sm)',
                  color: 'var(--ink-soft)',
                }}
              >
                <div className="font-medium" style={{ color: 'var(--ink)' }}>Quick setup (30 seconds):</div>
                <div>1. Run your Colab notebook through <strong>Cell 6</strong> (<strong>Runtime → Run all</strong>).</div>
                <div>2. Tap the printed <strong>1-Tap Link</strong> for Laptop (Full) or Phone (Simple), or paste URL &amp; token below.</div>
                <div>3. Use <strong>Simple</strong> for clean phone chat/images, or <strong>Full</strong> for files, terminal, and tools.</div>
              </div>
            )}

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div className="space-y-1">
                <label htmlFor="remote-harness-url" className="block text-[12px]" style={{ color: 'var(--muted)' }}>
                  Remote Harness URL (Colab Cell 6)
                </label>
                <input
                  id="remote-harness-url"
                  type="url"
                  value={remoteUrl}
                  onChange={(e) => setRemoteUrl(e.target.value)}
                  placeholder="https://xxxx.gradio.live"
                  className="field-input font-mono-code !text-[12.5px]"
                />
              </div>
              <div className="space-y-1">
                <label htmlFor="remote-harness-token" className="block text-[12px]" style={{ color: 'var(--muted)' }}>
                  Access token
                </label>
                <div className="flex items-center gap-1.5">
                  <input
                    id="remote-harness-token"
                    type={showRemoteToken ? 'text' : 'password'}
                    value={remoteToken}
                    onChange={(e) => setRemoteToken(e.target.value)}
                    placeholder="Paste token from Colab"
                    className="field-input font-mono-code !text-[12.5px]"
                  />
                  <button
                    type="button"
                    className="btn-icon shrink-0"
                    onClick={() => setShowRemoteToken((v) => !v)}
                    aria-label={showRemoteToken ? 'Hide access token' : 'Show access token'}
                  >
                    {showRemoteToken ? <EyeOff size={14} /> : <Eye size={14} />}
                  </button>
                </div>
              </div>
            </div>

            {remoteMsg && (
              <div
                className="p-2.5 text-[12.5px]"
                style={{
                  backgroundColor: remoteMsg.kind === 'ok' ? 'var(--status-ok-bg)' : 'var(--status-err-bg)',
                  color: remoteMsg.kind === 'ok' ? 'var(--status-ok)' : 'var(--status-err)',
                  borderRadius: 'var(--r-sm)',
                }}
              >
                {remoteMsg.text}
              </div>
            )}

            <div className="flex items-center justify-end gap-2 flex-wrap">
              {(savedRemote.url || remoteUrl) && (
                <button
                  type="button"
                  onClick={() => {
                    clearRemoteBackendConfig();
                    setRemoteUrl('');
                    setRemoteToken('');
                    setRemoteMsg({ kind: 'ok', text: 'Cleared remote link — using local origin.' });
                  }}
                  className="btn-secondary !py-1.5 !px-3 !text-[12px]"
                >
                  Disconnect
                </button>
              )}
              <button
                type="button"
                disabled={testingRemote || !remoteUrl.trim()}
                onClick={async () => {
                  setTestingRemote(true);
                  setRemoteMsg(null);
                  const res = await testBackendConnection(remoteUrl, remoteToken);
                  if (res.normalizedUrl !== remoteUrl) setRemoteUrl(res.normalizedUrl);
                  if (res.normalizedToken !== remoteToken) setRemoteToken(res.normalizedToken);
                  if (res.ok) {
                    setRemoteBackendConfig(res.normalizedUrl, res.normalizedToken);
                    setRemoteMsg({ kind: 'ok', text: `Connected to remote Qwen Harness (v${res.version || '0.1.0'}).` });
                    await onRemoteConnected?.();
                    refreshDiagnostics();
                  } else {
                    setRemoteMsg({ kind: 'err', text: res.error || 'Connection failed' });
                  }
                  setTestingRemote(false);
                }}
                className="btn-primary !py-1.5 !px-3 !text-[12px]"
              >
                {testingRemote ? 'Connecting...' : 'Connect & test'}
              </button>
            </div>
          </section>

          {/* Live GPU Telemetry Section */}
          <section
            aria-label="Live GPU telemetry"
            className="p-5 space-y-4"
            style={{
              backgroundColor: 'var(--surface)',
              border: '1px solid var(--line)',
              borderRadius: 'var(--r-md)',
            }}
          >
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2.5">
                <Cpu size={17} style={{ color: 'var(--ink-soft)' }} />
                <h2 className="text-[16px] font-medium m-0" style={{ color: 'var(--ink)' }}>
                  {connected ? gpuStatus?.gpu_name || 'Remote Colab GPU' : 'GPU bridge offline'}
                </h2>
              </div>
              <span
                className="inline-flex items-center gap-1.5 px-2.5 py-1 text-[12px] font-medium"
                style={{
                  backgroundColor: connected ? 'var(--status-ok-bg)' : 'var(--status-warn-bg)',
                  color: connected ? 'var(--status-ok)' : 'var(--status-warn)',
                  borderRadius: 'var(--r-sm)',
                }}
              >
                <span
                  className="w-2 h-2 rounded-full"
                  style={{ backgroundColor: connected ? 'var(--status-ok)' : 'var(--status-warn)' }}
                />
                {connected ? `Ready · ${gpuStatus?.active_mode ?? 'idle'}` : 'Disconnected'}
              </span>
            </div>

            {!connected ? (
              <div className="text-[13.5px] space-y-1.5" style={{ color: 'var(--muted)' }}>
                <p className="m-0">
                  {gpuStatus?.error
                    ? `Diagnostic: ${gpuStatus.error}`
                    : 'Run Qwen_Harness_Colab_GPU.ipynb on Google Colab, then paste the printed tunnel URL and bearer token below.'}
                </p>
              </div>
            ) : (
              <>
                {/* VRAM Progress Bar */}
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-[13px] tabular-nums">
                    <span style={{ color: 'var(--muted)' }}>VRAM usage</span>
                    <span className="font-mono-code" style={{ color: 'var(--ink)' }}>
                      {(vramUsed / 1024).toFixed(1)} GB / {(vramTotal / 1024).toFixed(1)} GB ({vramPct}%) · GPU {gpuStatus?.gpu_util ?? 0}%
                    </span>
                  </div>
                  <div
                    className="w-full h-2 overflow-hidden"
                    style={{
                      backgroundColor: 'var(--surface-inset)',
                      border: '1px solid var(--line)',
                      borderRadius: '2px',
                    }}
                  >
                    <div
                      className="h-full transition-all"
                      style={{
                        width: `${vramPct}%`,
                        backgroundColor: 'var(--action)',
                      }}
                    />
                  </div>
                </div>

                {/* Model Readiness Ledger */}
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 pt-1">
                  <div
                    className="p-3 space-y-1"
                    style={{
                      backgroundColor: 'var(--bg)',
                      border: '1px solid var(--line)',
                      borderRadius: 'var(--r-sm)',
                    }}
                  >
                    <div className="flex items-center justify-between text-[12.5px]">
                      <span style={{ color: 'var(--muted)' }}>Language model</span>
                      <span
                        className="font-mono-code text-[12px]"
                        style={{ color: gpuStatus?.llm_ready ? 'var(--status-ok)' : 'var(--muted)' }}
                      >
                        {gpuStatus?.llm_ready ? 'Loaded' : 'Standby'}
                      </span>
                    </div>
                    <div className="font-mono-code text-[13px] truncate" style={{ color: 'var(--ink)' }}>
                      {gpuStatus?.llm_model || 'Qwen4-35B-A3B-Uncensored'}
                    </div>
                    {typeof gpuStatus?.llm_ctx_size === 'number' && gpuStatus.llm_ctx_size >= 512 && (
                      <div className="font-mono-code text-[12px] tabular-nums" style={{ color: 'var(--muted)' }}>
                        Context window: {gpuStatus.llm_ctx_size.toLocaleString()} tokens
                      </div>
                    )}
                  </div>

                  <div
                    className="p-3 space-y-1"
                    style={{
                      backgroundColor: 'var(--bg)',
                      border: '1px solid var(--line)',
                      borderRadius: 'var(--r-sm)',
                    }}
                  >
                    <div className="flex items-center justify-between text-[12.5px]">
                      <span style={{ color: 'var(--muted)' }}>Image model</span>
                      <span
                        className="font-mono-code text-[12px]"
                        style={{ color: gpuStatus?.image_ready ? 'var(--status-ok)' : 'var(--muted)' }}
                      >
                        {gpuStatus?.image_ready ? 'Loaded' : 'Standby'}
                      </span>
                    </div>
                    <div className="font-mono-code text-[13px] truncate" style={{ color: 'var(--ink)' }}>
                      {gpuStatus?.image_model || 'Qwen-Image-2.1-Uncensored-Omni'}
                    </div>
                  </div>

                  <div
                    className="p-3 space-y-1"
                    style={{
                      backgroundColor: 'var(--bg)',
                      border: '1px solid var(--line)',
                      borderRadius: 'var(--r-sm)',
                    }}
                  >
                    <div className="flex items-center justify-between text-[12.5px]">
                      <span style={{ color: 'var(--muted)' }}>3D model</span>
                      <span
                        className="font-mono-code text-[12px]"
                        style={{ color: gpuStatus?.trellis_ready ? 'var(--status-ok)' : 'var(--muted)' }}
                      >
                        {gpuStatus?.trellis_ready
                          ? 'Loaded'
                          : gpuStatus?.trellis_installed
                            ? 'Standby'
                            : 'Cell 4'}
                      </span>
                    </div>
                    <div className="font-mono-code text-[13px] truncate" style={{ color: 'var(--ink)' }}>
                      {gpuStatus?.model_3d || 'microsoft/TRELLIS.2-4B'}
                    </div>
                    {gpuStatus?.trellis_ready && vramTotal > 0 && vramTotal < 38000 && (
                      <div className="font-mono-code text-[11.5px]" style={{ color: 'var(--muted)' }}>
                        Low-VRAM offload (loads onto GPU during generation)
                      </div>
                    )}
                  </div>
                </div>

                {/* Manual Mode Switcher */}
                <div
                  className="pt-3 flex flex-wrap items-center justify-between gap-3"
                  style={{ borderTop: '1px solid var(--line)' }}
                >
                  <div className="text-[12.5px]" style={{ color: 'var(--muted)' }}>
                    Active GPU allocation (24 GB L4 swaps automatically between LLM, Image, and 3D)
                  </div>
                  <div className="flex items-center gap-1.5">
                    {(
                      [
                        { id: 'llm', label: 'LLM' },
                        { id: 'image', label: 'Image' },
                        { id: '3d', label: '3D' },
                        { id: 'both', label: 'Both (48GB+)' },
                      ] as const
                    ).map((m) => {
                      const active = gpuStatus?.active_mode === m.id;
                      return (
                        <button
                          key={m.id}
                          type="button"
                          disabled={switchingMode !== null}
                          onClick={() => void handleModeSwitch(m.id)}
                          className={active ? 'btn-primary !py-1.5 !px-3 !text-[12.5px]' : 'btn-secondary !py-1.5 !px-3 !text-[12.5px]'}
                        >
                          {switchingMode === m.id ? 'Switching...' : m.label}
                        </button>
                      );
                    })}
                  </div>
                </div>
              </>
            )}
          </section>

          {/* Colab Connection & Approval Defaults Form */}
          <form
            onSubmit={(e) => void handleSave(e)}
            className="p-5 space-y-4"
            style={{
              backgroundColor: 'var(--surface)',
              border: '1px solid var(--line)',
              borderRadius: 'var(--r-md)',
            }}
          >
            <div>
              <h2 className="text-[16px] font-medium m-0" style={{ color: 'var(--ink)' }}>
                Colab GPU tunnel credentials
              </h2>
              <p className="text-[13px] m-0 mt-0.5" style={{ color: 'var(--muted)' }}>
                Stored locally in data/config.json. Requests are proxied server-side by the local FastAPI harness.
              </p>
            </div>

            <div className="space-y-1.5">
              <label htmlFor="compute-base-url" className="block text-[13px] font-medium" style={{ color: 'var(--ink)' }}>
                Colab tunnel URL
              </label>
              <input
                id="compute-base-url"
                type="url"
                value={baseUrl}
                onChange={(e) => setBaseUrl(e.target.value)}
                placeholder="https://example-tunnel.trycloudflare.com"
                className="field-input font-mono-code"
              />
            </div>

            <div className="space-y-1.5">
              <label htmlFor="compute-api-key" className="block text-[13px] font-medium" style={{ color: 'var(--ink)' }}>
                Bearer token
              </label>
              <div className="flex items-center gap-2">
                <input
                  id="compute-api-key"
                  type={showKey ? 'text' : 'password'}
                  value={apiKey}
                  onChange={(e) => setApiKey(e.target.value)}
                  placeholder="Paste bearer token printed by Colab cell"
                  className="field-input font-mono-code"
                  autoComplete="off"
                />
                <button
                  type="button"
                  className="btn-secondary !py-2 !px-2.5 shrink-0"
                  onClick={() => setShowKey((v) => !v)}
                  aria-label={showKey ? 'Hide bearer token' : 'Show bearer token'}
                >
                  {showKey ? <EyeOff size={15} /> : <Eye size={15} />}
                </button>
              </div>
            </div>

            <div className="pt-2 space-y-3" style={{ borderTop: '1px solid var(--line)' }}>
              <div className="flex items-center justify-between gap-4">
                <div>
                  <div className="text-[13.5px] font-medium" style={{ color: 'var(--ink)' }}>
                    Auto-approve shell commands
                  </div>
                  <div className="text-[12.5px]" style={{ color: 'var(--muted)' }}>
                    When disabled, run_command pauses for explicit approval in the Harness stream.
                  </div>
                </div>
                <button
                  type="button"
                  role="switch"
                  aria-checked={autoApproveShell}
                  aria-label="Toggle auto-approve shell commands"
                  onClick={() => setAutoApproveShell((v) => !v)}
                  className="m-switch"
                >
                  <span className="m-switch-knob" />
                </button>
              </div>

              <div className="flex items-center justify-between gap-4">
                <div>
                  <div className="text-[13.5px] font-medium" style={{ color: 'var(--ink)' }}>
                    Auto-approve browser actions
                  </div>
                  <div className="text-[12.5px]" style={{ color: 'var(--muted)' }}>
                    Allows Playwright navigation, clicks, and screenshots without pausing.
                  </div>
                </div>
                <button
                  type="button"
                  role="switch"
                  aria-checked={autoApproveBrowser}
                  aria-label="Toggle auto-approve browser actions"
                  onClick={() => setAutoApproveBrowser((v) => !v)}
                  className="m-switch"
                >
                  <span className="m-switch-knob" />
                </button>
              </div>
            </div>

            {/* Persona Presets & System Prompt */}
            <div className="pt-3 space-y-2.5" style={{ borderTop: '1px solid var(--line)' }}>
              <div className="text-[13.5px] font-medium" style={{ color: 'var(--ink)' }}>
                Agent persona & system prompt
              </div>
              {Object.keys(personas).length > 0 && (
                <div className="flex items-center gap-1.5 flex-wrap">
                  {Object.entries(personas).map(([key, preset]) => {
                    const active = activePersona === key;
                    return (
                      <button
                        key={key}
                        type="button"
                        onClick={() => {
                          setActivePersona(key);
                          setSystemPrompt(preset.system_prompt);
                        }}
                        title={preset.description}
                        className="px-2.5 py-1 text-[12px] font-medium cursor-pointer transition-colors"
                        style={{
                          backgroundColor: active ? 'var(--surface-raised)' : 'transparent',
                          border: `1px solid ${active ? 'var(--action)' : 'var(--line)'}`,
                          borderRadius: 'var(--r-sm)',
                          color: active ? 'var(--ink)' : 'var(--muted)',
                        }}
                      >
                        {preset.label}
                      </button>
                    );
                  })}
                </div>
              )}
              <textarea
                rows={4}
                value={systemPrompt}
                onChange={(e) => setSystemPrompt(e.target.value)}
                aria-label="Default system prompt"
                className="field-input !text-[12.5px] font-mono-code"
              />
            </div>

            {feedback && (
              <div
                className="p-3 text-[13px] flex items-center gap-2"
                style={{
                  backgroundColor: feedback.kind === 'ok' ? 'var(--status-ok-bg)' : 'var(--status-err-bg)',
                  border: `1px solid color-mix(in oklab, ${feedback.kind === 'ok' ? 'var(--status-ok)' : 'var(--status-err)'} 35%, transparent)`,
                  borderRadius: 'var(--r-sm)',
                  color: feedback.kind === 'ok' ? 'var(--status-ok)' : 'var(--status-err)',
                }}
              >
                {feedback.kind === 'ok' && <Check size={14} />}
                <span>{feedback.text}</span>
              </div>
            )}

            <div className="flex justify-end">
              <button type="submit" disabled={saving} className="btn-primary">
                {saving ? 'Saving & testing...' : 'Save & test connection'}
              </button>
            </div>
          </form>

          {/* System Diagnostics Card */}
          <section
            aria-label="System diagnostics"
            className="p-4 space-y-3"
            style={{
              backgroundColor: 'var(--surface)',
              border: '1px solid var(--line)',
              borderRadius: 'var(--r-md)',
            }}
          >
            <div className="flex items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <Activity size={15} style={{ color: 'var(--action)' }} />
                <h2 className="text-[14.5px] font-medium m-0" style={{ color: 'var(--ink)' }}>
                  System diagnostics
                </h2>
              </div>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={refreshDiagnostics}
                  className="btn-secondary !py-1 !px-2 !text-[11.5px]"
                >
                  <RefreshCw size={11} />
                  Refresh
                </button>
                {diagnostics && (
                  <button
                    type="button"
                    onClick={async () => {
                      await navigator.clipboard.writeText(JSON.stringify(diagnostics, null, 2)).catch(() => {});
                      setCopiedDiag(true);
                      setTimeout(() => setCopiedDiag(false), 1600);
                    }}
                    className="btn-secondary !py-1 !px-2 !text-[11.5px]"
                  >
                    {copiedDiag ? <Check size={11} /> : <Copy size={11} />}
                    {copiedDiag ? 'Copied' : 'Copy JSON'}
                  </button>
                )}
              </div>
            </div>

            {diagnostics ? (
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[12px]">
                {[
                  { label: 'Colab ping', value: diagnostics.colab_latency_ms !== null ? `${diagnostics.colab_latency_ms} ms` : 'offline' },
                  { label: 'DB size', value: `${(diagnostics.db_size_bytes / 1024).toFixed(1)} KB` },
                  { label: 'Threads / Msgs', value: `${diagnostics.counts.sessions} / ${diagnostics.counts.messages}` },
                  { label: 'Memories', value: String(diagnostics.counts.memories) },
                  { label: 'Checkpoints', value: String(diagnostics.counts.checkpoints) },
                  { label: 'Tools active', value: `${diagnostics.counts.enabled_tools}/${diagnostics.counts.tools}` },
                  { label: 'Skills / Workflows', value: `${diagnostics.counts.skills} / ${diagnostics.counts.workflows}` },
                  { label: 'Hooks / Autos', value: `${diagnostics.counts.hooks} / ${diagnostics.counts.automations}` },
                ].map((stat) => (
                  <div
                    key={stat.label}
                    className="p-2"
                    style={{
                      backgroundColor: 'var(--bg)',
                      border: '1px solid var(--line)',
                      borderRadius: 'var(--r-sm)',
                    }}
                  >
                    <div className="text-[11px]" style={{ color: 'var(--muted)' }}>
                      {stat.label}
                    </div>
                    <div className="font-mono-code text-[12.5px] font-medium tabular-nums mt-0.5" style={{ color: 'var(--ink)' }}>
                      {stat.value}
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <div className="text-[12.5px]" style={{ color: 'var(--muted)' }}>
                Loading diagnostics...
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}
