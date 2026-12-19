import { useEffect, useState } from 'react';
import { Clock, ExternalLink, Play, Plus, RefreshCw, Trash2 } from 'lucide-react';
import type { AutomationItem, AutomationRunItem, HarnessMode } from '../types';
import {
  createAutomation,
  deleteAutomation,
  listAutomationRuns,
  listAutomations,
  runAutomationNow,
  updateAutomation,
} from '../api';
import { formatRelativeTime } from '../utils';

interface AutomationsViewProps {
  onOpenSession: (sessionId: string) => void;
  onNotify?: (msg: string) => void;
}

export function AutomationsView({ onOpenSession, onNotify }: AutomationsViewProps) {
  const [automations, setAutomations] = useState<AutomationItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [showAdd, setShowAdd] = useState(false);

  const [name, setName] = useState('');
  const [prompt, setPrompt] = useState('');
  const [intervalMinutes, setIntervalMinutes] = useState(60);
  const [harnessMode, setHarnessMode] = useState<HarnessMode>('agent');
  const [runningId, setRunningId] = useState<string | null>(null);
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [runsById, setRunsById] = useState<Record<string, AutomationRunItem[]>>({});

  const refresh = async () => {
    setLoading(true);
    setError(null);
    try {
      setAutomations(await listAutomations());
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load automations');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void refresh();
  }, []);

  const handleCreate = async () => {
    if (!name.trim() || !prompt.trim()) return;
    setError(null);
    try {
      await createAutomation({
        name: name.trim(),
        prompt: prompt.trim(),
        interval_minutes: intervalMinutes,
        harness_mode: harnessMode,
        enabled: true,
      });
      setName('');
      setPrompt('');
      setShowAdd(false);
      onNotify?.(`Scheduled automation "${name.trim()}"`);
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to create automation');
    }
  };

  const handleRunNow = async (item: AutomationItem) => {
    setRunningId(item.id);
    setError(null);
    try {
      const res = await runAutomationNow(item.id);
      onNotify?.(`Automation "${item.name}" finished`);
      await refresh();
      const runs = await listAutomationRuns(item.id);
      setRunsById((prev) => ({ ...prev, [item.id]: runs }));
      setExpandedId(item.id);
      if (!res.ok) {
        setError('Automation run completed with errors — inspect run log.');
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Automation run failed');
    } finally {
      setRunningId(null);
    }
  };

  const toggleHistory = async (id: string) => {
    if (expandedId === id) {
      setExpandedId(null);
      return;
    }
    setExpandedId(id);
    try {
      const runs = await listAutomationRuns(id);
      setRunsById((prev) => ({ ...prev, [id]: runs }));
    } catch {
      // Ignore
    }
  };

  return (
    <div className="flex flex-col flex-1 min-w-0 h-full overflow-hidden" style={{ backgroundColor: 'var(--bg)' }}>
      {/* Header */}
      <div
        className="h-11 px-5 flex items-center justify-between gap-3 shrink-0"
        style={{ borderBottom: '1px solid var(--line)' }}
      >
        <div className="flex items-center gap-3">
          <h1 className="text-[14.5px] font-medium m-0" style={{ color: 'var(--ink)' }}>
            Automations
          </h1>
          <span className="text-[12px] font-mono-code tabular-nums" style={{ color: 'var(--muted)' }}>
            {automations.filter((a) => a.enabled).length} active · {automations.length} total
          </span>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            className="btn-icon"
            onClick={() => void refresh()}
            aria-label="Refresh automations"
            title="Refresh"
          >
            <RefreshCw size={14} />
          </button>
          <button
            type="button"
            onClick={() => setShowAdd((v) => !v)}
            className="btn-primary !py-1.5 !px-3 !text-[12.5px] whitespace-nowrap shrink-0"
          >
            <Plus size={14} />
            New schedule
          </button>
        </div>
      </div>

      {/* Body */}
      <div className="flex-1 overflow-y-auto px-5 py-5">
        <div className="max-w-[880px] mx-auto space-y-5">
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

          {showAdd && (
            <div className="surface-card p-4 space-y-3">
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                <div className="sm:col-span-2">
                  <label className="block text-[11px] uppercase tracking-[0.04em] mb-1" style={{ color: 'var(--muted)' }}>
                    Schedule name
                  </label>
                  <input
                    type="text"
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    placeholder="Hourly workspace health check"
                    className="field-input !text-[13px]"
                  />
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label className="block text-[11px] uppercase tracking-[0.04em] mb-1" style={{ color: 'var(--muted)' }}>
                      Every (min)
                    </label>
                    <input
                      type="number"
                      min={1}
                      max={10080}
                      value={intervalMinutes}
                      onChange={(e) => setIntervalMinutes(Math.max(1, parseInt(e.target.value, 10) || 60))}
                      className="field-input !text-[13px] font-mono-code tabular-nums"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] uppercase tracking-[0.04em] mb-1" style={{ color: 'var(--muted)' }}>
                      Mode
                    </label>
                    <select
                      value={harnessMode}
                      onChange={(e) => setHarnessMode(e.target.value as HarnessMode)}
                      className="field-input !text-[12.5px] font-mono-code"
                    >
                      <option value="agent">agent</option>
                      <option value="plan">plan</option>
                      <option value="ask">ask</option>
                    </select>
                  </div>
                </div>
              </div>
              <div>
                <label className="block text-[11px] uppercase tracking-[0.04em] mb-1" style={{ color: 'var(--muted)' }}>
                  Prompt to run
                </label>
                <textarea
                  rows={3}
                  value={prompt}
                  onChange={(e) => setPrompt(e.target.value)}
                  placeholder="Run git_status, check tests, and summarize any issues..."
                  className="field-input !text-[13px]"
                />
              </div>
              <div className="flex items-center justify-end gap-2">
                <button type="button" onClick={() => setShowAdd(false)} className="btn-secondary !py-1 !px-2.5 !text-[12px]">
                  Cancel
                </button>
                <button
                  type="button"
                  disabled={!name.trim() || !prompt.trim()}
                  onClick={() => void handleCreate()}
                  className="btn-primary !py-1 !px-3 !text-[12px]"
                >
                  Save schedule
                </button>
              </div>
            </div>
          )}

          {!loading && automations.length === 0 ? (
            <div className="surface-card p-8 text-center space-y-2">
              <Clock size={22} className="mx-auto" style={{ color: 'var(--muted)' }} />
              <div className="text-[14.5px] font-medium" style={{ color: 'var(--ink)' }}>
                No scheduled automations yet
              </div>
              <p className="text-[13px] max-w-[440px] mx-auto m-0" style={{ color: 'var(--muted)' }}>
                Schedule recurring workspace audits, test sweeps, or research digests. Each run creates an inspectable Harness thread.
              </p>
            </div>
          ) : (
            <div className="space-y-3">
              {automations.map((item) => {
                const isRunning = runningId === item.id;
                const runs = runsById[item.id] ?? [];
                return (
                  <div key={item.id} className="surface-card p-4 space-y-2.5">
                    <div className="flex items-start justify-between gap-3">
                      <div className="min-w-0 space-y-1">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span className="text-[14px] font-medium" style={{ color: 'var(--ink)' }}>
                            {item.name}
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
                            every {item.interval_minutes}m · {item.harness_mode}
                          </span>
                          {item.last_status && (
                            <span
                              className="font-mono-code text-[11px]"
                              style={{ color: item.last_status === 'done' ? 'var(--status-ok)' : 'var(--status-err)' }}
                            >
                              last: {item.last_status} {item.last_run_at ? `(${formatRelativeTime(item.last_run_at)})` : ''}
                            </span>
                          )}
                        </div>
                        <p className="text-[12.5px] m-0 whitespace-pre-wrap" style={{ color: 'var(--muted)' }}>
                          {item.prompt}
                        </p>
                      </div>

                      <div className="flex items-center gap-2 shrink-0">
                        <button
                          type="button"
                          disabled={isRunning}
                          onClick={() => void handleRunNow(item)}
                          className="btn-secondary !py-1 !px-2.5 !text-[12px] whitespace-nowrap"
                        >
                          <Play size={11} />
                          {isRunning ? 'Running...' : 'Run now'}
                        </button>
                        <button
                          type="button"
                          role="switch"
                          aria-checked={item.enabled}
                          aria-label={`Enable ${item.name}`}
                          onClick={async () => {
                            await updateAutomation(item.id, { enabled: !item.enabled });
                            await refresh();
                          }}
                          className="m-switch"
                        >
                          <span className="m-switch-knob" />
                        </button>
                        <button
                          type="button"
                          onClick={async () => {
                            await deleteAutomation(item.id);
                            await refresh();
                          }}
                          className="btn-icon !w-7 !h-7"
                          aria-label={`Delete ${item.name}`}
                        >
                          <Trash2 size={13} />
                        </button>
                      </div>
                    </div>

                    <div className="flex items-center justify-between text-[12px] pt-1" style={{ borderTop: '1px solid var(--line)' }}>
                      <button
                        type="button"
                        onClick={() => void toggleHistory(item.id)}
                        className="underline cursor-pointer"
                        style={{ color: 'var(--muted)' }}
                      >
                        {expandedId === item.id ? 'Hide run history' : 'View run history'}
                      </button>
                      {item.last_session_id && (
                        <button
                          type="button"
                          onClick={() => onOpenSession(item.last_session_id!)}
                          className="inline-flex items-center gap-1 cursor-pointer"
                          style={{ color: 'var(--action)' }}
                        >
                          <span>Open last thread</span>
                          <ExternalLink size={11} />
                        </button>
                      )}
                    </div>

                    {expandedId === item.id && (
                      <div className="space-y-1.5 pt-1">
                        {runs.length === 0 ? (
                          <div className="text-[12px]" style={{ color: 'var(--muted)' }}>
                            No recorded runs yet.
                          </div>
                        ) : (
                          runs.map((r) => (
                            <div
                              key={r.id}
                              className="p-2 text-[12px] flex items-start justify-between gap-2"
                              style={{
                                backgroundColor: 'var(--surface-inset)',
                                border: '1px solid var(--line)',
                                borderRadius: 'var(--r-sm)',
                              }}
                            >
                              <div className="min-w-0">
                                <span
                                  className="font-mono-code mr-2"
                                  style={{ color: r.status === 'done' ? 'var(--status-ok)' : 'var(--status-err)' }}
                                >
                                  [{r.status}]
                                </span>
                                <span style={{ color: 'var(--ink-soft)' }}>{r.summary}</span>
                              </div>
                              {r.session_id && (
                                <button
                                  type="button"
                                  onClick={() => onOpenSession(r.session_id)}
                                  className="font-mono-code text-[11px] underline shrink-0 cursor-pointer"
                                  style={{ color: 'var(--action)' }}
                                >
                                  thread
                                </button>
                              )}
                            </div>
                          ))
                        )}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
