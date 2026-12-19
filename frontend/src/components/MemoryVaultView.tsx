import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Check,
  Download,
  Pencil,
  Pin,
  Plus,
  Search,
  Sparkles,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import type { MemoryItem } from '../types';
import {
  createMemory,
  deleteMemory,
  exportMemories,
  importMemories,
  listMemories,
  updateMemory,
} from '../api';
import { formatRelativeTime } from '../utils';

const CATEGORIES = ['all', 'general', 'preference', 'project', 'fact', 'instruction'];

interface MemoryVaultViewProps {
  activeSessionId: string | null;
  onExtractMemories?: (sessionId: string) => Promise<{ saved?: number }>;
}

export function MemoryVaultView({ activeSessionId, onExtractMemories }: MemoryVaultViewProps) {
  const [memories, setMemories] = useState<MemoryItem[]>([]);
  const [extracting, setExtracting] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const importInputRef = useRef<HTMLInputElement>(null);
  const [query, setQuery] = useState('');
  const [category, setCategory] = useState('all');
  const [pinnedOnly, setPinnedOnly] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Add form state
  const [showAdd, setShowAdd] = useState(false);
  const [newContent, setNewContent] = useState('');
  const [newCategory, setNewCategory] = useState('general');
  const [newTags, setNewTags] = useState('');
  const [newPinned, setNewPinned] = useState(false);
  const [savingNew, setSavingNew] = useState(false);

  // Inline edit state
  const [editId, setEditId] = useState<string | number | null>(null);
  const [editContent, setEditContent] = useState('');
  const [editCategory, setEditCategory] = useState('general');
  const [editTags, setEditTags] = useState('');
  const [editPinned, setEditPinned] = useState(false);

  const fetchMemories = async (q = query, cat = category, pinned = pinnedOnly) => {
    setLoading(true);
    setError(null);
    try {
      const items = await listMemories({
        q: q.trim() || undefined,
        category: cat,
        pinned_only: pinned,
      });
      setMemories(items);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load memory vault');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    const timer = setTimeout(() => {
      void fetchMemories(query, category, pinnedOnly);
    }, 180);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [query, category, pinnedOnly]);

  const handleAdd = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newContent.trim()) return;
    setSavingNew(true);
    setError(null);
    try {
      const tags = newTags
        .split(',')
        .map((t) => t.trim())
        .filter(Boolean);
      await createMemory({
        content: newContent.trim(),
        category: newCategory,
        tags,
        pinned: newPinned,
        source: 'user',
      });
      setNewContent('');
      setNewTags('');
      setNewPinned(false);
      setShowAdd(false);
      await fetchMemories();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to save memory');
    } finally {
      setSavingNew(false);
    }
  };

  const handleTogglePin = async (item: MemoryItem) => {
    try {
      const updated = await updateMemory(item.id, { pinned: !item.pinned });
      setMemories((prev) => prev.map((m) => (m.id === item.id ? updated : m)));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to update pin state');
    }
  };

  const beginEdit = (item: MemoryItem) => {
    setEditId(item.id);
    setEditContent(item.content);
    setEditCategory(item.category);
    setEditTags(item.tags.join(', '));
    setEditPinned(item.pinned);
  };

  const handleSaveEdit = async (id: string | number) => {
    if (!editContent.trim()) return;
    try {
      const tags = editTags
        .split(',')
        .map((t) => t.trim())
        .filter(Boolean);
      const updated = await updateMemory(id, {
        content: editContent.trim(),
        category: editCategory,
        tags,
        pinned: editPinned,
      });
      setMemories((prev) => prev.map((m) => (m.id === id ? updated : m)));
      setEditId(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to update memory');
    }
  };

  const handleDelete = async (id: string | number) => {
    try {
      await deleteMemory(id);
      setMemories((prev) => prev.filter((m) => m.id !== id));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to delete memory');
    }
  };

  const pinnedCount = memories.filter((m) => m.pinned).length;

  const handleExtract = useCallback(async () => {
    if (!activeSessionId || !onExtractMemories || extracting) return;
    setExtracting(true);
    setError(null);
    setNotice(null);
    try {
      const res = await onExtractMemories(activeSessionId);
      await fetchMemories();
      setNotice(`Extracted ${res?.saved ?? 0} memories from current thread.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to extract memories');
    } finally {
      setExtracting(false);
    }
  }, [activeSessionId, onExtractMemories, extracting]);

  const handleExport = useCallback(async () => {
    setError(null);
    try {
      const data = await exportMemories();
      const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `qwen-harness-memories-${new Date().toISOString().slice(0, 10)}.json`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Export failed');
    }
  }, []);

  const handleImportFile = useCallback(async (file: File) => {
    setError(null);
    setNotice(null);
    try {
      const text = await file.text();
      const parsed = JSON.parse(text);
      const items = Array.isArray(parsed) ? parsed : Array.isArray(parsed?.items) ? parsed.items : [];
      const res = await importMemories(items);
      await fetchMemories();
      setNotice(`Imported ${res.added} memories.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Invalid memory JSON file');
    }
  }, []);

  return (
    <div className="flex flex-col flex-1 min-w-0 h-full overflow-hidden" style={{ backgroundColor: 'var(--bg)' }}>
      {/* Header */}
      <div
        className="h-11 px-5 flex items-center justify-between gap-3 shrink-0"
        style={{ borderBottom: '1px solid var(--line)' }}
      >
        <div className="flex items-center gap-3 min-w-0">
          <h1 className="text-[14.5px] font-medium m-0 whitespace-nowrap shrink-0" style={{ color: 'var(--ink)' }}>
            Memory vault
          </h1>
          <span className="text-[12px] font-mono-code tabular-nums whitespace-nowrap shrink-0" style={{ color: 'var(--muted)' }}>
            {memories.length} items · {pinnedCount} pinned
          </span>
          {notice && (
            <span className="text-[12px] truncate" style={{ color: 'var(--accent)' }}>
              {notice}
            </span>
          )}
        </div>

        <div className="flex items-center gap-1.5 flex-nowrap overflow-x-auto shrink-0">
          {activeSessionId && onExtractMemories && (
            <button
              type="button"
              onClick={() => void handleExtract()}
              disabled={extracting}
              className="btn-ghost !py-1.5 !px-2.5 !text-[12px] whitespace-nowrap shrink-0"
              title="Use Qwen to extract durable facts/preferences from the active thread"
            >
              <Sparkles size={13} />
              <span>{extracting ? 'Extracting…' : 'Extract'}</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => void handleExport()}
            className="btn-ghost !py-1.5 !px-2.5 !text-[12px] whitespace-nowrap shrink-0"
            title="Export memories as JSON"
          >
            <Download size={13} />
            <span>Export</span>
          </button>
          <button
            type="button"
            onClick={() => importInputRef.current?.click()}
            className="btn-ghost !py-1.5 !px-2.5 !text-[12px] whitespace-nowrap shrink-0"
            title="Import memories from JSON"
          >
            <Upload size={13} />
            <span>Import</span>
          </button>
          <input
            ref={importInputRef}
            type="file"
            accept="application/json,.json"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void handleImportFile(f);
              e.target.value = '';
            }}
          />
          <button
            type="button"
            onClick={() => setShowAdd((v) => !v)}
            className="btn-primary !py-1.5 !px-3 !text-[12.5px] whitespace-nowrap shrink-0"
          >
            <Plus size={14} />
            <span>Add memory</span>
          </button>
        </div>
      </div>

      {/* Main Content */}
      <div className="flex-1 overflow-y-auto px-5 py-5">
        <div className="max-w-[860px] mx-auto space-y-5">
          {/* Pinned Injection Explanation */}
          <div
            className="flex items-center justify-between gap-3 px-3.5 py-2.5 text-[13px]"
            style={{
              backgroundColor: 'var(--surface)',
              border: '1px solid var(--line)',
              borderLeft: '2px solid var(--action)',
              borderRadius: 'var(--r-sm)',
              color: 'var(--ink-soft)',
            }}
          >
            <span>
              Pinned memories are injected into every Harness turn automatically. Unpinned entries are retrieved on demand through SQLite FTS5 search.
            </span>
          </div>

          {/* Search & Category Controls */}
          <div className="flex flex-col sm:flex-row gap-2.5">
            <div className="relative flex-1">
              <Search
                size={14}
                className="absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none"
                style={{ color: 'var(--muted)' }}
              />
              <input
                type="search"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search memories (SQLite FTS5)..."
                aria-label="Search memories"
                className="field-input !pl-9"
              />
            </div>

            <button
              type="button"
              role="switch"
              aria-checked={pinnedOnly}
              onClick={() => setPinnedOnly((v) => !v)}
              className="btn-secondary shrink-0"
              style={
                pinnedOnly
                  ? {
                      borderColor: 'var(--action)',
                      backgroundColor: 'var(--surface-raised)',
                    }
                  : undefined
              }
            >
              <Pin size={13} style={{ color: pinnedOnly ? 'var(--action)' : 'var(--muted)' }} />
              Pinned only
            </button>
          </div>

          <div className="flex items-center gap-1.5 flex-wrap">
            {CATEGORIES.map((cat) => {
              const active = category === cat;
              return (
                <button
                  key={cat}
                  type="button"
                  onClick={() => setCategory(cat)}
                  className="px-2.5 py-1 text-[12.5px] font-medium cursor-pointer transition-colors"
                  style={{
                    backgroundColor: active ? 'var(--surface-raised)' : 'transparent',
                    border: `1px solid ${active ? 'var(--action)' : 'var(--line)'}`,
                    borderRadius: 'var(--r-sm)',
                    color: active ? 'var(--ink)' : 'var(--muted)',
                  }}
                >
                  {cat === 'all' ? 'All categories' : cat}
                </button>
              );
            })}
          </div>

          {/* Add Memory Form */}
          {showAdd && (
            <form
              onSubmit={(e) => void handleAdd(e)}
              className="p-4 space-y-3"
              style={{
                backgroundColor: 'var(--surface)',
                border: '1px solid var(--line-strong)',
                borderRadius: 'var(--r-md)',
              }}
            >
              <div className="space-y-1">
                <label htmlFor="memory-new-content" className="block text-[13px] font-medium" style={{ color: 'var(--ink)' }}>
                  Memory entry
                </label>
                <textarea
                  id="memory-new-content"
                  rows={3}
                  value={newContent}
                  onChange={(e) => setNewContent(e.target.value)}
                  placeholder="Write a concise preference, project detail, or standing instruction..."
                  className="field-input"
                  required
                />
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div className="space-y-1">
                  <label htmlFor="memory-new-category" className="block text-[12.5px]" style={{ color: 'var(--muted)' }}>
                    Category
                  </label>
                  <select
                    id="memory-new-category"
                    value={newCategory}
                    onChange={(e) => setNewCategory(e.target.value)}
                    className="field-input"
                  >
                    {CATEGORIES.filter((c) => c !== 'all').map((cat) => (
                      <option key={cat} value={cat}>
                        {cat}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="space-y-1">
                  <label htmlFor="memory-new-tags" className="block text-[12.5px]" style={{ color: 'var(--muted)' }}>
                    Tags (comma separated)
                  </label>
                  <input
                    id="memory-new-tags"
                    type="text"
                    value={newTags}
                    onChange={(e) => setNewTags(e.target.value)}
                    placeholder="python, style, workflow"
                    className="field-input"
                  />
                </div>
              </div>

              <div className="flex items-center justify-between pt-1">
                <label className="inline-flex items-center gap-2 text-[13px] cursor-pointer" style={{ color: 'var(--ink-soft)' }}>
                  <input
                    type="checkbox"
                    checked={newPinned}
                    onChange={(e) => setNewPinned(e.target.checked)}
                  />
                  Pin to system prompt on every turn
                </label>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    className="btn-secondary"
                    onClick={() => setShowAdd(false)}
                  >
                    Cancel
                  </button>
                  <button type="submit" disabled={savingNew} className="btn-primary">
                    {savingNew ? 'Saving...' : 'Save memory'}
                  </button>
                </div>
              </div>
            </form>
          )}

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

          {/* Memory Ledger */}
          <div style={{ borderTop: '1px solid var(--line)' }}>
            {loading ? (
              <div className="py-8 text-[13.5px]" style={{ color: 'var(--muted)' }}>
                Loading memories...
              </div>
            ) : memories.length === 0 ? (
              <div className="py-10 text-[14px]" style={{ color: 'var(--muted)' }}>
                No memory entries match the current filter.
              </div>
            ) : (
              memories.map((item) => {
                const isEditing = editId === item.id;
                return (
                  <div
                    key={String(item.id)}
                    className="py-3.5 flex flex-col gap-2"
                    style={{ borderBottom: '1px solid var(--line)' }}
                  >
                    {isEditing ? (
                      <div className="space-y-2.5">
                        <textarea
                          rows={2}
                          value={editContent}
                          onChange={(e) => setEditContent(e.target.value)}
                          aria-label="Edit memory content"
                          className="field-input"
                        />
                        <div className="flex flex-wrap items-center gap-2">
                          <select
                            value={editCategory}
                            onChange={(e) => setEditCategory(e.target.value)}
                            aria-label="Edit memory category"
                            className="field-input !w-auto !py-1.5 !text-[12.5px]"
                          >
                            {CATEGORIES.filter((c) => c !== 'all').map((c) => (
                              <option key={c} value={c}>
                                {c}
                              </option>
                            ))}
                          </select>
                          <input
                            type="text"
                            value={editTags}
                            onChange={(e) => setEditTags(e.target.value)}
                            placeholder="tags"
                            aria-label="Edit memory tags"
                            className="field-input !w-[200px] !py-1.5 !text-[12.5px]"
                          />
                          <label className="inline-flex items-center gap-1.5 text-[12.5px]" style={{ color: 'var(--ink-soft)' }}>
                            <input
                              type="checkbox"
                              checked={editPinned}
                              onChange={(e) => setEditPinned(e.target.checked)}
                            />
                            Pinned
                          </label>
                          <div className="ml-auto flex items-center gap-1.5">
                            <button
                              type="button"
                              className="btn-primary !py-1.5 !px-2.5 !text-[12px]"
                              onClick={() => void handleSaveEdit(item.id)}
                            >
                              <Check size={12} /> Save
                            </button>
                            <button
                              type="button"
                              className="btn-secondary !py-1.5 !px-2.5 !text-[12px]"
                              onClick={() => setEditId(null)}
                            >
                              <X size={12} /> Cancel
                            </button>
                          </div>
                        </div>
                      </div>
                    ) : (
                      <div className="flex items-start justify-between gap-4">
                        <div className="space-y-1.5 min-w-0 flex-1">
                          <p className="text-[15px] leading-[1.55] m-0 whitespace-pre-wrap" style={{ color: 'var(--ink)' }}>
                            {item.content}
                          </p>
                          <div className="flex items-center gap-2 flex-wrap text-[12px]">
                            {item.pinned && (
                              <span
                                className="inline-flex items-center gap-1 px-1.5 py-0.5 font-medium"
                                style={{
                                  backgroundColor: 'var(--surface)',
                                  border: '1px solid var(--action)',
                                  borderRadius: '3px',
                                  color: 'var(--action)',
                                }}
                              >
                                <Pin size={11} />
                                Always injected
                              </span>
                            )}
                            <span
                              className="px-1.5 py-0.5 font-mono-code"
                              style={{
                                backgroundColor: 'var(--surface)',
                                border: '1px solid var(--line)',
                                borderRadius: '3px',
                                color: 'var(--ink-soft)',
                              }}
                            >
                              {item.category}
                            </span>
                            {item.tags.map((tag) => (
                              <span key={tag} className="font-mono-code" style={{ color: 'var(--muted)' }}>
                                #{tag}
                              </span>
                            ))}
                            <span style={{ color: 'var(--muted)' }}>
                              · {item.source} · {formatRelativeTime(item.updated_at || item.created_at)}
                            </span>
                          </div>
                        </div>

                        <div className="flex items-center gap-1 shrink-0">
                          <button
                            type="button"
                            className="btn-icon"
                            onClick={() => void handleTogglePin(item)}
                            aria-label={item.pinned ? 'Unpin memory' : 'Pin memory'}
                            aria-pressed={item.pinned}
                            title={item.pinned ? 'Unpin' : 'Pin to every turn'}
                            style={item.pinned ? { color: 'var(--action)' } : undefined}
                          >
                            <Pin size={14} />
                          </button>
                          <button
                            type="button"
                            className="btn-icon"
                            onClick={() => beginEdit(item)}
                            aria-label="Edit memory"
                            title="Edit"
                          >
                            <Pencil size={14} />
                          </button>
                          <button
                            type="button"
                            className="btn-icon"
                            onClick={() => void handleDelete(item.id)}
                            aria-label="Delete memory"
                            title="Delete"
                          >
                            <Trash2 size={14} />
                          </button>
                        </div>
                      </div>
                    )}
                  </div>
                );
              })
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
