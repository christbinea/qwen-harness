import { useState } from 'react';
import {
  BookMarked,
  ChevronDown,
  ChevronRight,
  ExternalLink,
  FileCode,
  Globe,
  Image as ImageIcon,
  Plug,
  Terminal,
  Wrench,
} from 'lucide-react';
import type { ToolCallItem } from '../types';

interface ToolCallCardProps {
  call: ToolCallItem;
  onOpenPreview?: (relPath: string) => void;
  onOpenFile?: (relPath: string) => void;
  onOpenImageInStudio?: (path: string, url: string) => void;
  onOpenBrowser?: () => void;
}

function getCategoryIcon(category?: string, name?: string) {
  const cat = (category || '').toLowerCase();
  const n = (name || '').toLowerCase();
  if (cat === 'mcp' || n.startsWith('mcp__')) return Plug;
  if (cat === 'shell' || n.includes('command')) return Terminal;
  if (cat === 'browser' || cat === 'web' || n.startsWith('browser_') || n.startsWith('web_')) return Globe;
  if (cat === 'image' || n.includes('image')) return ImageIcon;
  if (cat === 'memory' || n.startsWith('memory_')) return BookMarked;
  if (cat === 'filesystem' || n.includes('file') || n.includes('dir') || n.includes('website')) return FileCode;
  return Wrench;
}

function parseArgs(raw: Record<string, unknown> | string): Record<string, unknown> {
  if (typeof raw === 'object' && raw !== null) return raw;
  if (typeof raw === 'string') {
    try {
      const parsed = JSON.parse(raw);
      if (typeof parsed === 'object' && parsed !== null) return parsed as Record<string, unknown>;
    } catch {
      return { raw };
    }
  }
  return {};
}

function summarizeCall(name: string, args: Record<string, unknown>): string {
  if (typeof args.command === 'string') return args.command;
  if (typeof args.path === 'string') return args.path;
  if (typeof args.url === 'string') return args.url;
  if (typeof args.query === 'string') return args.query;
  if (typeof args.prompt === 'string') return args.prompt.slice(0, 72);
  if (typeof args.folder === 'string') return args.folder;
  if (typeof args.selector === 'string') return args.selector;
  if (typeof args.selector_or_text === 'string') return args.selector_or_text;
  if (typeof args.content === 'string') return args.content.slice(0, 64);
  const firstKey = Object.keys(args)[0];
  if (firstKey) {
    const val = String(args[firstKey]);
    return `${firstKey}: ${val.slice(0, 60)}`;
  }
  return name;
}

export function ToolCallCard({
  call,
  onOpenPreview,
  onOpenFile,
  onOpenImageInStudio,
  onOpenBrowser,
}: ToolCallCardProps) {
  const [expanded, setExpanded] = useState(
    call.status === 'error' || call.status === 'awaiting_approval',
  );
  const Icon = getCategoryIcon(call.category, call.name);
  const argsObj = parseArgs(call.arguments);
  const summary = summarizeCall(call.name, argsObj);
  const isMcp = call.category === 'mcp' || call.name.startsWith('mcp__') || (call.source && call.source !== 'builtin');

  const resultObj =
    typeof call.result === 'object' && call.result !== null
      ? (call.result as Record<string, unknown>)
      : null;

  // Detect preview links, screenshots, or generated images inside tool result
  const screenshotUrl =
    typeof resultObj?.screenshot_url === 'string' ? resultObj.screenshot_url : null;
  const imageUrl =
    !screenshotUrl &&
    typeof resultObj?.url === 'string' &&
    (call.name.includes('image') || /\.(png|jpe?g|webp)(\?|$)/i.test(resultObj.url))
      ? resultObj.url
      : null;
  const imagePath = typeof resultObj?.path === 'string' ? resultObj.path : null;
  const previewUrl =
    typeof resultObj?.preview_url === 'string'
      ? resultObj.preview_url
      : typeof resultObj?.url === 'string' && resultObj.url.startsWith('/preview/')
        ? resultObj.url
        : null;

  const isEditDiff =
    call.name === 'edit_file' &&
    typeof argsObj.target === 'string' &&
    typeof argsObj.replacement === 'string';

  const statusMeta = (() => {
    switch (call.status) {
      case 'running':
        return { label: 'Running', color: 'var(--action)' };
      case 'awaiting_approval':
        return { label: 'Needs approval', color: 'var(--status-warn)' };
      case 'denied':
        return { label: 'Denied', color: 'var(--status-warn)' };
      case 'error':
        return { label: 'Failed', color: 'var(--status-err)' };
      default:
        return { label: 'Done', color: 'var(--status-ok)' };
    }
  })();

  const previewRelPath = previewUrl
    ? previewUrl.replace(/^\/preview\//, '').split('?')[0]
    : typeof argsObj.path === 'string' && /\.html?$/i.test(argsObj.path)
      ? argsObj.path
      : null;

  return (
    <div
      className="my-2 overflow-hidden"
      style={{
        backgroundColor: 'var(--surface)',
        border: '1px solid var(--line)',
        borderRadius: 'var(--r-md)',
      }}
    >
      {/* Header row */}
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        aria-expanded={expanded}
        className="w-full flex items-center justify-between gap-3 px-3 py-2 text-left cursor-pointer transition-colors"
        style={{
          backgroundColor: 'transparent',
          color: 'var(--ink)',
        }}
      >
        <div className="flex items-center gap-2 min-w-0">
          <span style={{ color: 'var(--muted)' }} className="shrink-0">
            {expanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
          </span>
          <Icon size={14} style={{ color: 'var(--ink-soft)', flexShrink: 0 }} />
          <span className="font-mono-code text-[12.5px] font-medium shrink-0">
            {call.name}
          </span>
          {isMcp && (
            <span
              className="font-mono-code text-[11px] px-1.5 py-0.5 shrink-0"
              style={{
                backgroundColor: 'var(--surface-inset)',
                border: '1px solid var(--line)',
                borderRadius: '3px',
                color: 'var(--muted)',
              }}
            >
              MCP{call.source && call.source !== 'builtin' ? `: ${call.source}` : ''}
            </span>
          )}
          {summary && summary !== call.name && (
            typeof argsObj.path === 'string' && onOpenFile ? (
              <span
                role="link"
                tabIndex={0}
                onClick={(e) => {
                  e.stopPropagation();
                  onOpenFile(String(argsObj.path));
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    e.stopPropagation();
                    onOpenFile(String(argsObj.path));
                  }
                }}
                className="text-[12.5px] font-mono-code truncate underline decoration-dotted hover:opacity-80"
                style={{ color: 'var(--action)' }}
                title={`Open ${String(argsObj.path)} in Inspector`}
              >
                {summary}
              </span>
            ) : (
              <span className="text-[12.5px] font-mono-code truncate" style={{ color: 'var(--muted)' }}>
                {summary}
              </span>
            )
          )}
        </div>
        <div className="flex items-center gap-2 shrink-0">
          {typeof call.duration_ms === 'number' && call.status !== 'running' && (
            <span className="font-mono-code text-[11px] tabular-nums" style={{ color: 'var(--muted)' }}>
              {call.duration_ms >= 1000
                ? `${(call.duration_ms / 1000).toFixed(1)}s`
                : `${call.duration_ms}ms`}
            </span>
          )}
          <span
            className="text-[12px] font-medium tabular-nums"
            style={{ color: statusMeta.color }}
          >
            {statusMeta.label}
          </span>
        </div>
      </button>

      {/* Inline media previews (browser screenshot or generated image) visible even when collapsed */}
      {(screenshotUrl || imageUrl) && (
        <div className="px-3 pb-2.5 pt-0.5 flex flex-col gap-2">
          <div className="media-frame max-w-[420px]">
            <img
              src={screenshotUrl || imageUrl || ''}
              alt={screenshotUrl ? `Browser screenshot from ${call.name}` : `Generated image from ${call.name}`}
              className="w-full h-auto block max-h-[260px] object-contain"
              style={{ backgroundColor: 'var(--surface-inset)' }}
            />
          </div>
          <div className="flex items-center gap-2">
            {screenshotUrl && onOpenBrowser && (
              <button
                type="button"
                className="btn-secondary !py-1.5 !px-2.5 !text-[12px]"
                onClick={onOpenBrowser}
              >
                <Globe size={13} />
                Open in live browser
              </button>
            )}
            {imageUrl && imagePath && onOpenImageInStudio && (
              <button
                type="button"
                className="btn-secondary !py-1.5 !px-2.5 !text-[12px]"
                onClick={() => onOpenImageInStudio(imagePath, imageUrl)}
              >
                <ImageIcon size={13} />
                Edit in studio
              </button>
            )}
          </div>
        </div>
      )}

      {/* Quick live website preview shortcut when HTML/website tool ran */}
      {previewRelPath && onOpenPreview && (
        <div className="px-3 pb-2.5 flex items-center gap-2">
          <button
            type="button"
            className="btn-secondary !py-1.5 !px-2.5 !text-[12px]"
            onClick={() => onOpenPreview(previewRelPath)}
          >
            <ExternalLink size={13} />
            Open live preview ({previewRelPath})
          </button>
          {onOpenFile && (
            <button
              type="button"
              className="btn-secondary !py-1.5 !px-2.5 !text-[12px]"
              onClick={() => onOpenFile(previewRelPath)}
            >
              <FileCode size={13} />
              Edit source
            </button>
          )}
        </div>
      )}

      {/* Expanded structured payload */}
      {expanded && (
        <div
          className="px-3 py-2.5 space-y-2.5 text-[12.5px]"
          style={{
            borderTop: '1px solid var(--line)',
            backgroundColor: 'var(--surface-inset)',
          }}
        >
          {/* Diff view for edit_file */}
          {isEditDiff ? (
            <div className="space-y-1">
              <div className="flex items-center justify-between text-[12px]" style={{ color: 'var(--muted)' }}>
                <span className="font-mono-code">{String(argsObj.path ?? '')}</span>
                {typeof argsObj.path === 'string' && onOpenFile && (
                  <button
                    type="button"
                    onClick={() => onOpenFile(String(argsObj.path))}
                    className="underline cursor-pointer"
                    style={{ color: 'var(--action)' }}
                  >
                    Open file
                  </button>
                )}
              </div>
              <div
                className="font-mono-code text-[12px] overflow-x-auto"
                style={{
                  border: '1px solid var(--line)',
                  borderRadius: 'var(--r-sm)',
                }}
              >
                {String(argsObj.target)
                  .split('\n')
                  .map((line, idx) => (
                    <div
                      key={`del-${idx}`}
                      className="px-2.5 py-0.5 whitespace-pre"
                      style={{
                        backgroundColor: 'var(--diff-del-bg)',
                        color: 'var(--diff-del-ink)',
                      }}
                    >
                      - {line}
                    </div>
                  ))}
                {String(argsObj.replacement)
                  .split('\n')
                  .map((line, idx) => (
                    <div
                      key={`add-${idx}`}
                      className="px-2.5 py-0.5 whitespace-pre"
                      style={{
                        backgroundColor: 'var(--diff-add-bg)',
                        color: 'var(--diff-add-ink)',
                      }}
                    >
                      + {line}
                    </div>
                  ))}
              </div>
            </div>
          ) : (
            <div>
              <div className="text-[12px] font-medium mb-1" style={{ color: 'var(--muted)' }}>
                Input
              </div>
              <pre
                className="m-0 p-2.5 overflow-x-auto font-mono-code text-[12px] leading-[1.5] max-h-[200px]"
                style={{
                  backgroundColor: 'var(--code-bg)',
                  border: '1px solid var(--line)',
                  borderRadius: 'var(--r-sm)',
                  color: 'var(--ink-soft)',
                }}
              >
                {typeof call.arguments === 'string'
                  ? call.arguments
                  : JSON.stringify(call.arguments, null, 2)}
              </pre>
            </div>
          )}

          {/* Output block */}
          {call.result !== undefined && (
            <div>
              <div className="flex items-center justify-between mb-1">
                <span className="text-[12px] font-medium" style={{ color: 'var(--muted)' }}>
                  Output
                </span>
                {typeof resultObj?.exit_code === 'number' && (
                  <span
                    className="font-mono-code text-[11.5px]"
                    style={{
                      color: resultObj.exit_code === 0 ? 'var(--status-ok)' : 'var(--status-err)',
                    }}
                  >
                    exit {resultObj.exit_code}
                  </span>
                )}
              </div>
              {typeof resultObj?.stdout === 'string' || typeof resultObj?.stderr === 'string' ? (
                <pre
                  className="m-0 p-2.5 overflow-x-auto font-mono-code text-[12px] leading-[1.5] max-h-[260px] whitespace-pre-wrap"
                  style={{
                    backgroundColor: 'var(--code-bg)',
                    border: '1px solid var(--line)',
                    borderRadius: 'var(--r-sm)',
                    color: 'var(--ink)',
                  }}
                >
                  {[resultObj.stdout, resultObj.stderr].filter(Boolean).join('\n') || '(no output)'}
                </pre>
              ) : (
                <pre
                  className="m-0 p-2.5 overflow-x-auto font-mono-code text-[12px] leading-[1.5] max-h-[260px] whitespace-pre-wrap"
                  style={{
                    backgroundColor: 'var(--code-bg)',
                    border: '1px solid var(--line)',
                    borderRadius: 'var(--r-sm)',
                    color: 'var(--ink)',
                  }}
                >
                  {typeof call.result === 'string'
                    ? call.result
                    : JSON.stringify(call.result, null, 2)}
                </pre>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
