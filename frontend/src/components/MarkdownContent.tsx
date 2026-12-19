import { useMemo, useState, type ReactNode } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { Check, Copy, Eye, Hash, Play, Save } from 'lucide-react';
import { tokenizeCode, type TokenKind } from '../utils/highlight';

const TOKEN_COLOR: Record<TokenKind, string> = {
  kw: 'var(--syn-kw)',
  str: 'var(--syn-str)',
  num: 'var(--syn-num)',
  com: 'var(--syn-com)',
  fn: 'var(--syn-fn)',
  tag: 'var(--syn-tag)',
  add: 'var(--diff-add-ink)',
  del: 'var(--diff-del-ink)',
  plain: 'var(--ink)',
};

const SHELL_LANGS = new Set(['bash', 'sh', 'shell', 'zsh', 'powershell', 'ps1', 'pwsh', 'cmd']);
const PREVIEW_LANGS = new Set(['html', 'htm', 'svg']);

interface CodeBlockProps {
  language?: string;
  code: string;
  onRunInTerminal?: (command: string) => void;
  onSaveCode?: (relPath: string, code: string) => Promise<void>;
}

function CodeBlock({ language, code, onRunInTerminal, onSaveCode }: CodeBlockProps) {
  const [copied, setCopied] = useState(false);
  const [showLines, setShowLines] = useState(false);
  const [showPreview, setShowPreview] = useState(false);
  const [showSave, setShowSave] = useState(false);
  const [savePath, setSavePath] = useState('');
  const [savedNotice, setSavedNotice] = useState(false);

  const lang = (language || '').toLowerCase();
  const isShell = SHELL_LANGS.has(lang);
  const isPreviewable = PREVIEW_LANGS.has(lang);
  const tokenizedLines = useMemo(() => tokenizeCode(code, lang), [code, lang]);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
    } catch {
      const ta = document.createElement('textarea');
      ta.value = code;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      document.body.removeChild(ta);
    }
    setCopied(true);
    setTimeout(() => setCopied(false), 1600);
  };

  return (
    <div
      className="my-3 overflow-hidden"
      style={{
        backgroundColor: 'var(--code-bg)',
        border: '1px solid var(--line)',
        borderRadius: 'var(--r-sm)',
      }}
    >
      <div
        className="flex items-center justify-between gap-2 px-3 py-1.5 text-[12px]"
        style={{
          borderBottom: '1px solid var(--line)',
          backgroundColor: 'var(--surface)',
          color: 'var(--muted)',
        }}
      >
        <span className="font-mono-code">{language || 'text'}</span>
        <div className="flex items-center gap-1">
          {isShell && onRunInTerminal && (
            <button
              type="button"
              onClick={() => onRunInTerminal(code)}
              className="inline-flex items-center gap-1 px-1.5 py-0.5 text-[11.5px] cursor-pointer transition-colors"
              style={{ color: 'var(--action)', borderRadius: '3px' }}
              title="Run in workspace terminal"
            >
              <Play size={11} />
              <span>Run</span>
            </button>
          )}
          {isPreviewable && (
            <button
              type="button"
              onClick={() => setShowPreview((v) => !v)}
              className="inline-flex items-center gap-1 px-1.5 py-0.5 text-[11.5px] cursor-pointer transition-colors"
              style={{ color: showPreview ? 'var(--action)' : 'var(--muted)', borderRadius: '3px' }}
              title="Toggle live HTML/SVG preview"
            >
              <Eye size={12} />
              <span>{showPreview ? 'Code' : 'Preview'}</span>
            </button>
          )}
          {onSaveCode && (
            <button
              type="button"
              onClick={() => setShowSave((v) => !v)}
              className="inline-flex items-center gap-1 px-1.5 py-0.5 text-[11.5px] cursor-pointer transition-colors"
              style={{ color: savedNotice ? 'var(--status-ok)' : 'var(--muted)', borderRadius: '3px' }}
              title="Save snippet to workspace file"
            >
              <Save size={12} />
              <span>{savedNotice ? 'Saved' : 'Save'}</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => setShowLines((v) => !v)}
            className="inline-flex items-center px-1.5 py-0.5 text-[11.5px] cursor-pointer transition-colors"
            style={{ color: showLines ? 'var(--action)' : 'var(--muted)', borderRadius: '3px' }}
            title="Toggle line numbers"
            aria-label="Toggle line numbers"
          >
            <Hash size={12} />
          </button>
          <button
            type="button"
            onClick={handleCopy}
            className="inline-flex items-center gap-1 px-1.5 py-0.5 text-[11.5px] cursor-pointer transition-colors"
            style={{
              color: copied ? 'var(--action)' : 'var(--muted)',
              borderRadius: '3px',
            }}
            aria-label="Copy code block"
          >
            {copied ? <Check size={12} /> : <Copy size={12} />}
            <span>{copied ? 'Copied' : 'Copy'}</span>
          </button>
        </div>
      </div>

      {showSave && onSaveCode && (
        <form
          className="flex items-center gap-1.5 px-3 py-1.5"
          style={{ borderBottom: '1px solid var(--line)', backgroundColor: 'var(--bg)' }}
          onSubmit={async (e) => {
            e.preventDefault();
            const rel = savePath.trim();
            if (!rel) return;
            await onSaveCode(rel, code);
            setShowSave(false);
            setSavePath('');
            setSavedNotice(true);
            setTimeout(() => setSavedNotice(false), 1800);
          }}
        >
          <input
            type="text"
            value={savePath}
            onChange={(e) => setSavePath(e.target.value)}
            placeholder={`Save as (e.g. snippet.${lang || 'txt'})`}
            className="field-input !py-1 !px-2 !text-[12px] font-mono-code flex-1"
            autoFocus
          />
          <button type="submit" className="btn-primary !py-1 !px-2.5 !text-[11.5px]">
            Write file
          </button>
        </form>
      )}

      {showPreview && isPreviewable ? (
        <iframe
          title="Inline snippet preview"
          sandbox="allow-scripts"
          srcDoc={
            lang === 'svg'
              ? `<!doctype html><html><body style="margin:0;display:grid;place-items:center;min-height:100vh;background:#fff">${code}</body></html>`
              : code
          }
          className="w-full h-[260px] border-0 bg-white block"
        />
      ) : (
        <pre className="p-3 overflow-x-auto m-0 text-[13px] leading-[1.55] font-mono-code" style={{ color: 'var(--ink)' }}>
          <code>
            {tokenizedLines.map((tokens, idx) => (
              <div key={idx} className="flex">
                {showLines && (
                  <span
                    className="select-none pr-3 text-right tabular-nums shrink-0"
                    style={{ color: 'var(--muted)', minWidth: '2.2rem', opacity: 0.6 }}
                  >
                    {idx + 1}
                  </span>
                )}
                <span className="flex-1">
                  {tokens.length === 0
                    ? '\n'
                    : tokens.map((tok, ti) => (
                        <span key={ti} style={{ color: TOKEN_COLOR[tok.kind] }}>
                          {tok.text}
                        </span>
                      ))}
                  {idx < tokenizedLines.length - 1 ? '\n' : ''}
                </span>
              </div>
            ))}
          </code>
        </pre>
      )}
    </div>
  );
}

interface MarkdownContentProps {
  content: string;
  onRunInTerminal?: (command: string) => void;
  onSaveCode?: (relPath: string, code: string) => Promise<void>;
}

export function MarkdownContent({ content, onRunInTerminal, onSaveCode }: MarkdownContentProps) {
  return (
    <div className="harness-prose">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          pre({ children }) {
            return <>{children}</>;
          },
          code({ className, children, ...props }) {
            const match = /language-([\w-]+)/.exec(className || '');
            const text = String(children).replace(/\n$/, '');
            const isBlock = Boolean(match) || text.includes('\n');
            if (isBlock) {
              return (
                <CodeBlock
                  language={match?.[1]}
                  code={text}
                  onRunInTerminal={onRunInTerminal}
                  onSaveCode={onSaveCode}
                />
              );
            }
            return (
              <code className={className} {...props}>
                {children}
              </code>
            );
          },
          a({ href, children }) {
            return (
              <a href={href} target="_blank" rel="noopener noreferrer">
                {children as ReactNode}
              </a>
            );
          },
        }}
      >
        {content}
      </ReactMarkdown>
    </div>
  );
}
