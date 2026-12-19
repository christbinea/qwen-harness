import { useEffect } from 'react';
import { Keyboard, X } from 'lucide-react';

interface ShortcutsModalProps {
  open: boolean;
  onClose: () => void;
}

const SHORTCUTS = [
  { keys: 'Ctrl + K', desc: 'Open global Command Palette' },
  { keys: 'Ctrl + /', desc: 'Toggle Keyboard Shortcuts' },
  { keys: 'Ctrl + B', desc: 'Toggle left navigation rail' },
  { keys: 'Ctrl + I', desc: 'Toggle right Inspector drawer' },
  { keys: 'Ctrl + `', desc: 'Open Workspace Terminal' },
  { keys: 'Ctrl + Shift + N', desc: 'Start new Harness thread' },
  { keys: 'Ctrl + S', desc: 'Save open file in Inspector Editor' },
  { keys: 'Ctrl + F', desc: 'Find in open Inspector file' },
  { keys: 'Ctrl + Enter', desc: 'Generate / Edit in Image Studio' },
  { keys: 'Enter', desc: 'Send or queue follow-up in Harness' },
];

export function ShortcutsModal({ open, onClose }: ShortcutsModalProps) {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Keyboard shortcuts"
      className="fixed inset-0 z-50 flex items-center justify-center p-4"
      style={{ backgroundColor: 'rgba(10, 14, 13, 0.72)' }}
      onClick={onClose}
    >
      <div
        className="w-full max-w-[460px] overflow-hidden"
        style={{
          backgroundColor: 'var(--surface)',
          border: '1px solid var(--line-strong)',
          borderRadius: 'var(--r-md)',
        }}
        onClick={(e) => e.stopPropagation()}
      >
        <div
          className="flex items-center justify-between px-4 py-3"
          style={{ borderBottom: '1px solid var(--line)' }}
        >
          <div className="flex items-center gap-2">
            <Keyboard size={15} style={{ color: 'var(--action)' }} />
            <h2 className="text-[14px] font-medium m-0" style={{ color: 'var(--ink)' }}>
              Keyboard shortcuts
            </h2>
          </div>
          <button type="button" onClick={onClose} className="btn-icon !w-7 !h-7" aria-label="Close shortcuts">
            <X size={14} />
          </button>
        </div>

        <div className="p-4 space-y-2 max-h-[65vh] overflow-y-auto">
          {SHORTCUTS.map((item) => (
            <div
              key={item.keys}
              className="flex items-center justify-between gap-3 py-1.5"
              style={{ borderBottom: '1px solid var(--line)' }}
            >
              <span className="text-[13px]" style={{ color: 'var(--ink-soft)' }}>
                {item.desc}
              </span>
              <kbd
                className="font-mono-code text-[11.5px] px-2 py-0.5 shrink-0"
                style={{
                  backgroundColor: 'var(--surface-inset)',
                  border: '1px solid var(--line-strong)',
                  borderRadius: '3px',
                  color: 'var(--ink)',
                }}
              >
                {item.keys}
              </kbd>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
