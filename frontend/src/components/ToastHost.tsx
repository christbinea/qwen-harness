import { CheckCircle2, Info, X } from 'lucide-react';

export interface ToastItem {
  id: string;
  message: string;
  tone?: 'ok' | 'info' | 'warn';
}

interface ToastHostProps {
  toasts: ToastItem[];
  onDismiss: (id: string) => void;
}

export function ToastHost({ toasts, onDismiss }: ToastHostProps) {
  if (toasts.length === 0) return null;
  return (
    <div
      aria-live="polite"
      className="fixed bottom-4 right-4 z-50 flex flex-col gap-2 max-w-[340px] pointer-events-none"
    >
      {toasts.map((t) => (
        <div
          key={t.id}
          className="pointer-events-auto flex items-center justify-between gap-2.5 px-3 py-2 text-[12.5px]"
          style={{
            backgroundColor: 'var(--surface-raised)',
            border: '1px solid var(--line-strong)',
            borderRadius: 'var(--r-sm)',
            color: 'var(--ink)',
          }}
        >
          <div className="flex items-center gap-2 min-w-0">
            {t.tone === 'ok' ? (
              <CheckCircle2 size={14} className="shrink-0" style={{ color: 'var(--status-ok)' }} />
            ) : (
              <Info size={14} className="shrink-0" style={{ color: 'var(--action)' }} />
            )}
            <span className="truncate">{t.message}</span>
          </div>
          <button
            type="button"
            onClick={() => onDismiss(t.id)}
            className="btn-icon !w-5 !h-5 shrink-0"
            aria-label="Dismiss notification"
          >
            <X size={11} />
          </button>
        </div>
      ))}
    </div>
  );
}
