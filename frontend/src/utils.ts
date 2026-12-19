import type { FileTreeNode } from './types';

export function formatRelativeTime(iso?: string | null): string {
  if (!iso) return '';
  const ts = Date.parse(iso);
  if (Number.isNaN(ts)) return iso;
  const diffSec = Math.max(0, Math.floor((Date.now() - ts) / 1000));
  if (diffSec < 45) return 'Just now';
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) return `${diffMin}m ago`;
  const diffHr = Math.floor(diffMin / 60);
  if (diffHr < 24) return `${diffHr}h ago`;
  const diffDay = Math.floor(diffHr / 24);
  if (diffDay < 30) return `${diffDay}d ago`;
  return new Date(ts).toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
}

export function formatBytes(bytes?: number): string {
  if (bytes === undefined || bytes === null || Number.isNaN(bytes)) return '';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function collectHtmlFiles(nodes: FileTreeNode[]): string[] {
  const result: string[] = [];
  const walk = (list: FileTreeNode[]) => {
    for (const node of list) {
      if (node.type === 'directory') {
        if (node.name !== '.harness' && node.children) {
          walk(node.children);
        }
      } else if (/\.html?$/i.test(node.name)) {
        result.push(node.path);
      }
    }
  };
  walk(nodes);
  return result.sort((a, b) => {
    const aIdx = a.endsWith('index.html') ? 0 : 1;
    const bIdx = b.endsWith('index.html') ? 0 : 1;
    if (aIdx !== bIdx) return aIdx - bIdx;
    return a.localeCompare(b);
  });
}

export function collectImageFiles(nodes: FileTreeNode[]): FileTreeNode[] {
  const result: FileTreeNode[] = [];
  const walk = (list: FileTreeNode[]) => {
    for (const node of list) {
      if (node.type === 'directory' && node.children) {
        walk(node.children);
      } else if (/\.(png|jpe?g|webp|gif|bmp|avif)$/i.test(node.name)) {
        result.push(node);
      }
    }
  };
  walk(nodes);
  return result;
}

// Recursively read dropped files AND folders from DragEvent.dataTransfer
interface FileSystemEntryLike {
  isFile: boolean;
  isDirectory: boolean;
  name: string;
  fullPath?: string;
  file?: (cb: (f: File) => void, err?: (e: unknown) => void) => void;
  createReader?: () => {
    readEntries: (cb: (entries: FileSystemEntryLike[]) => void, err?: (e: unknown) => void) => void;
  };
}

async function readAllDirectoryEntries(entry: FileSystemEntryLike): Promise<FileSystemEntryLike[]> {
  if (!entry.createReader) return [];
  const reader = entry.createReader();
  const collected: FileSystemEntryLike[] = [];
  while (true) {
    const batch = await new Promise<FileSystemEntryLike[]>((resolve, reject) => {
      reader.readEntries(resolve, reject);
    });
    if (batch.length === 0) break;
    collected.push(...batch);
  }
  return collected;
}

async function traverseEntry(
  entry: FileSystemEntryLike,
  prefix: string,
  out: Array<{ file: File; relativePath: string }>,
): Promise<void> {
  if (entry.isFile && entry.file) {
    const file = await new Promise<File>((resolve, reject) => {
      entry.file!(resolve, reject);
    });
    const relPath = prefix ? `${prefix}/${file.name}` : file.name;
    out.push({ file, relativePath: relPath });
  } else if (entry.isDirectory) {
    const nextPrefix = prefix ? `${prefix}/${entry.name}` : entry.name;
    const children = await readAllDirectoryEntries(entry);
    for (const child of children) {
      await traverseEntry(child, nextPrefix, out);
    }
  }
}

export async function extractDroppedFiles(
  dataTransfer: DataTransfer,
): Promise<Array<{ file: File; relativePath: string }>> {
  const out: Array<{ file: File; relativePath: string }> = [];
  const items = Array.from(dataTransfer.items ?? []);

  const entries: FileSystemEntryLike[] = [];
  for (const item of items) {
    const withEntry = item as DataTransferItem & {
      webkitGetAsEntry?: () => FileSystemEntryLike | null;
    };
    const entry = withEntry.webkitGetAsEntry?.();
    if (entry) entries.push(entry);
  }

  if (entries.length > 0) {
    for (const entry of entries) {
      await traverseEntry(entry, '', out);
    }
    return out;
  }

  for (const file of Array.from(dataTransfer.files ?? [])) {
    const withRel = file as File & { webkitRelativePath?: string };
    out.push({
      file,
      relativePath: withRel.webkitRelativePath || file.name,
    });
  }
  return out;
}

export function basename(p: string): string {
  if (!p) return '';
  const parts = p.replace(/\\/g, '/').split('/').filter(Boolean);
  return parts[parts.length - 1] ?? p;
}
