export type TokenKind = 'kw' | 'str' | 'num' | 'com' | 'fn' | 'tag' | 'add' | 'del' | 'plain';

export interface HighlightToken {
  kind: TokenKind;
  text: string;
}

const KEYWORDS = new Set([
  'async', 'await', 'break', 'case', 'catch', 'class', 'const', 'continue', 'def', 'default',
  'delete', 'elif', 'else', 'enum', 'export', 'extends', 'false', 'finally', 'for', 'from',
  'function', 'if', 'import', 'in', 'interface', 'is', 'let', 'match', 'new', 'none', 'None',
  'not', 'null', 'or', 'and', 'pass', 'raise', 'return', 'self', 'static', 'struct', 'switch',
  'throw', 'true', 'True', 'False', 'try', 'type', 'typeof', 'undefined', 'var', 'void', 'while',
  'with', 'yield', 'select', 'SELECT', 'from', 'FROM', 'where', 'WHERE', 'insert', 'INSERT',
  'into', 'INTO', 'update', 'UPDATE', 'create', 'CREATE', 'table', 'TABLE', 'join', 'JOIN',
  'order', 'ORDER', 'by', 'BY', 'group', 'GROUP', 'limit', 'LIMIT', 'as', 'AS', 'on', 'ON',
]);

export function tokenizeLine(line: string, language?: string): HighlightToken[] {
  const lang = (language || '').toLowerCase();
  if (lang === 'diff' || lang === 'patch') {
    if (line.startsWith('+') && !line.startsWith('+++')) return [{ kind: 'add', text: line }];
    if (line.startsWith('-') && !line.startsWith('---')) return [{ kind: 'del', text: line }];
    if (line.startsWith('@@')) return [{ kind: 'kw', text: line }];
    return [{ kind: 'plain', text: line }];
  }

  const tokens: HighlightToken[] = [];
  let i = 0;
  const n = line.length;

  const push = (kind: TokenKind, text: string) => {
    if (!text) return;
    const prev = tokens[tokens.length - 1];
    if (prev && prev.kind === kind) {
      prev.text += text;
    } else {
      tokens.push({ kind, text });
    }
  };

  while (i < n) {
    const ch = line[i];

    // Comments (# for py/sh/yaml/ps1, // for ts/js/css, -- for sql)
    if (
      (ch === '#' && !lang.startsWith('html')) ||
      (ch === '/' && line[i + 1] === '/') ||
      (ch === '-' && line[i + 1] === '-' && lang === 'sql')
    ) {
      push('com', line.slice(i));
      break;
    }

    // Strings
    if (ch === '"' || ch === "'" || ch === '`') {
      const quote = ch;
      let j = i + 1;
      while (j < n) {
        if (line[j] === '\\') {
          j += 2;
          continue;
        }
        if (line[j] === quote) {
          j += 1;
          break;
        }
        j += 1;
      }
      push('str', line.slice(i, j));
      i = j;
      continue;
    }

    // HTML/XML tags
    if ((lang === 'html' || lang === 'xml' || lang === 'svg' || lang === 'tsx' || lang === 'jsx') && ch === '<') {
      const m = line.slice(i).match(/^<\/?[A-Za-z][A-Za-z0-9._:-]*/);
      if (m) {
        push('tag', m[0]);
        i += m[0].length;
        continue;
      }
    }

    // Numbers
    if (/[0-9]/.test(ch) && (i === 0 || !/[A-Za-z0-9_]/.test(line[i - 1]))) {
      const m = line.slice(i).match(/^(?:0x[0-9a-fA-F]+|\d+(?:\.\d+)?)/);
      if (m) {
        push('num', m[0]);
        i += m[0].length;
        continue;
      }
    }

    // Identifiers / keywords / function calls
    if (/[A-Za-z_]/.test(ch)) {
      const m = line.slice(i).match(/^[A-Za-z_][A-Za-z0-9_]*/);
      if (m) {
        const word = m[0];
        const nextChar = line[i + word.length];
        if (KEYWORDS.has(word)) {
          push('kw', word);
        } else if (nextChar === '(') {
          push('fn', word);
        } else {
          push('plain', word);
        }
        i += word.length;
        continue;
      }
    }

    push('plain', ch);
    i += 1;
  }

  return tokens;
}

export function tokenizeCode(code: string, language?: string): HighlightToken[][] {
  return code.split(/\r?\n/).map((line) => tokenizeLine(line, language));
}
