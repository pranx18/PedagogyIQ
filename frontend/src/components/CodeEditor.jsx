import { useMemo, useRef } from "react";

const keywordPattern = /^(?:and|as|assert|async|await|break|class|continue|def|del|elif|else|except|False|finally|for|from|global|if|import|in|is|lambda|None|nonlocal|not|or|pass|raise|return|True|try|while|with|yield)$/;

function escapeHtml(text) {
  return text.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
}

function highlightPython(source) {
  const tokenPattern = /(#[^\n]*|(?:"""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|\b\d+(?:\.\d+)?\b|\b[A-Za-z_][A-Za-z0-9_]*\b)/g;
  let result = "";
  let lastIndex = 0;
  for (const match of source.matchAll(tokenPattern)) {
    result += escapeHtml(source.slice(lastIndex, match.index));
    const token = match[0];
    const escaped = escapeHtml(token);
    let kind = "";
    if (token.startsWith("#")) kind = "comment";
    else if (token.startsWith("\"") || token.startsWith("'")) kind = "string";
    else if (/^\d/.test(token)) kind = "number";
    else if (keywordPattern.test(token)) kind = "keyword";
    else if (source.slice(match.index + token.length).match(/^\s*\(/)) kind = "function";
    result += kind ? `<span class="py-${kind}">${escaped}</span>` : escaped;
    lastIndex = match.index + token.length;
  }
  result += escapeHtml(source.slice(lastIndex));
  return result + (source.endsWith("\n") ? " " : "");
}

export default function CodeEditor({ value, onChange, onRun }) {
  const inputRef = useRef(null);
  const highlight = useMemo(() => highlightPython(value || ""), [value]);

  const handleKeyDown = (event) => {
    if (event.key === "Tab") {
      event.preventDefault();
      const node = event.currentTarget;
      const start = node.selectionStart;
      const end = node.selectionEnd;
      const next = `${value.slice(0, start)}    ${value.slice(end)}`;
      onChange(next);
      requestAnimationFrame(() => { node.selectionStart = node.selectionEnd = start + 4; });
    }
    if (event.key === "Enter" && event.ctrlKey) {
      event.preventDefault();
      onRun?.();
    }
  };

  const syncScroll = (event) => {
    const layer = event.currentTarget.parentElement.querySelector(".code-highlight");
    if (layer) { layer.scrollTop = event.currentTarget.scrollTop; layer.scrollLeft = event.currentTarget.scrollLeft; }
  };

  return (
    <div className="code-editor" aria-label="Python code editor">
      <pre className="code-highlight" aria-hidden="true"><code dangerouslySetInnerHTML={{ __html: highlight }} /></pre>
      <textarea
        ref={inputRef}
        className="code-input"
        aria-label="Python source code"
        spellCheck="false"
        autoCapitalize="off"
        autoCorrect="off"
        value={value}
        onChange={event => onChange(event.target.value)}
        onKeyDown={handleKeyDown}
        onScroll={syncScroll}
      />
    </div>
  );
}
