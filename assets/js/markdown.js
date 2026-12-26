/* Shared markdown helpers for chat rendering. */
function escapeHTML(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function inlineMarkdown(value) {
  return escapeHTML(value)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/\*([^*]+)\*/g, "<em>$1</em>");
}

function markdown(raw) {
  const parts = String(raw || "").split(/```(?:[\w+-]+)?\n?([\s\S]*?)```/g);
  return parts.map((part, index) => {
    if (index % 2) return `<pre><code>${escapeHTML(part)}</code></pre>`;
    const lines = part.split("\n");
    let html = "";
    let list = null;
    const endList = () => {
      if (list) {
        html += `</${list}>`;
        list = null;
      }
    };
    for (const line of lines) {
      const unordered = line.match(/^\s*[-*+]\s+(.+)/);
      const ordered = line.match(/^\s*\d+\.\s+(.+)/);
      if (unordered || ordered) {
        const type = unordered ? "ul" : "ol";
        if (list !== type) {
          endList();
          html += `<${type}>`;
          list = type;
        }
        html += `<li>${inlineMarkdown((unordered || ordered)[1])}</li>`;
      } else {
        endList();
        if (line.trim()) html += `<p>${inlineMarkdown(line)}</p>`;
      }
    }
    endList();
    return html;
  }).join("");
}
