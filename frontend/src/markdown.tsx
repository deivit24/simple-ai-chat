// Assistant replies as Markdown (GitHub flavour), sanitized, with clickable citations [n] and
// highlighted code blocks.
import { useEffect, useState, type ReactNode } from "react";
import ReactMarkdown, { type Components, type Options } from "react-markdown";
import rehypeSanitize, { defaultSchema } from "rehype-sanitize";
import remarkGfm from "remark-gfm";
import type { Citation } from "./api";

const CITE_HREF = /^#cite-(\d+)$/;
const CITE_TEXT = /\[(\d+)\]/g;
// Raw HTML is never parsed (no rehype-raw), so the only ids are the footnote ids remark-rehype
// writes, already prefixed with "user-content-": prefixing them again would break the links.
const SANITIZE_SCHEMA = { ...defaultSchema, clobberPrefix: "" };
// Highlighting runs after sanitizing: the only classes it adds are its own `hljs-*` spans.
// Fenced blocks with a language (```python) are highlighted; others are left plain, because
// guessing the language of every block is slow and often wrong.
const HIGHLIGHT_OPTIONS = { detect: false, ignoreMissing: true };
// A fenced code block, the only thing highlighting changes.
const FENCE = /^ {0,3}(```|~~~)/m;

// The highlighter (highlight.js and its languages) is a third of the chat's code, and most
// replies have no code: it is loaded the first time a reply has a fenced block, once.
type Highlighter = typeof import("rehype-highlight").default;
let highlighter: Highlighter | undefined;
let loading: Promise<Highlighter> | undefined;

function loadHighlighter(): Promise<Highlighter> {
  loading ??= import("rehype-highlight").then((module) => (highlighter = module.default));
  loading.catch(() => (loading = undefined)); // a failed download is tried again next time
  return loading;
}

// The highlighter, once `text` needs it and it has loaded. Until then the code is plain.
function useHighlighter(text: string): Highlighter | undefined {
  const wanted = FENCE.test(text);
  // Functions in state go through updater callbacks, or React would call them.
  const [loaded, setLoaded] = useState<Highlighter | undefined>(() => highlighter);
  useEffect(() => {
    if (!wanted || loaded) return;
    let current = true;
    loadHighlighter().then(
      (plugin) => current && setLoaded(() => plugin),
      () => {}, // stays plain
    );
    return () => {
      current = false;
    };
  }, [wanted, loaded]);
  return wanted ? loaded : undefined;
}

// The few mdast fields the citation plugin touches.
type MdNode = { type: string; value?: string; url?: string; children?: MdNode[] };

// Turns "[1]" in plain text into a link to "#cite-1", which the `a` renderer below draws as a
// chip. Code is a different node type, so "[1]" inside code stays as it is; so do real links.
function remarkCitations() {
  return (tree: MdNode) => linkCitations(tree);
}

function linkCitations(node: MdNode) {
  if (!node.children || node.type === "link" || node.type === "linkReference") return;
  const merged: MdNode[] = [];
  for (const child of node.children) {
    const last = merged.at(-1);
    // A bracket can end up in its own text node: join neighbours before matching.
    if (child.type === "text" && last?.type === "text") last.value += child.value ?? "";
    else merged.push(child.type === "text" ? { ...child } : child);
  }
  node.children = merged.flatMap((child) => {
    if (child.type !== "text") {
      linkCitations(child);
      return [child];
    }
    return splitCitations(child.value ?? "");
  });
}

function splitCitations(text: string): MdNode[] {
  const out: MdNode[] = [];
  let start = 0;
  for (const match of text.matchAll(CITE_TEXT)) {
    if (match.index > start) out.push({ type: "text", value: text.slice(start, match.index) });
    out.push({ type: "link", url: `#cite-${match[1]}`, children: [{ type: "text", value: match[1] }] });
    start = match.index + match[0].length;
  }
  if (start < text.length) out.push({ type: "text", value: text.slice(start) });
  return out;
}

export function citationLabel(c: Pick<Citation, "filename" | "page">): string {
  return c.page ? `${c.filename}, p.${c.page}` : c.filename;
}

export function Markdown(props: {
  text: string;
  citations: Citation[] | null;
  onCite: (citation: Citation) => void;
}) {
  const { text, citations, onCite } = props;
  const highlight = useHighlighter(text);
  const rehypePlugins: NonNullable<Options["rehypePlugins"]> = [[rehypeSanitize, SANITIZE_SCHEMA]];
  if (highlight) rehypePlugins.push([highlight, HIGHLIGHT_OPTIONS]);
  const components: Components = {
    a({ href, children }) {
      const cited = href ? CITE_HREF.exec(href) : null;
      if (cited) {
        const citation = citations?.find((c) => c.n === Number(cited[1]));
        // A number the reply was not given (or still streaming in): plain text.
        if (!citation) return <>[{children}]</>;
        return (
          <button
            type="button"
            className="cite"
            title={citationLabel(citation)}
            onClick={() => onCite(citation)}
          >
            {children}
          </button>
        );
      }
      if (href?.startsWith("#")) return <a href={href}>{children as ReactNode}</a>; // footnotes
      return (
        <a href={href} target="_blank" rel="noopener noreferrer">
          {children as ReactNode}
        </a>
      );
    },
  };
  return (
    <div className="markdown">
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkCitations]}
        rehypePlugins={rehypePlugins}
        components={components}
      >
        {text}
      </ReactMarkdown>
    </div>
  );
}
