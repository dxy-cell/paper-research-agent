import { useMemo } from "react";
import { Tooltip } from "antd";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";

/**
 * 统一预处理 Markdown 中的 LaTeX 数学公式定界符（保留代码块内容不变）：
 * 将 \[...\] 转为 $$...$$，将 \(...\) 转为 $...$，使 KaTeX 稳定渲染 $\beta$-VAE_H 等公式。
 */
export function preprocessMarkdownMath(text) {
  if (!text) return "";
  const segments = String(text).split(/(```[\s\S]*?```|`[^`\n]+`)/g);
  return segments
    .map((seg, idx) => {
      // 奇数下标为行内或块级代码，原样保留
      if (idx % 2 === 1) return seg;
      return seg
        .replace(/\\\[([\s\S]*?)\\\]/g, (_, inner) => `$$\n${inner.trim()}\n$$`)
        .replace(/\\\((.+?)\\\)/g, (_, inner) => `$${inner.trim()}$`);
    })
    .join("");
}

/**
 * 将 Markdown 中的 [Ref-1] 预处理为可点击的自定义锚点链接，
 * 并在点击时回调展示右侧对应论文与页码的文献对照面板；同时支持 GFM 表格与 KaTeX 数学公式。
 */
export default function CitationMarkdown({ content, citations = [], onSelectCitation }) {
  const citationMap = useMemo(() => {
    const map = new Map();
    for (const c of citations || []) {
      if (c.ref_id) {
        map.set(c.ref_id.trim(), c);
      }
    }
    return map;
  }, [citations]);

  const processed = useMemo(() => {
    if (!content) return "";
    const withMath = preprocessMarkdownMath(content);
    // 折叠紧邻重复的同类标签，例如 [Ref-1][Ref-1] -> [Ref-1]
    const deduped = withMath.replace(/(\[(Ref-\d+)\])(?:\s*\1)+/g, "$1");
    return deduped.replace(/\[(Ref-\d+)\](?!\()/g, "[$1](#citation-$1)");
  }, [content]);

  return (
    <div className="markdown-body">
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[rehypeKatex]}
        components={{
          a({ href, children, ...props }) {
            if (href && href.startsWith("#citation-")) {
              const refId = href.replace("#citation-", "");
              const num = refId.replace(/^Ref-/i, "");
              const found = citationMap.get(refId);
              const shortLabel = found?.page ? `P${found.page}` : num;
              const label = found
                ? `${found.title}${found.venue ? ` · ${found.venue}` : ""}${found.page ? ` (第 ${found.page} 页)` : ""}${found.chunk_type === "table" ? " · 实验表格" : ""}`
                : `查看引用 [${num}] 原文出处`;

              return (
                <Tooltip title={label}>
                  <button
                    type="button"
                    aria-label={label}
                    className={`citation-sup ${found?.chunk_type === "table" ? "table" : ""}`}
                    onClick={(e) => {
                      e.preventDefault();
                      if (found && onSelectCitation) {
                        onSelectCitation(found);
                      }
                    }}
                  >
                    {shortLabel}
                  </button>
                </Tooltip>
              );
            }
            return (
              <a href={href} target="_blank" rel="noreferrer" {...props}>
                {children}
              </a>
            );
          },
        }}
      >
        {processed}
      </ReactMarkdown>
    </div>
  );
}
