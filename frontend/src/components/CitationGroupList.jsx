import { useMemo } from "react";
import { Tooltip, Typography } from "antd";
import { BookOutlined, FileTextOutlined, TableOutlined } from "@ant-design/icons";

const { Text } = Typography;

/**
 * 按论文分组展示引用溯源列表，避免同一篇论文的多个 [Ref-x] 平铺重复截断标题。
 */
export default function CitationGroupList({ citations = [], onSelectCitation }) {
  const groups = useMemo(() => {
    const map = new Map();
    for (const c of citations || []) {
      const key = c.paper_id || c.title || c.ref_id;
      if (!map.has(key)) {
        map.set(key, {
          key,
          title: c.title || "未命名文献",
          venue: c.venue || "",
          year: c.year || "",
          items: [],
        });
      }
      map.get(key).items.push(c);
    }
    return Array.from(map.values());
  }, [citations]);

  if (groups.length === 0) return null;

  return (
    <div className="citations-footer">
      <Text type="secondary" style={{ fontSize: 12 }}>
        引用溯源（共涉及 {groups.length} 篇文献 · {citations.length} 处原文/表格，点击定位对照）：
      </Text>
      <div className="citation-group-list">
        {groups.map((group) => (
          <div key={group.key} className="citation-group-item">
            <div className="citation-group-head">
              <span className="citation-group-title" title={group.title}>
                {group.title}
              </span>
              {(group.venue || group.year) && (
                <span className="citation-group-venue">
                  <BookOutlined style={{ marginRight: 4, color: "#2563eb" }} />
                  {group.venue || "期刊/会议"}
                  {group.year ? ` · ${group.year}` : ""}
                </span>
              )}
            </div>
            <div className="citation-group-chips">
              {group.items.map((c) => {
                const isTable = c.chunk_type === "table";
                const num = String(c.ref_id || "").replace(/^Ref-/i, "");
                const pageLabel = c.page ? `P${c.page}` : `#${num}`;
                const preview = String(c.snippet || "")
                  .replace(/\s+/g, " ")
                  .slice(0, 95);
                const tip = `${c.section ? `[${c.section}] ` : ""}${preview}${preview.length >= 95 ? "..." : ""}`;
                return (
                  <Tooltip key={c.ref_id} title={tip}>
                    <button
                      type="button"
                      className={`citation-chip ${isTable ? "table" : ""}`}
                      onClick={() => onSelectCitation?.(c)}
                    >
                      {isTable ? (
                        <TableOutlined style={{ fontSize: 11 }} />
                      ) : (
                        <FileTextOutlined style={{ fontSize: 11 }} />
                      )}
                      <span className="citation-chip-num">{pageLabel}</span>
                      {isTable && <span className="citation-chip-kind">表格</span>}
                    </button>
                  </Tooltip>
                );
              })}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
