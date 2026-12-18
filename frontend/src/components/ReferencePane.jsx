import { useEffect, useState } from "react";
import { Button, Empty, Segmented, Space, Tag, Tooltip, Typography, message } from "antd";
import {
  BookOutlined,
  CloudUploadOutlined,
  CopyOutlined,
  ExportOutlined,
  FilePdfOutlined,
  FileTextOutlined,
  MenuFoldOutlined,
  TableOutlined,
  UserOutlined,
} from "@ant-design/icons";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import { getPdfUrl } from "../api/client";
import { preprocessMarkdownMath } from "./CitationMarkdown";

const { Text } = Typography;

/**
 * 右侧非遮挡式文献对照分栏：
 * - 点击报告/问答中的 [Ref-N] 时，展示对应原文片段/表格、作者、期刊会议及定位页码的 PDF
 * - 点击左侧论文标题时，直接预览该篇论文详情与完整 PDF
 */
export default function ReferencePane({
  citation,
  paper,
  onClose,
  onSaveToZotero,
  zoteroSaving = false,
}) {
  const [viewMode, setViewMode] = useState("snippet");

  useEffect(() => {
    if (citation) {
      setViewMode("snippet");
    } else if (paper) {
      setViewMode("pdf");
    }
  }, [citation, paper]);

  if (!citation && !paper) {
    return (
      <div className="ref-pane-empty">
        <div className="ref-pane-header">
          <Text strong style={{ fontSize: 14 }}>
            文献原文对照
          </Text>
          {onClose && (
            <Tooltip title="收起对照栏">
              <Button type="text" size="small" icon={<MenuFoldOutlined />} onClick={onClose} />
            </Tooltip>
          )}
        </div>
        <div className="ref-pane-empty-body">
          <Empty
            image={Empty.PRESENTED_IMAGE_SIMPLE}
            description={
              <span style={{ color: "#64748b", fontSize: 13, lineHeight: 1.7 }}>
                点击报告或问答中的 <Tag color="blue">[Ref-N]</Tag> 引用标签，
                <br />
                或点击左侧论文标题，即可在此对照查看原段落、实验表格与 PDF 原页
              </span>
            }
          />
        </div>
      </div>
    );
  }

  const isCitationMode = Boolean(citation);
  const title = isCitationMode ? citation.title : paper.title;
  const authors = isCitationMode ? citation.authors : paper.authors;
  const venue = isCitationMode ? citation.venue : paper.venue;
  const year = isCitationMode ? citation.year : paper.year;
  const sourceFile = isCitationMode ? citation.source_file : paper.source_file;
  const paperId = isCitationMode ? citation.paper_id : paper.paper_id;
  const page = isCitationMode ? citation.page : null;
  const pdfUrl = sourceFile ? getPdfUrl(sourceFile, page) : "";
  const isTable = isCitationMode && citation.chunk_type === "table";

  const handleCopySnippet = async () => {
    if (!citation?.snippet) return;
    try {
      await navigator.clipboard.writeText(citation.snippet);
      message.success("已复制原文内容");
    } catch {
      message.warning("复制失败，请手动选取");
    }
  };

  return (
    <div className="ref-pane-container">
      <div className="ref-pane-header">
        <Space size={6} wrap>
          {isCitationMode ? (
            <>
              <Tag color="blue" style={{ margin: 0, fontWeight: 600 }}>
                [{citation.ref_id}]
              </Tag>
              <Tag
                color={isTable ? "gold" : "default"}
                icon={isTable ? <TableOutlined /> : <FileTextOutlined />}
                style={{ margin: 0 }}
              >
                {isTable ? "实验表格" : "正文段落"}
              </Tag>
              {citation.page && (
                <Tag color="geekblue" style={{ margin: 0 }}>
                  第 {citation.page} 页
                </Tag>
              )}
            </>
          ) : (
            <Tag color="blue" icon={<FilePdfOutlined />} style={{ margin: 0 }}>
              论文全文预览
            </Tag>
          )}
        </Space>

        <Space size={4}>
          {paperId && onSaveToZotero && (
            <Tooltip title="一键存入 Zotero">
              <Button
                size="small"
                icon={<CloudUploadOutlined />}
                loading={zoteroSaving}
                onClick={() => onSaveToZotero([paperId])}
              >
                存 Zotero
              </Button>
            </Tooltip>
          )}
          {onClose && (
            <Tooltip title="收起对照栏">
              <Button type="text" size="small" icon={<MenuFoldOutlined />} onClick={onClose} />
            </Tooltip>
          )}
        </Space>
      </div>

      <div className="ref-pane-meta">
        <div className="ref-pane-title">{title || "未命名论文"}</div>
        <div className="ref-pane-submeta">
          <span>
            <UserOutlined style={{ marginRight: 5, color: "#64748b" }} />
            {authors || "未知作者"}
          </span>
          <span>
            <BookOutlined style={{ marginRight: 5, color: "#2563eb" }} />
            {venue || "未知期刊/会议"}
            {year ? ` · ${year}` : ""}
          </span>
        </div>
        {isCitationMode && citation.section && (
          <div style={{ marginTop: 6 }}>
            <Tag style={{ margin: 0, fontSize: 11 }}>{citation.section}</Tag>
          </div>
        )}
        {!isCitationMode && Array.isArray(paper?.categories) && paper.categories.length > 0 && (
          <div className="tag-row" style={{ marginTop: 8 }}>
            {paper.categories.map((cat) => (
              <span key={cat} className="dir-pill">
                {cat}
              </span>
            ))}
          </div>
        )}
      </div>

      {isCitationMode && (
        <div className="ref-pane-toolbar">
          <Segmented
            size="small"
            value={viewMode}
            onChange={setViewMode}
            options={[
              { label: isTable ? "识别表格与原文" : "原文摘录", value: "snippet" },
              { label: `PDF 原页${page ? ` (P.${page})` : ""}`, value: "pdf", disabled: !pdfUrl },
            ]}
          />
          <Space size={6}>
            {viewMode === "snippet" && (
              <Button size="small" icon={<CopyOutlined />} onClick={handleCopySnippet}>
                复制
              </Button>
            )}
            {pdfUrl && (
              <Button
                size="small"
                type="link"
                icon={<ExportOutlined />}
                href={pdfUrl}
                target="_blank"
                rel="noreferrer"
              >
                新窗口
              </Button>
            )}
          </Space>
        </div>
      )}

      <div className="ref-pane-body">
        {isCitationMode && viewMode === "snippet" ? (
          <div className="ref-snippet-box markdown-body">
            {isTable ? (
              <ReactMarkdown remarkPlugins={[remarkGfm, remarkMath]} rehypePlugins={[rehypeKatex]}>
                {preprocessMarkdownMath(citation.snippet || "（无表格内容）")}
              </ReactMarkdown>
            ) : (
              <div style={{ whiteSpace: "pre-wrap", lineHeight: 1.75, fontSize: 13.5 }}>
                {citation.snippet || "（无原文摘录）"}
              </div>
            )}
          </div>
        ) : pdfUrl ? (
          <div className="ref-pdf-wrap">
            {!isCitationMode && (
              <div className="ref-pdf-bar">
                <Text type="secondary" style={{ fontSize: 12 }}>
                  共 {paper?.page_count || "?"} 页
                  {paper?.table_chunk_count > 0 ? ` · 含 ${paper.table_chunk_count} 处实验表格` : ""}
                </Text>
                <Button
                  size="small"
                  type="link"
                  icon={<ExportOutlined />}
                  href={pdfUrl}
                  target="_blank"
                  rel="noreferrer"
                >
                  新窗口打开 PDF
                </Button>
              </div>
            )}
            <iframe key={pdfUrl} title="PDF Preview" src={pdfUrl} className="ref-pdf-iframe" />
          </div>
        ) : (
          <div className="ref-pane-empty-body">
            <Empty description="该文献仅保留索引摘要，本地暂无 PDF 原文件" />
          </div>
        )}
      </div>
    </div>
  );
}
