import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Alert,
  Button,
  Card,
  Empty,
  Input,
  InputNumber,
  Popconfirm,
  Popover,
  Select,
  Space,
  Steps,
  Switch,
  Tag,
  Typography,
  message,
} from "antd";
import {
  BookOutlined,
  CloudUploadOutlined,
  CopyOutlined,
  DeleteOutlined,
  DownloadOutlined,
  EyeInvisibleOutlined,
  EyeOutlined,
  FileAddOutlined,
  FilePdfOutlined,
  HistoryOutlined,
  PlayCircleOutlined,
  RobotOutlined,
  UserOutlined,
} from "@ant-design/icons";
import {
  deleteResearchRecord,
  fetchResearchHistory,
  fetchResearchRecord,
  runResearchStream,
} from "../api/client";
import CitationMarkdown from "./CitationMarkdown";
import CitationGroupList from "./CitationGroupList";

const { TextArea } = Input;
const { Text } = Typography;

const STORAGE_TOPIC_KEY = "paper_agent_topic_draft";
const STORAGE_LAST_RESEARCH_ID = "paper_agent_last_research_id";

const NODE_STEP_INDEX = {
  analyze_query: 0,
  search_and_filter: 1,
  download_and_index: 2,
  gather_evidence: 3,
  evaluate_evidence: 3,
  write_report: 4,
};

function normalizeTermMapping(tm) {
  if (tm == null) return { zh: "", terms: [] };
  if (typeof tm === "string") {
    const parts = tm.split(/→|->/);
    if (parts.length >= 2) {
      const zh = parts[0].trim();
      const rest = parts
        .slice(1)
        .join(" ")
        .split(/\s*\/\s*/)
        .map((s) => s.trim())
        .filter(Boolean);
      return { zh, terms: rest };
    }
    return { zh: "", terms: tm.trim() ? [tm.trim()] : [] };
  }
  if (typeof tm === "object") {
    const rawTerms = [
      ...(Array.isArray(tm.en_full) ? tm.en_full : tm.en_full ? [tm.en_full] : []),
      ...(Array.isArray(tm.abbreviations)
        ? tm.abbreviations
        : tm.abbreviations
          ? [tm.abbreviations]
          : []),
      ...(Array.isArray(tm.synonyms) ? tm.synonyms : tm.synonyms ? [tm.synonyms] : []),
    ]
      .map((s) => String(s || "").trim())
      .filter(Boolean);
    const seen = new Set();
    const terms = [];
    for (const t of rawTerms) {
      const key = t.toLowerCase();
      if (!seen.has(key)) {
        seen.add(key);
        terms.push(t);
      }
    }
    const zh = tm.zh ? String(tm.zh).trim() : "";
    return { zh, terms };
  }
  return { zh: "", terms: [String(tm)] };
}

function formatAuthors(authors) {
  if (Array.isArray(authors)) {
    return authors.filter(Boolean).join(", ") || "未知作者";
  }
  return authors || "未知作者";
}

function parseStepLogLine(line) {
  const text = typeof line === "string" ? line : JSON.stringify(line);
  const match = text.match(/^\[([^\]]+)\]\s*(.*)$/);
  if (!match) {
    return { stage: "", body: text };
  }
  return { stage: match[1].trim(), body: match[2].trim() };
}

/**
 * 文献调研主面板：
 * - 支持中英文课题自动扩展
 * - 支持动态数量解析（如“找5篇”）与真实数量不足提醒（shortfall_notice）
 * - 实时 DeepResearch 进度流 + 论文成果列表（含作者/期刊会议） + 一键存 Zotero + 报告导出
 */
export default function ResearchPanel({
  onPapersUpdated,
  onSelectCitation,
  onPreviewPaper,
  onSaveToZotero,
}) {
  const [topic, setTopic] = useState(() => {
    try {
      return localStorage.getItem(STORAGE_TOPIC_KEY) || "";
    } catch {
      return "";
    }
  });
  const [maxPapers, setMaxPapers] = useState(5);
  const [maxIterations, setMaxIterations] = useState(2);
  const [minScore, setMinScore] = useState(7);
  const [useOnlineSearch, setUseOnlineSearch] = useState(true);

  const [running, setRunning] = useState(false);
  const [currentNode, setCurrentNode] = useState("");
  const [stepsLog, setStepsLog] = useState([]);
  const [showStepsLog, setShowStepsLog] = useState(true);
  const [liveState, setLiveState] = useState(null);
  const [result, setResult] = useState(null);

  // 历史调研记录
  const [historyList, setHistoryList] = useState([]);
  const [historyPopoverOpen, setHistoryPopoverOpen] = useState(false);
  const [activeHistoryId, setActiveHistoryId] = useState(() => {
    try {
      return localStorage.getItem(STORAGE_LAST_RESEARCH_ID) || "";
    } catch {
      return "";
    }
  });

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_TOPIC_KEY, topic);
    } catch {
      // ignore storage quota
    }
  }, [topic]);

  const applyRecordToView = useCallback((record) => {
    if (!record) return;
    setResult(record);
    setStepsLog(record.steps_log || []);
    setShowStepsLog(false);
    setCurrentNode("done");
    setLiveState(null);
    if (record.topic) {
      setTopic(record.topic);
    }
    const rid = record.id || record.history_id || "";
    setActiveHistoryId(rid);
    try {
      if (rid) localStorage.setItem(STORAGE_LAST_RESEARCH_ID, rid);
    } catch {
      // ignore
    }
  }, []);

  const refreshHistory = useCallback(async () => {
    try {
      const data = await fetchResearchHistory(50);
      const list = data.records || [];
      setHistoryList(list);
      return list;
    } catch {
      return [];
    }
  }, []);

  useEffect(() => {
    let mounted = true;
    (async () => {
      const list = await refreshHistory();
      if (!mounted || list.length === 0) return;

      let preferredId = "";
      try {
        preferredId = localStorage.getItem(STORAGE_LAST_RESEARCH_ID) || "";
      } catch {
        preferredId = "";
      }
      const targetId =
        list.some((item) => item.id === preferredId) ? preferredId : list[0].id;
      try {
        const record = await fetchResearchRecord(targetId);
        if (mounted && record) {
          applyRecordToView(record);
        }
      } catch {
        // ignore missing record
      }
    })();
    return () => {
      mounted = false;
    };
  }, [applyRecordToView, refreshHistory]);

  const handleOpenHistory = async (recordId) => {
    try {
      const record = await fetchResearchRecord(recordId);
      applyRecordToView(record);
      setHistoryPopoverOpen(false);
    } catch (err) {
      message.error(err.message || "加载历史报告失败");
    }
  };

  const handleDeleteHistory = async (recordId) => {
    try {
      await deleteResearchRecord(recordId);
      message.success("已删除该调研历史");
      const list = await refreshHistory();
      if (activeHistoryId === recordId) {
        if (list.length > 0) {
          const nextRecord = await fetchResearchRecord(list[0].id);
          applyRecordToView(nextRecord);
        } else {
          setResult(null);
          setStepsLog([]);
          setCurrentNode("");
          setActiveHistoryId("");
          try {
            localStorage.removeItem(STORAGE_LAST_RESEARCH_ID);
          } catch {
            // ignore
          }
        }
      }
    } catch (err) {
      message.error(err.message || "删除调研历史失败");
    }
  };

  const handleNewResearch = () => {
    setResult(null);
    setLiveState(null);
    setStepsLog([]);
    setCurrentNode("");
    setShowStepsLog(true);
    setActiveHistoryId("");
    setTopic("");
    try {
      localStorage.removeItem(STORAGE_LAST_RESEARCH_ID);
    } catch {
      // ignore
    }
  };

  const activeStepIndex = useMemo(() => {
    if (result) return 5;
    if (!currentNode) return -1;
    return NODE_STEP_INDEX[currentNode] ?? 0;
  }, [currentNode, result]);

  const displayMeta = result || liveState;

  const handleStart = async () => {
    const cleanTopic = topic.trim();
    if (!cleanTopic) {
      message.warning("请先输入想要调研的课题或研究方向");
      return;
    }

    setRunning(true);
    setResult(null);
    setCurrentNode("analyze_query");
    setStepsLog(["正在启动科研文献调研流程..."]);
    setShowStepsLog(true);
    setLiveState(null);

    try {
      await runResearchStream(
        {
          topic: cleanTopic,
          max_papers: maxPapers,
          max_iterations: maxIterations,
          min_score: minScore,
          use_online_search: useOnlineSearch,
        },
        {
          onStep: (evt) => {
            setCurrentNode(evt.node);
            setStepsLog(evt.steps_log || []);
            setLiveState({
              requested_count: evt.requested_count,
              count_from_prompt: evt.count_from_prompt,
              actual_count: evt.actual_count,
              is_shortfall: evt.is_shortfall,
              shortfall_notice: evt.shortfall_notice,
              suggested_categories: evt.suggested_categories || [],
              term_mappings: evt.term_mappings || [],
              arxiv_queries: evt.arxiv_queries || [],
              selected_papers: evt.selected_papers || [],
              iteration: evt.iteration || 0,
            });
          },
          onDone: (finalResult) => {
            setResult(finalResult);
            setStepsLog(finalResult.steps_log || []);
            setCurrentNode("done");
            const rid = finalResult.history_id || finalResult.id || "";
            if (rid) {
              setActiveHistoryId(rid);
              try {
                localStorage.setItem(STORAGE_LAST_RESEARCH_ID, rid);
              } catch {
                // ignore
              }
            }
            refreshHistory();
            message.success("文献调研报告已生成并保存");
            onPapersUpdated?.();
          },
          onError: (err) => {
            message.error(err.message);
          },
        }
      );
    } catch (err) {
      message.error(err.message || "执行文献调研失败");
    } finally {
      setRunning(false);
    }
  };

  const handleCopyReport = async () => {
    if (!result?.report) return;
    try {
      await navigator.clipboard.writeText(result.report);
      message.success("调研报告已复制到剪贴板");
    } catch {
      message.warning("复制失败，请手动选中复制");
    }
  };

  const handleDownloadMarkdown = () => {
    if (!result?.report) return;
    const blob = new Blob([result.report], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `research_report_${Date.now()}.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const saveAllMatchedToZotero = () => {
    const selected = result?.selected_papers || [];
    const paperIds = selected.map((p) => p.paper_id).filter(Boolean);
    if (paperIds.length === 0 && selected.length === 0) {
      message.info("当前没有可保存的调研文献");
      return;
    }
    const extraTags = result?.suggested_categories || [];
    if (paperIds.length > 0) {
      onSaveToZotero?.(paperIds, null, extraTags);
    } else {
      onSaveToZotero?.(null, selected, extraTags);
    }
  };

  const termMappings = displayMeta?.term_mappings || [];
  const suggestedCats = displayMeta?.suggested_categories || [];
  const selectedPapers = displayMeta?.selected_papers || [];
  const requestedCount = displayMeta?.requested_count || maxPapers;
  const actualCount = displayMeta?.actual_count ?? selectedPapers.length;

  const historyPopoverContent = (
    <div style={{ width: 360 }}>
      {historyList.length === 0 ? (
        <Empty
          image={Empty.PRESENTED_IMAGE_SIMPLE}
          description="暂无已保存的历史调研报告"
          style={{ margin: "12px 0" }}
        />
      ) : (
        <div className="history-popover-list">
          {historyList.map((item) => {
            const isActive = item.id === activeHistoryId;
            return (
              <div
                key={item.id}
                className={`history-popover-item ${isActive ? "active" : ""}`}
                onClick={() => handleOpenHistory(item.id)}
              >
                <div className="history-item-main">
                  <div className="history-item-topic" title={item.topic}>
                    {item.topic}
                  </div>
                  <div className="history-item-meta">
                    <span>{item.created_at}</span>
                    <span>
                      {item.actual_count}/{item.requested_count} 篇
                    </span>
                    {item.is_shortfall && <span className="history-shortfall-tag">篇数不足</span>}
                  </div>
                </div>
                <div onClick={(e) => e.stopPropagation()}>
                  <Popconfirm
                    title="确定删除这条调研历史吗？"
                    onConfirm={() => handleDeleteHistory(item.id)}
                    okText="删除"
                    cancelText="取消"
                  >
                    <Button size="small" type="text" danger icon={<DeleteOutlined />} />
                  </Popconfirm>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );

  return (
    <div className="panel-stack">
      {/* 课题输入区 */}
      <Card
        className="panel-card"
        title="调研课题"
        extra={
          <Space size={6}>
            <Popover
              trigger="click"
              placement="bottomRight"
              title={`历史调研报告（${historyList.length}）`}
              open={historyPopoverOpen}
              onOpenChange={setHistoryPopoverOpen}
              content={historyPopoverContent}
            >
              <Button size="small" icon={<HistoryOutlined />}>
                历史调研{historyList.length > 0 ? ` (${historyList.length})` : ""}
              </Button>
            </Popover>
            {(result || topic) && !running && (
              <Button size="small" icon={<FileAddOutlined />} onClick={handleNewResearch}>
                新建调研
              </Button>
            )}
          </Space>
        }
      >
        <div className="panel-stack-sm">
          <TextArea
            rows={3}
            value={topic}
            onChange={(e) => setTopic(e.target.value)}
            placeholder="例如：帮我查找近年来基于深度学习的射频指纹识别方法，重点关注信道鲁棒性或跨域泛化能力，5篇"
            disabled={running}
          />

          <div className="research-controls-row">
            <Space size={[16, 10]} wrap>
              <Space size={6}>
                <Text style={{ fontSize: 13 }}>期望论文数</Text>
                <InputNumber
                  min={1}
                  max={12}
                  size="small"
                  value={maxPapers}
                  disabled={running}
                  onChange={(v) => setMaxPapers(v || 3)}
                />
                <Text type="secondary" style={{ fontSize: 12 }}>
                  （支持在提问中直接指定篇数）
                </Text>
              </Space>

              <Space size={6}>
                <Text style={{ fontSize: 13 }}>联网检索 arXiv</Text>
                <Switch
                  size="small"
                  checked={useOnlineSearch}
                  disabled={running}
                  onChange={setUseOnlineSearch}
                />
              </Space>

              <Space size={6}>
                <Text style={{ fontSize: 13 }}>最大迭代轮次</Text>
                <Select
                  size="small"
                  value={maxIterations}
                  disabled={running}
                  onChange={setMaxIterations}
                  style={{ width: 80 }}
                  options={[
                    { label: "1 轮", value: 1 },
                    { label: "2 轮", value: 2 },
                    { label: "3 轮", value: 3 },
                  ]}
                />
              </Space>

              <Space size={6}>
                <Text style={{ fontSize: 13 }}>筛选严格度</Text>
                <Select
                  size="small"
                  value={minScore}
                  disabled={running}
                  onChange={setMinScore}
                  style={{ width: 118 }}
                  options={[
                    { label: "严格 (≥7分)", value: 7 },
                    { label: "适中 (≥6分)", value: 6 },
                    { label: "宽松 (≥5分)", value: 5 },
                  ]}
                />
              </Space>
            </Space>

            <Button
              type="primary"
              icon={<PlayCircleOutlined />}
              loading={running}
              onClick={handleStart}
            >
              {running ? "正在调研与分析..." : "开始智能调研"}
            </Button>
          </div>
        </div>
      </Card>

      {/* 调研进度与术语/数量状态 */}
      {(running || stepsLog.length > 0) && (
        <Card
          className="panel-card"
          size="small"
          title={
            <Space size={8}>
              <RobotOutlined style={{ color: "#2563eb" }} />
              <span>调研进度</span>
              {displayMeta?.count_from_prompt && (
                <Tag color="blue" style={{ margin: 0 }}>
                  识别指定篇数：{displayMeta.requested_count} 篇
                </Tag>
              )}
            </Space>
          }
        >
          <Steps
            size="small"
            current={activeStepIndex}
            style={{ marginBottom: 14 }}
            items={[
              { title: "需求解析" },
              { title: "检索文献" },
              { title: "入库识表" },
              { title: "迭代评估" },
              { title: "生成报告" },
            ]}
          />

          {termMappings.length > 0 && (
            <div className="term-mapping-section">
              <Text type="secondary" style={{ fontSize: 12 }}>
                中英术语扩展：
              </Text>
              <div className="term-mapping-list">
                {termMappings.map((tm, i) => {
                  const { zh, terms } = normalizeTermMapping(tm);
                  if (!zh && terms.length === 0) return null;
                  return (
                    <div key={i} className="term-mapping-row">
                      {zh && <span className="term-zh-pill">{zh}</span>}
                      {zh && terms.length > 0 && <span className="term-arrow">→</span>}
                      <div className="term-en-group">
                        {terms.map((term, j) => (
                          <span key={j} className="term-en-chip">
                            {term}
                          </span>
                        ))}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {suggestedCats.length > 0 && (
            <div className="meta-strip" style={{ marginTop: 8 }}>
              <Text type="secondary" style={{ fontSize: 12 }}>
                关联研究方向：
              </Text>
              {suggestedCats.map((cat) => (
                <span key={cat} className="dir-pill">
                  {cat}
                </span>
              ))}
            </div>
          )}

          {displayMeta?.is_shortfall && displayMeta?.shortfall_notice && (
            <Alert
              type="warning"
              showIcon
              className="shortfall-alert"
              message={displayMeta.shortfall_notice}
            />
          )}

          <div className="steps-log-wrapper">
            <div className="steps-log-header">
              <Text type="secondary" style={{ fontSize: 12 }}>
                执行日志（共 {stepsLog.length} 条记录）
              </Text>
              <Button
                size="small"
                type="text"
                icon={showStepsLog ? <EyeInvisibleOutlined /> : <EyeOutlined />}
                onClick={() => setShowStepsLog((prev) => !prev)}
                style={{ fontSize: 12, color: "#475569", padding: "0 6px" }}
              >
                {showStepsLog ? "隐藏流程明细" : "显示流程明细"}
              </Button>
            </div>

            {showStepsLog && (
              <div className="steps-log-box">
                {stepsLog.map((line, idx) => {
                  const { stage, body } = parseStepLogLine(line);
                  return (
                    <div key={idx} className="step-log-line">
                      <span className="step-log-index">{idx + 1}.</span>
                      <div className="step-log-content">
                        {stage && <span className="step-stage-tag">{stage}</span>}
                        <span>{body}</span>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </Card>
      )}

      {/* 命中论文卡片列表（带作者、期刊/会议、Zotero 一键保存） */}
      {selectedPapers.length > 0 && (
        <Card
          className="panel-card"
          size="small"
          title={`命中与参考论文（${actualCount} / ${requestedCount} 篇）`}
          extra={
            <Button
              size="small"
              icon={<CloudUploadOutlined />}
              onClick={saveAllMatchedToZotero}
            >
              全部存入 Zotero
            </Button>
          }
        >
          <div className="matched-papers-grid">
            {selectedPapers.map((p, idx) => (
              <div key={p.paper_id || idx} className="matched-paper-item">
                <div className="matched-paper-header">
                  <span
                    className="matched-paper-title"
                    onClick={() => p.paper_id && onPreviewPaper?.(p)}
                  >
                    {idx + 1}. {p.title}
                  </span>
                  <Space size={4}>
                    {p.source === "local" ? (
                      <Tag color="green" style={{ margin: 0 }}>
                        本地复用
                      </Tag>
                    ) : (
                      <Tag color="blue" style={{ margin: 0 }}>
                        在线检索
                      </Tag>
                    )}
                    {p.dedup_skipped && (
                      <Tag style={{ margin: 0 }}>已存在免重复入库</Tag>
                    )}
                  </Space>
                </div>

                <div className="matched-paper-meta">
                  <span>
                    <UserOutlined style={{ marginRight: 4, color: "#64748b" }} />
                    {formatAuthors(p.authors)}
                  </span>
                  <span>
                    <BookOutlined style={{ marginRight: 4, color: "#2563eb" }} />
                    {p.venue || "未知期刊/会议"}
                    {p.year ? ` · ${p.year}` : ""}
                  </span>
                </div>

                <div className="matched-paper-footer">
                  <div className="tag-row">
                    {(p.categories || suggestedCats).map((cat) => (
                      <span key={cat} className="dir-pill">
                        {cat}
                      </span>
                    ))}
                  </div>
                  <Space size={4}>
                    {p.paper_id && (
                      <Button
                        size="small"
                        type="text"
                        icon={<FilePdfOutlined />}
                        onClick={() => onPreviewPaper?.(p)}
                      >
                        预览
                      </Button>
                    )}
                    <Button
                      size="small"
                      type="text"
                      icon={<CloudUploadOutlined />}
                      onClick={() =>
                        p.paper_id
                          ? onSaveToZotero?.([p.paper_id], null, p.categories || suggestedCats)
                          : onSaveToZotero?.(null, [p], p.categories || suggestedCats)
                      }
                    >
                      存 Zotero
                    </Button>
                  </Space>
                </div>
              </div>
            ))}
          </div>
        </Card>
      )}

      {/* 带引用溯源的研究报告 */}
      {result?.report && (
        <Card
          className="panel-card"
          title="带引用溯源的科研调研报告"
          extra={
            <Space size={8}>
              <Button size="small" icon={<CloudUploadOutlined />} onClick={saveAllMatchedToZotero}>
                存入 Zotero
              </Button>
              <Button size="small" icon={<DownloadOutlined />} onClick={handleDownloadMarkdown}>
                导出 Markdown
              </Button>
              <Button size="small" icon={<CopyOutlined />} onClick={handleCopyReport}>
                复制
              </Button>
            </Space>
          }
        >
          <CitationMarkdown
            content={result.report}
            citations={result.citations}
            onSelectCitation={onSelectCitation}
          />

          <CitationGroupList
            citations={result.citations}
            onSelectCitation={onSelectCitation}
          />
        </Card>
      )}
    </div>
  );
}
