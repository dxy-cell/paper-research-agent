import { useEffect, useMemo, useState } from "react";
import {
  Alert,
  Button,
  Card,
  Empty,
  Input,
  Popconfirm,
  Select,
  Space,
  Tag,
  Typography,
  message,
} from "antd";
import { DeleteOutlined, MessageOutlined, SendOutlined } from "@ant-design/icons";
import {
  chatWithPapers,
  clearChatHistory,
  deleteChatRecord,
  fetchChatHistory,
} from "../api/client";
import CitationMarkdown from "./CitationMarkdown";
import CitationGroupList from "./CitationGroupList";

const { Text } = Typography;

const QUICK_QUESTIONS = [
  "总结这些论文各自的核心方法与创新点",
  "提取所用公开数据集、评价指标与实验表格数据",
  "横向对比不同方法在实际部署与泛化能力上的优缺点与局限性",
];

/**
 * 文献精读与对比问答面板：
 * 优先级作用域：
 * 1) 左侧手动勾选的 1~N 篇指定论文
 * 2) 若未勾选具体论文但选中了某个研究方向文件夹，则按该方向过滤检索
 * 3) 否则面向全库文献检索
 */
export default function ChatPanel({
  papers = [],
  allTotal = 0,
  activeCategory = "__all__",
  onClearCategoryScope,
  selectedPaperIds = [],
  onClearPaperSelection,
  onSelectCitation,
}) {
  const [question, setQuestion] = useState("");
  const [topK, setTopK] = useState(12);
  const [loading, setLoading] = useState(false);
  const [history, setHistory] = useState([]);

  useEffect(() => {
    let mounted = true;
    fetchChatHistory(100)
      .then((data) => {
        if (!mounted) return;
        const rows = (data.records || []).map((r) => ({
          id: r.id,
          question: r.question,
          answer: r.answer || "",
          citations: r.citations || [],
          scopeLabel: r.scope_label || "全部文献",
          createdAt: r.created_at || "",
        }));
        setHistory(rows);
      })
      .catch(() => {
        // ignore initial load error
      });
    return () => {
      mounted = false;
    };
  }, []);

  const selectedPaperMap = useMemo(() => {
    const map = new Map();
    for (const p of papers) {
      map.set(p.paper_id, p);
    }
    return map;
  }, [papers]);

  const usePaperIdsScope = selectedPaperIds.length > 0;
  const useCategoryScope = !usePaperIdsScope && activeCategory && activeCategory !== "__all__";

  const handleAsk = async (customText) => {
    const q = (customText ?? question).trim();
    if (!q) {
      message.warning("请输入要提问的问题");
      return;
    }

    const scopeLabel = usePaperIdsScope
      ? `已勾选 ${selectedPaperIds.length} 篇`
      : useCategoryScope
        ? `方向：${activeCategory}`
        : "全部文献";

    setLoading(true);
    try {
      const res = await chatWithPapers({
        question: q,
        top_k: topK,
        paper_ids: usePaperIdsScope ? selectedPaperIds : null,
        categories: useCategoryScope ? [activeCategory] : null,
        scope_label: scopeLabel,
      });

      setHistory((prev) => [
        {
          id: res.id || Date.now(),
          question: q,
          answer: res.answer || "",
          citations: res.citations || [],
          scopeLabel: res.scope_label || scopeLabel,
          createdAt: res.created_at || "",
        },
        ...prev,
      ]);
      if (!customText) setQuestion("");
    } catch (err) {
      message.error(err.message || "文献问答请求失败");
    } finally {
      setLoading(false);
    }
  };

  const handleDeleteRecord = async (recordId) => {
    try {
      if (typeof recordId === "string" && recordId.startsWith("chat_")) {
        await deleteChatRecord(recordId);
      }
      setHistory((prev) => prev.filter((item) => item.id !== recordId));
      message.success("已删除该问答记录");
    } catch (err) {
      message.error(err.message || "删除问答记录失败");
    }
  };

  const handleClearAllHistory = async () => {
    try {
      await clearChatHistory();
      setHistory([]);
      message.success("已清空精读问答历史");
    } catch (err) {
      message.error(err.message || "清空问答历史失败");
    }
  };

  return (
    <div className="panel-stack">
      <Alert
        type={usePaperIdsScope || useCategoryScope ? "info" : "success"}
        showIcon
        message={
          usePaperIdsScope ? (
            <Space size={[6, 6]} wrap>
              <span>当前检索范围：仅限左侧勾选的 {selectedPaperIds.length} 篇论文</span>
              {selectedPaperIds.map((id) => (
                <Tag key={id} color="blue" style={{ margin: 0 }}>
                  {selectedPaperMap.get(id)?.title?.slice(0, 26) || id}
                </Tag>
              ))}
              <Button size="small" type="link" onClick={onClearPaperSelection}>
                取消勾选
              </Button>
            </Space>
          ) : useCategoryScope ? (
            <Space size={[6, 6]} wrap>
              <span>
                当前检索范围：研究方向 <strong style={{ color: "#1d4ed8" }}>{activeCategory}</strong>
                （共 {papers.length} 篇）
              </span>
              <Button size="small" type="link" onClick={onClearCategoryScope}>
                切换为全库检索
              </Button>
            </Space>
          ) : (
            `当前检索范围：全部本地知识库文献（共 ${allTotal || papers.length} 篇，可在左侧选择方向或勾选指定论文精读）`
          )
        }
      />

      <Card size="small" className="panel-card">
        <div className="panel-stack-sm">
          <div className="example-row">
            <Text type="secondary" style={{ fontSize: 12 }}>
              快捷精读提问：
            </Text>
            {QUICK_QUESTIONS.map((qText, idx) => (
              <Tag
                key={idx}
                color="blue"
                style={{ cursor: "pointer", margin: 0 }}
                onClick={() => !loading && handleAsk(qText)}
              >
                {qText}
              </Tag>
            ))}
          </div>

          <Space.Compact style={{ width: "100%" }}>
            <Input
              size="large"
              placeholder="针对当前范围论文提问（支持实验表格数据、模型结构、方法对比与局限性）..."
              value={question}
              disabled={loading}
              onChange={(e) => setQuestion(e.target.value)}
              onPressEnter={() => handleAsk()}
            />
            <Button
              type="primary"
              size="large"
              icon={<SendOutlined />}
              loading={loading}
              onClick={() => handleAsk()}
            >
              提问
            </Button>
          </Space.Compact>

          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              flexWrap: "wrap",
              gap: 8,
            }}
          >
            <Text type="secondary" style={{ fontSize: 12 }}>
              勾选特定论文或选中研究方向时，系统会自动保底覆盖范围内各篇论文
            </Text>
            <Space size={6}>
              <Text type="secondary" style={{ fontSize: 12 }}>
                覆盖深度：
              </Text>
              <Select
                size="small"
                value={topK}
                disabled={loading}
                onChange={setTopK}
                style={{ width: 132 }}
                options={[
                  { label: "标准 (约6篇)", value: 12 },
                  { label: "深度 (约9篇)", value: 18 },
                  { label: "全面 (约12篇)", value: 24 },
                ]}
              />
              {history.length > 0 && (
                <Popconfirm
                  title="确定清空全部精读问答历史吗？"
                  onConfirm={handleClearAllHistory}
                  okText="清空"
                  cancelText="取消"
                >
                  <Button size="small" type="text" danger icon={<DeleteOutlined />}>
                    清空记录 ({history.length})
                  </Button>
                </Popconfirm>
              )}
            </Space>
          </div>
        </div>
      </Card>

      {history.length === 0 ? (
        <Card className="panel-card">
          <Empty
            image={<MessageOutlined style={{ fontSize: 40, color: "#cbd5e1" }} />}
            description="在上方输入问题，AI 将检索正文与识别的实验表格，并附带可点击的论文、作者、期刊会议及页码溯源"
          />
        </Card>
      ) : (
        <div className="panel-stack">
          {history.map((item) => {
            const uniquePaperCount = new Set(
              (item.citations || []).map((c) => c.paper_id).filter(Boolean)
            ).size;
            return (
              <Card key={item.id} className="panel-card">
                <div className="chat-q-header">
                  <Text strong style={{ fontSize: 15 }}>
                    问：{item.question}
                  </Text>
                  <Space size={6}>
                    {item.createdAt && (
                      <Text type="secondary" style={{ fontSize: 11.5 }}>
                        {item.createdAt}
                      </Text>
                    )}
                    {item.citations.length > 0 && (
                      <Tag color="blue" style={{ margin: 0 }}>
                        引用 {uniquePaperCount} 篇 · {item.citations.length} 处片段
                      </Tag>
                    )}
                    <Tag color="geekblue" style={{ margin: 0 }}>
                      {item.scopeLabel}
                    </Tag>
                    <Popconfirm
                      title="删除这条问答记录？"
                      onConfirm={() => handleDeleteRecord(item.id)}
                      okText="删除"
                      cancelText="取消"
                    >
                      <Button size="small" type="text" danger icon={<DeleteOutlined />} />
                    </Popconfirm>
                  </Space>
                </div>

                <CitationMarkdown
                  content={item.answer}
                  citations={item.citations}
                  onSelectCitation={onSelectCitation}
                />

                <CitationGroupList
                  citations={item.citations}
                  onSelectCitation={onSelectCitation}
                />
              </Card>
            );
          })}
        </div>
      )}
    </div>
  );
}
