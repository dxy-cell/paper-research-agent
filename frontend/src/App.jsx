import { useCallback, useEffect, useRef, useState } from "react";
import { Button, Popover, Segmented, Select, Space, Tag, Tooltip, Typography, message } from "antd";
import {
  BookOutlined,
  CheckCircleFilled,
  CloseCircleFilled,
  LayoutOutlined,
  MessageOutlined,
  ReloadOutlined,
  RobotOutlined,
} from "@ant-design/icons";
import { fetchPapers, fetchZoteroStatus, saveToZotero } from "./api/client";
import PaperSidebar from "./components/PaperSidebar";
import ResearchPanel from "./components/ResearchPanel";
import ChatPanel from "./components/ChatPanel";
import ReferencePane from "./components/ReferencePane";

const { Text } = Typography;

const STORAGE_SEEN_PAPERS = "paper_agent_seen_paper_ids";
const STORAGE_NEW_PAPERS = "paper_agent_new_paper_ids";
const STORAGE_ZOTERO_TARGET = "paper_agent_zotero_target_id";

function readStoredIdList(key) {
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.filter(Boolean) : [];
  } catch {
    return null;
  }
}

function writeStoredIdList(key, ids) {
  try {
    localStorage.setItem(key, JSON.stringify(ids));
  } catch {
    // ignore storage quota
  }
}

export default function App() {
  const [activeTab, setActiveTab] = useState(() => {
    try {
      return localStorage.getItem("paper_agent_active_tab") || "research";
    } catch {
      return "research";
    }
  });

  const handleChangeTab = (tab) => {
    setActiveTab(tab);
    try {
      localStorage.setItem("paper_agent_active_tab", tab);
    } catch {
      // ignore
    }
  };

  const [papers, setPapers] = useState([]);
  const [allTotal, setAllTotal] = useState(0);
  const [categories, setCategories] = useState([]);
  const [activeCategory, setActiveCategory] = useState("__all__");
  const [loadingPapers, setLoadingPapers] = useState(false);
  const [selectedPaperIds, setSelectedPaperIds] = useState([]);
  const [newPaperIds, setNewPaperIds] = useState(() => readStoredIdList(STORAGE_NEW_PAPERS) || []);

  // 右侧文献对照栏
  const [refPaneOpen, setRefPaneOpen] = useState(false);
  const [activeCitation, setActiveCitation] = useState(null);
  const [previewPaper, setPreviewPaper] = useState(null);

  // 左右栏可拖拽宽度
  const [leftWidth, setLeftWidth] = useState(318);
  const [rightWidth, setRightWidth] = useState(440);
  const [resizingSide, setResizingSide] = useState(null);
  const resizeCleanupRef = useRef(null);

  useEffect(() => {
    return () => {
      resizeCleanupRef.current?.();
    };
  }, []);

  const startResize = useCallback(
    (side, e) => {
      e.preventDefault();
      resizeCleanupRef.current?.();

      const startX = e.clientX;
      const startWidth = side === "left" ? leftWidth : rightWidth;
      setResizingSide(side);

      const handleMouseMove = (ev) => {
        if (side === "left") {
          const next = Math.min(520, Math.max(240, startWidth + (ev.clientX - startX)));
          setLeftWidth(next);
        } else {
          const next = Math.min(760, Math.max(320, startWidth + (startX - ev.clientX)));
          setRightWidth(next);
        }
      };

      const cleanup = () => {
        window.removeEventListener("mousemove", handleMouseMove);
        window.removeEventListener("mouseup", cleanup);
        resizeCleanupRef.current = null;
        setResizingSide(null);
      };

      resizeCleanupRef.current = cleanup;
      window.addEventListener("mousemove", handleMouseMove);
      window.addEventListener("mouseup", cleanup);
    },
    [leftWidth, rightWidth]
  );

  // Zotero 桌面端连接状态与目标分类夹
  const [zoteroStatus, setZoteroStatus] = useState({
    running: false,
    selected_collection: null,
    targets: [],
    message: "未检测",
  });
  const [zoteroTargetId, setZoteroTargetId] = useState(() => {
    try {
      return localStorage.getItem(STORAGE_ZOTERO_TARGET) || "__auto__";
    } catch {
      return "__auto__";
    }
  });
  const [checkingZotero, setCheckingZotero] = useState(false);
  const [savingZotero, setSavingZotero] = useState(false);

  const handleChangeZoteroTarget = (nextId) => {
    const val = nextId || "__auto__";
    setZoteroTargetId(val);
    try {
      localStorage.setItem(STORAGE_ZOTERO_TARGET, val);
    } catch {
      // ignore
    }
  };

  const loadPapers = useCallback(async (category = activeCategory) => {
    setLoadingPapers(true);
    try {
      const data = await fetchPapers(category);
      const fetchedPapers = data.papers || [];
      setPapers(fetchedPapers);
      setAllTotal(data.all_total ?? data.total ?? fetchedPapers.length);
      setCategories(data.categories || []);

      const fetchedIds = fetchedPapers.map((p) => p.paper_id).filter(Boolean);
      const seenList = readStoredIdList(STORAGE_SEEN_PAPERS);
      if (seenList === null) {
        // 首次使用只记录存量论文基准，避免历史旧论文全部出现“新入库”标签
        if (category === "__all__") {
          writeStoredIdList(STORAGE_SEEN_PAPERS, fetchedIds);
        }
      } else {
        const seenSet = new Set(seenList);
        const newlyFound = fetchedIds.filter((id) => !seenSet.has(id));
        if (newlyFound.length > 0) {
          for (const id of newlyFound) seenSet.add(id);
          writeStoredIdList(STORAGE_SEEN_PAPERS, Array.from(seenSet));
          setNewPaperIds((prev) => {
            const merged = Array.from(new Set([...prev, ...newlyFound]));
            writeStoredIdList(STORAGE_NEW_PAPERS, merged);
            return merged;
          });
        }
      }
    } catch (err) {
      message.error(err.message || "无法连接后端服务，请确认后端已启动");
    } finally {
      setLoadingPapers(false);
    }
  }, [activeCategory]);

  const handleDismissNewPaper = useCallback((paperId) => {
    if (!paperId) return;
    setNewPaperIds((prev) => {
      if (!prev.includes(paperId)) return prev;
      const next = prev.filter((id) => id !== paperId);
      writeStoredIdList(STORAGE_NEW_PAPERS, next);
      return next;
    });
  }, []);

  const handleRemoveTrackedPaper = useCallback((paperId) => {
    if (!paperId) return;
    const seenList = readStoredIdList(STORAGE_SEEN_PAPERS);
    if (seenList) {
      writeStoredIdList(
        STORAGE_SEEN_PAPERS,
        seenList.filter((id) => id !== paperId)
      );
    }
    setNewPaperIds((prev) => {
      if (!prev.includes(paperId)) return prev;
      const next = prev.filter((id) => id !== paperId);
      writeStoredIdList(STORAGE_NEW_PAPERS, next);
      return next;
    });
  }, []);

  const loadZoteroStatus = useCallback(async () => {
    setCheckingZotero(true);
    try {
      const status = await fetchZoteroStatus();
      setZoteroStatus(status);
    } catch {
      setZoteroStatus({
        running: false,
        selected_collection: null,
        message: "Zotero 桌面端未连接",
      });
    } finally {
      setCheckingZotero(false);
    }
  }, []);

  useEffect(() => {
    loadPapers(activeCategory);
  }, [activeCategory, loadPapers]);

  useEffect(() => {
    loadZoteroStatus();
  }, [loadZoteroStatus]);

  const handleSelectCitation = (citationItem) => {
    setPreviewPaper(null);
    setActiveCitation(citationItem);
    setRefPaneOpen(true);
  };

  const handlePreviewPaper = (paper) => {
    setActiveCitation(null);
    setPreviewPaper(paper);
    setRefPaneOpen(true);
  };

  const handleSaveToZotero = async (paperIds = null, inlinePapers = null, extraTags = null) => {
    setSavingZotero(true);
    const validTargetId =
      zoteroTargetId &&
      zoteroTargetId !== "__auto__" &&
      (zoteroStatus.targets || []).some((t) => String(t.id) === String(zoteroTargetId))
        ? zoteroTargetId
        : null;
    try {
      const res = await saveToZotero({
        paper_ids: paperIds,
        papers: inlinePapers,
        target_collection_id: validTargetId,
        extra_tags: extraTags,
      });
      message.success(
        res.message ||
          `已将 ${res.saved_count} 篇文献存入 Zotero${res.target_collection_name ? `（${res.target_collection_name}）` : ""}`
      );
      loadZoteroStatus();
    } catch (err) {
      message.error(err.message || "保存到 Zotero 失败，请先确认 Zotero 桌面端已打开");
      loadZoteroStatus();
    } finally {
      setSavingZotero(false);
    }
  };

  const zoteroTargets = Array.isArray(zoteroStatus.targets) ? zoteroStatus.targets : [];
  const chosenTarget =
    zoteroTargetId !== "__auto__"
      ? zoteroTargets.find((t) => String(t.id) === String(zoteroTargetId))
      : null;
  const activeTargetLabel =
    chosenTarget?.name || zoteroStatus.selected_collection?.name || "";

  const zoteroPopoverContent = (
    <div style={{ width: 310 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
        <Text strong style={{ fontSize: 13 }}>
          Zotero 桌面端状态
        </Text>
        <Button
          size="small"
          type="text"
          icon={<ReloadOutlined />}
          loading={checkingZotero}
          onClick={loadZoteroStatus}
        >
          刷新检测
        </Button>
      </div>
      <div style={{ fontSize: 12.5, color: "#475569", lineHeight: 1.7 }}>
        <div>
          连接状态：
          {zoteroStatus.running ? (
            <Tag color="success" style={{ marginLeft: 4 }}>
              运行中
            </Tag>
          ) : (
            <Tag color="default" style={{ marginLeft: 4 }}>
              未检测到运行
            </Tag>
          )}
        </div>
        {zoteroStatus.running && (
          <>
            <div style={{ marginTop: 8 }}>
              <Text style={{ fontSize: 12.5, color: "#334155", display: "block", marginBottom: 4 }}>
                存入目标文件夹：
              </Text>
              <Select
                size="small"
                showSearch
                optionFilterProp="label"
                style={{ width: "100%" }}
                value={chosenTarget ? zoteroTargetId : "__auto__"}
                onChange={handleChangeZoteroTarget}
                options={[
                  {
                    value: "__auto__",
                    label: `自动（优先同名方向 / ${zoteroStatus.selected_collection?.name || "Zotero当前选中"}）`,
                  },
                  ...zoteroTargets.map((t) => ({
                    value: String(t.id),
                    label: t.name,
                  })),
                ]}
              />
            </div>
            <div style={{ marginTop: 6, color: "#64748b", fontSize: 11.5 }}>
              Zotero 客户端当前选中：{zoteroStatus.selected_collection?.name || "我的文库（默认）"}
            </div>
          </>
        )}
        <div style={{ marginTop: 6, color: "#64748b", fontSize: 12 }}>
          {zoteroStatus.running
            ? "点击任意论文的“存 Zotero”按钮，将携带方向标签和 PDF 附件存入所选文件夹。"
            : "请先打开本地 Zotero 桌面客户端，即可一键同步论文并附带研究方向标签。"}
        </div>
      </div>
    </div>
  );

  return (
    <div className={`workbench-shell ${resizingSide ? "is-resizing" : ""}`}>
      <header className="workbench-header">
        <div className="header-brand">
          <BookOutlined className="header-brand-icon" />
          <span className="header-brand-title">科研文献研究助手</span>
        </div>

        <div className="header-tabs">
          <Segmented
            value={activeTab}
            onChange={handleChangeTab}
            options={[
              {
                label: (
                  <Space size={6}>
                    <RobotOutlined />
                    <span>文献调研</span>
                  </Space>
                ),
                value: "research",
              },
              {
                label: (
                  <Space size={6}>
                    <MessageOutlined />
                    <span>精读问答</span>
                  </Space>
                ),
                value: "chat",
              },
            ]}
          />
        </div>

        <div className="header-actions">
          <Popover
            trigger="click"
            placement="bottomRight"
            content={zoteroPopoverContent}
            onOpenChange={(open) => {
              if (open) loadZoteroStatus();
            }}
          >
            <Button size="small" className="zotero-status-btn">
              {zoteroStatus.running ? (
                <CheckCircleFilled style={{ color: "#16a34a" }} />
              ) : (
                <CloseCircleFilled style={{ color: "#94a3b8" }} />
              )}
              <span>
                {zoteroStatus.running
                  ? `Zotero 已连接${activeTargetLabel ? ` · ${activeTargetLabel}` : ""}`
                  : "Zotero 未连接"}
              </span>
            </Button>
          </Popover>

          <Tooltip title={refPaneOpen ? "收起右侧文献对照栏" : "展开右侧文献对照栏"}>
            <Button
              size="small"
              type={refPaneOpen ? "primary" : "default"}
              ghost={refPaneOpen}
              icon={<LayoutOutlined />}
              onClick={() => setRefPaneOpen((prev) => !prev)}
            >
              原文对照
            </Button>
          </Tooltip>
        </div>
      </header>

      <div className="workbench-body">
        <aside className="workbench-sidebar" style={{ width: leftWidth }}>
          <PaperSidebar
            papers={papers}
            allTotal={allTotal}
            categories={categories}
            activeCategory={activeCategory}
            onChangeActiveCategory={setActiveCategory}
            loading={loadingPapers}
            selectedPaperIds={selectedPaperIds}
            onChangeSelectedPaperIds={setSelectedPaperIds}
            newPaperIds={newPaperIds}
            onDismissNewPaper={handleDismissNewPaper}
            onPaperDeleted={handleRemoveTrackedPaper}
            onRefresh={() => loadPapers(activeCategory)}
            onPreviewPaper={handlePreviewPaper}
            onSaveToZotero={(ids) => handleSaveToZotero(ids, null, null)}
          />
        </aside>

        <div
          className={`split-resizer ${resizingSide === "left" ? "active" : ""}`}
          onMouseDown={(e) => startResize("left", e)}
          title="拖动调整左侧栏宽度"
        />

        <main className="workbench-main">
          <div className="workbench-main-inner">
            <div style={{ display: activeTab === "research" ? "block" : "none" }}>
              <ResearchPanel
                onPapersUpdated={() => loadPapers(activeCategory)}
                onSelectCitation={handleSelectCitation}
                onPreviewPaper={handlePreviewPaper}
                onSaveToZotero={handleSaveToZotero}
              />
            </div>
            <div style={{ display: activeTab === "chat" ? "block" : "none" }}>
              <ChatPanel
                papers={papers}
                allTotal={allTotal}
                activeCategory={activeCategory}
                onClearCategoryScope={() => setActiveCategory("__all__")}
                selectedPaperIds={selectedPaperIds}
                onClearPaperSelection={() => setSelectedPaperIds([])}
                onSelectCitation={handleSelectCitation}
              />
            </div>
          </div>
        </main>

        {refPaneOpen && (
          <>
            <div
              className={`split-resizer ${resizingSide === "right" ? "active" : ""}`}
              onMouseDown={(e) => startResize("right", e)}
              title="拖动调整右侧对照栏宽度"
            />
            <aside className="workbench-refpane" style={{ width: rightWidth }}>
              <ReferencePane
                citation={activeCitation}
                paper={previewPaper}
                onClose={() => setRefPaneOpen(false)}
                onSaveToZotero={(ids) => handleSaveToZotero(ids, null, null)}
                zoteroSaving={savingZotero}
              />
            </aside>
          </>
        )}
      </div>
    </div>
  );
}
