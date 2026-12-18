import { useEffect, useMemo, useRef, useState } from "react";
import {
  Button,
  Checkbox,
  Empty,
  Input,
  Modal,
  Popconfirm,
  Popover,
  Select,
  Space,
  Switch,
  Tooltip,
  Typography,
  Upload,
  message,
} from "antd";
import {
  BookOutlined,
  CloudUploadOutlined,
  DeleteOutlined,
  EditOutlined,
  ExportOutlined,
  FilePdfOutlined,
  FolderOpenOutlined,
  FolderOutlined,
  PlusOutlined,
  ReloadOutlined,
  RobotOutlined,
  SearchOutlined,
  TableOutlined,
  TagOutlined,
  UploadOutlined,
  UserOutlined,
} from "@ant-design/icons";
import {
  autoClassifyAll,
  createCategory,
  deleteCategory,
  deletePaper,
  exportBibtex,
  renameCategory,
  updatePaperCategories,
  uploadPaper,
} from "../api/client";

const { Text } = Typography;

/**
 * 左侧目录与文献库栏：
 * - 上半区：研究方向树（多对多归属、AI 一键归类、新建/重命名/删除方向）
 * - 下半区：论文卡片流（强制展示作者、期刊/会议、表格数量、方向标签编辑与 Zotero 入库）
 */
export default function PaperSidebar({
  papers = [],
  allTotal = 0,
  categories = [],
  activeCategory = "__all__",
  onChangeActiveCategory,
  loading = false,
  selectedPaperIds = [],
  onChangeSelectedPaperIds,
  newPaperIds = [],
  onDismissNewPaper,
  onPaperDeleted,
  onRefresh,
  onPreviewPaper,
  onSaveToZotero,
}) {
  const newPaperSet = useMemo(() => new Set(newPaperIds), [newPaperIds]);
  const [searchText, setSearchText] = useState("");
  const [aiClassifying, setAiClassifying] = useState(false);

  // 新建/重命名方向 Modal
  const [newCatOpen, setNewCatOpen] = useState(false);
  const [newCatName, setNewCatName] = useState("");
  const [renameTarget, setRenameTarget] = useState(null);
  const [renameValue, setRenameValue] = useState("");

  // 上传 PDF Modal
  const [uploadOpen, setUploadOpen] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadFile, setUploadFile] = useState(null);
  const [uploadMeta, setUploadMeta] = useState({
    title: "",
    authors: "",
    venue: "",
    year: "",
    categories: [],
    overwrite: false,
  });

  // 单篇论文方向 Popover 编辑状态
  const [editingPaperId, setEditingPaperId] = useState(null);
  const [draftCategories, setDraftCategories] = useState([]);
  const [savingCats, setSavingCats] = useState(false);
  const [exportingBib, setExportingBib] = useState(false);

  // 上半区“研究方向”与下半区“文献列表”上下高度拖拽
  const [dirHeight, setDirHeight] = useState(210);
  const [isResizingDir, setIsResizingDir] = useState(false);
  const dirResizeCleanupRef = useRef(null);

  useEffect(() => {
    return () => {
      dirResizeCleanupRef.current?.();
    };
  }, []);

  const startDirResize = (e) => {
    e.preventDefault();
    dirResizeCleanupRef.current?.();

    const startY = e.clientY;
    const startH = dirHeight;
    setIsResizingDir(true);

    const onMouseMove = (ev) => {
      const next = Math.min(520, Math.max(96, startH + (ev.clientY - startY)));
      setDirHeight(next);
    };

    const cleanup = () => {
      window.removeEventListener("mousemove", onMouseMove);
      window.removeEventListener("mouseup", cleanup);
      dirResizeCleanupRef.current = null;
      setIsResizingDir(false);
    };

    dirResizeCleanupRef.current = cleanup;
    window.addEventListener("mousemove", onMouseMove);
    window.addEventListener("mouseup", cleanup);
  };

  const allCategoryNames = useMemo(
    () => categories.map((c) => c.name).filter(Boolean),
    [categories]
  );

  const filteredPapers = useMemo(() => {
    const q = searchText.trim().toLowerCase();
    if (!q) return papers;
    return papers.filter(
      (p) =>
        (p.title || "").toLowerCase().includes(q) ||
        (p.authors || "").toLowerCase().includes(q) ||
        (p.venue || "").toLowerCase().includes(q) ||
        (p.categories || []).some((c) => c.toLowerCase().includes(q))
    );
  }, [papers, searchText]);

  const toggleCheck = (paperId, checked) => {
    if (checked) {
      onChangeSelectedPaperIds([...selectedPaperIds, paperId]);
    } else {
      onChangeSelectedPaperIds(selectedPaperIds.filter((id) => id !== paperId));
    }
  };

  const handleCreateCategory = async () => {
    const name = newCatName.trim();
    if (!name) {
      message.warning("请输入研究方向名称");
      return;
    }
    try {
      await createCategory(name);
      message.success(`已创建方向：${name}`);
      setNewCatName("");
      setNewCatOpen(false);
      onRefresh?.();
    } catch (err) {
      message.error(err.message);
    }
  };

  const handleRenameCategory = async () => {
    const nextName = renameValue.trim();
    if (!renameTarget || !nextName) return;
    try {
      await renameCategory(renameTarget, nextName);
      message.success(`已重命名为 ${nextName}`);
      if (activeCategory === renameTarget) {
        onChangeActiveCategory?.(nextName);
      }
      setRenameTarget(null);
      setRenameValue("");
      onRefresh?.();
    } catch (err) {
      message.error(err.message);
    }
  };

  const handleDeleteCategory = async (name) => {
    try {
      await deleteCategory(name);
      message.success(`已移除方向 ${name}`);
      if (activeCategory === name) {
        onChangeActiveCategory?.("__all__");
      }
      onRefresh?.();
    } catch (err) {
      message.error(err.message);
    }
  };

  const handleAiClassify = async () => {
    setAiClassifying(true);
    try {
      const res = await autoClassifyAll(false);
      message.success(`AI 归类完成，已为 ${res.classified_count || 0} 篇补充方向标签`);
      onRefresh?.();
    } catch (err) {
      message.error(err.message);
    } finally {
      setAiClassifying(false);
    }
  };

  const handleUploadSubmit = async () => {
    if (!uploadFile) {
      message.warning("请先选择 PDF 文件");
      return;
    }
    setUploading(true);
    try {
      const res = await uploadPaper({
        file: uploadFile,
        title: uploadMeta.title.trim(),
        authors: uploadMeta.authors.trim(),
        venue: uploadMeta.venue.trim(),
        year: uploadMeta.year.trim(),
        categories: uploadMeta.categories.join(","),
        overwrite: uploadMeta.overwrite,
      });
      if (res.status === "skipped") {
        message.warning(res.duplicate_reason || `检测到重复论文《${res.title}》，已跳过重复入库`);
      } else {
        message.success(`《${res.title}》入库完成（新增 ${res.chunks_added} 个文本/表格切片）`);
      }
      setUploadOpen(false);
      setUploadFile(null);
      setUploadMeta({
        title: "",
        authors: "",
        venue: "",
        year: "",
        categories: [],
        overwrite: false,
      });
      onRefresh?.();
    } catch (err) {
      message.error(err.message);
    } finally {
      setUploading(false);
    }
  };

  const handleSavePaperCategories = async (paperId) => {
    setSavingCats(true);
    try {
      await updatePaperCategories(paperId, draftCategories, false);
      message.success("研究方向标签已更新");
      setEditingPaperId(null);
      onRefresh?.();
    } catch (err) {
      message.error(err.message);
    } finally {
      setSavingCats(false);
    }
  };

  const handleDeletePaper = async (paperId) => {
    try {
      await deletePaper(paperId, false);
      onChangeSelectedPaperIds(selectedPaperIds.filter((id) => id !== paperId));
      onPaperDeleted?.(paperId);
      message.success("已从知识库移除");
      onRefresh?.();
    } catch (err) {
      message.error(err.message);
    }
  };

  const handleExportBibtex = async () => {
    setExportingBib(true);
    try {
      const res = await exportBibtex({
        paper_ids: selectedPaperIds.length > 0 ? selectedPaperIds : null,
        category:
          selectedPaperIds.length === 0 && activeCategory !== "__all__" ? activeCategory : null,
      });
      if (!res.bibtex) {
        message.info("当前筛选范围内没有可导出的论文");
        return;
      }
      const blob = new Blob([res.bibtex], { type: "text/plain;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download =
        activeCategory && activeCategory !== "__all__"
          ? `papers_${activeCategory}.bib`
          : "papers_library.bib";
      a.click();
      URL.revokeObjectURL(url);
      message.success(`已导出 ${res.count} 篇论文的 BibTeX 引文`);
    } catch (err) {
      message.error(err.message);
    } finally {
      setExportingBib(false);
    }
  };

  return (
    <div className={`sidebar-container ${isResizingDir ? "is-resizing-v" : ""}`}>
      {/* 研究方向多对多目录 */}
      <div className="sidebar-section-header">
        <span className="sidebar-section-title">研究方向</span>
        <Space size={4}>
          <Tooltip title="创建新研究方向">
            <Button
              size="small"
              type="text"
              icon={<PlusOutlined />}
              onClick={() => setNewCatOpen(true)}
            >
              新建
            </Button>
          </Tooltip>
          <Tooltip title="为未分类文献自动分配研究方向">
            <Button
              size="small"
              type="text"
              icon={<RobotOutlined />}
              loading={aiClassifying}
              onClick={handleAiClassify}
            >
              AI 归类
            </Button>
          </Tooltip>
        </Space>
      </div>

      <div className="direction-list" style={{ height: dirHeight }}>
        <div
          className={`direction-item ${activeCategory === "__all__" ? "active" : ""}`}
          onClick={() => onChangeActiveCategory?.("__all__")}
        >
          <span className="direction-item-label">
            <FolderOpenOutlined style={{ color: "#2563eb" }} />
            <span>全部文献</span>
          </span>
          <span className="direction-count">{allTotal}</span>
        </div>

        {categories.map((cat) => {
          const isActive = activeCategory === cat.name;
          return (
            <div
              key={cat.name}
              className={`direction-item ${isActive ? "active" : ""}`}
              onClick={() => onChangeActiveCategory?.(cat.name)}
            >
              <span className="direction-item-label">
                {isActive ? (
                  <FolderOpenOutlined style={{ color: "#2563eb" }} />
                ) : (
                  <FolderOutlined style={{ color: "#64748b" }} />
                )}
                <span className="direction-name-text" title={cat.name}>
                  {cat.name}
                </span>
              </span>

              <span className="direction-actions">
                <span className="direction-count">{cat.count}</span>
                <span
                  className="direction-hover-btns"
                  onClick={(e) => e.stopPropagation()}
                >
                  <Tooltip title="重命名">
                    <EditOutlined
                      className="dir-icon-btn"
                      onClick={() => {
                        setRenameTarget(cat.name);
                        setRenameValue(cat.name);
                      }}
                    />
                  </Tooltip>
                  <Popconfirm
                    title={`确定移除方向“${cat.name}”吗？`}
                    description="仅移除分类标签，不会删除文献原文"
                    onConfirm={() => handleDeleteCategory(cat.name)}
                    okText="移除"
                    cancelText="取消"
                  >
                    <DeleteOutlined className="dir-icon-btn danger" />
                  </Popconfirm>
                </span>
              </span>
            </div>
          );
        })}
      </div>

      <div
        className={`split-resizer-v ${isResizingDir ? "active" : ""}`}
        onMouseDown={startDirResize}
        title="上下拖动调整研究方向与文献列表高度"
      />

      {/* 文献操作与检索工具条 */}
      <div className="sidebar-papers-toolbar">
        <div className="sidebar-section-header" style={{ padding: 0, marginBottom: 8 }}>
          <span className="sidebar-section-title">
            {activeCategory === "__all__" ? "全部文献" : activeCategory}（{filteredPapers.length}）
          </span>
          <Space size={4}>
            <Tooltip title="刷新">
              <Button
                size="small"
                type="text"
                icon={<ReloadOutlined />}
                loading={loading}
                onClick={onRefresh}
              />
            </Tooltip>
            <Tooltip title="导出 BibTeX 引文">
              <Button
                size="small"
                type="text"
                icon={<ExportOutlined />}
                loading={exportingBib}
                onClick={handleExportBibtex}
              >
                .bib
              </Button>
            </Tooltip>
            <Button
              size="small"
              type="primary"
              ghost
              icon={<UploadOutlined />}
              onClick={() => setUploadOpen(true)}
            >
              上传
            </Button>
          </Space>
        </div>

        <Input
          allowClear
          size="small"
          prefix={<SearchOutlined style={{ color: "#94a3b8" }} />}
          placeholder="搜索标题、作者、期刊或方向..."
          value={searchText}
          onChange={(e) => setSearchText(e.target.value)}
        />

        {selectedPaperIds.length > 0 && (
          <div className="selected-scope-hint">
            <Text style={{ fontSize: 12, color: "#1d4ed8" }}>
              已勾选 {selectedPaperIds.length} 篇用于精读问答
            </Text>
            <Space size={4}>
              <Button
                size="small"
                type="link"
                style={{ padding: 0, height: "auto", fontSize: 12 }}
                onClick={() => onSaveToZotero?.(selectedPaperIds)}
              >
                存 Zotero
              </Button>
              <Button
                size="small"
                type="link"
                style={{ padding: 0, height: "auto", fontSize: 12 }}
                onClick={() => onChangeSelectedPaperIds([])}
              >
                清空
              </Button>
            </Space>
          </div>
        )}
      </div>

      {/* 论文卡片列表 */}
      <div className="paper-list-scroll">
        {filteredPapers.length === 0 ? (
          <Empty
            image={Empty.PRESENTED_IMAGE_SIMPLE}
            description="当前条件下暂无匹配文献"
            style={{ marginTop: 28 }}
          />
        ) : (
          filteredPapers.map((p) => {
            const isChecked = selectedPaperIds.includes(p.paper_id);
            const isNew = newPaperSet.has(p.paper_id);
            return (
              <div
                key={p.paper_id}
                className={`paper-card ${isChecked ? "checked" : ""} ${isNew ? "is-new" : ""}`}
                onClick={() => {
                  if (isNew) onDismissNewPaper?.(p.paper_id);
                }}
              >
                <div className="paper-card-top">
                  <Checkbox
                    checked={isChecked}
                    onChange={(e) => toggleCheck(p.paper_id, e.target.checked)}
                  />
                  <span
                    className="paper-card-title"
                    title={p.title}
                    onClick={() => onPreviewPaper?.(p)}
                  >
                    {p.title}
                  </span>
                  {isNew && <span className="new-paper-pill">新入库</span>}
                </div>

                <div className="paper-card-meta-line">
                  <UserOutlined className="meta-icon" />
                  <span className="meta-text" title={p.authors || "未知作者"}>
                    {p.authors || "未知作者"}
                  </span>
                </div>

                <div className="paper-card-meta-line">
                  <BookOutlined className="meta-icon" style={{ color: "#2563eb" }} />
                  <span className="meta-text" title={p.venue || "未知期刊/会议"}>
                    {p.venue || "未知期刊/会议"}
                    {p.year ? ` · ${p.year}` : ""}
                  </span>
                </div>

                <div className="paper-card-tags">
                  {p.table_chunk_count > 0 && (
                    <span className="table-pill">
                      <TableOutlined style={{ marginRight: 3 }} />
                      含 {p.table_chunk_count} 表格
                    </span>
                  )}

                  {(p.categories || []).map((cat) => (
                    <span
                      key={cat}
                      className="dir-pill clickable"
                      title={`点击筛选“${cat}”方向`}
                      onClick={() => onChangeActiveCategory?.(cat)}
                    >
                      {cat}
                    </span>
                  ))}

                  <Popover
                    trigger="click"
                    open={editingPaperId === p.paper_id}
                    onOpenChange={(open) => {
                      if (open) {
                        setEditingPaperId(p.paper_id);
                        setDraftCategories(p.categories || []);
                      } else {
                        setEditingPaperId(null);
                      }
                    }}
                    title="管理论文研究方向（可多选或输入新标签）"
                    content={
                      <div style={{ width: 260 }}>
                        <Select
                          mode="tags"
                          style={{ width: "100%", marginBottom: 10 }}
                          placeholder="选择或输入方向名后回车"
                          value={draftCategories}
                          onChange={setDraftCategories}
                          options={allCategoryNames.map((n) => ({ label: n, value: n }))}
                        />
                        <div style={{ display: "flex", justifyContent: "flex-end", gap: 6 }}>
                          <Button size="small" onClick={() => setEditingPaperId(null)}>
                            取消
                          </Button>
                          <Button
                            size="small"
                            type="primary"
                            loading={savingCats}
                            onClick={() => handleSavePaperCategories(p.paper_id)}
                          >
                            保存
                          </Button>
                        </div>
                      </div>
                    }
                  >
                    <button type="button" className="dir-pill-add">
                      <TagOutlined style={{ marginRight: 3 }} />
                      方向
                    </button>
                  </Popover>
                </div>

                <div className="paper-card-actions">
                  <Button
                    type="text"
                    size="small"
                    icon={<FilePdfOutlined />}
                    disabled={!p.pdf_available}
                    onClick={() => onPreviewPaper?.(p)}
                  >
                    预览
                  </Button>
                  <Button
                    type="text"
                    size="small"
                    icon={<CloudUploadOutlined />}
                    onClick={() => onSaveToZotero?.([p.paper_id])}
                  >
                    Zotero
                  </Button>
                  <Popconfirm
                    title="确定从知识库移除该文献吗？"
                    onConfirm={() => handleDeletePaper(p.paper_id)}
                    okText="移除"
                    cancelText="取消"
                  >
                    <Button type="text" size="small" danger icon={<DeleteOutlined />} />
                  </Popconfirm>
                </div>
              </div>
            );
          })
        )}
      </div>

      {/* 新建研究方向 Modal */}
      <Modal
        title="新建研究方向"
        open={newCatOpen}
        onOk={handleCreateCategory}
        onCancel={() => setNewCatOpen(false)}
        okText="创建"
        cancelText="取消"
        width={380}
      >
        <Input
          autoFocus
          placeholder="例如：射频指纹识别、开放集识别、域自适应"
          value={newCatName}
          onChange={(e) => setNewCatName(e.target.value)}
          onPressEnter={handleCreateCategory}
        />
      </Modal>

      {/* 重命名方向 Modal */}
      <Modal
        title={`重命名方向：${renameTarget || ""}`}
        open={Boolean(renameTarget)}
        onOk={handleRenameCategory}
        onCancel={() => setRenameTarget(null)}
        okText="保存"
        cancelText="取消"
        width={380}
      >
        <Input
          autoFocus
          value={renameValue}
          onChange={(e) => setRenameValue(e.target.value)}
          onPressEnter={handleRenameCategory}
        />
      </Modal>

      {/* 上传 PDF Modal */}
      <Modal
        title="上传 PDF 文献到知识库"
        open={uploadOpen}
        onOk={handleUploadSubmit}
        confirmLoading={uploading}
        onCancel={() => setUploadOpen(false)}
        okText="解析并入库"
        cancelText="取消"
        width={480}
      >
        <div className="upload-modal-form">
          <Upload.Dragger
            accept=".pdf"
            maxCount={1}
            beforeUpload={(file) => {
              setUploadFile(file);
              return false;
            }}
            onRemove={() => setUploadFile(null)}
            fileList={uploadFile ? [uploadFile] : []}
          >
            <p className="ant-upload-drag-icon">
              <UploadOutlined style={{ color: "#2563eb" }} />
            </p>
            <p className="ant-upload-text">点击或拖拽论文 PDF 到此处</p>
            <p className="ant-upload-hint">支持自动提取正文、实验表格及元信息，并自动去重</p>
          </Upload.Dragger>

          <Input
            placeholder="论文标题（留空将自动从 PDF 提取）"
            value={uploadMeta.title}
            onChange={(e) => setUploadMeta((m) => ({ ...m, title: e.target.value }))}
          />
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
            <Input
              placeholder="作者（如 Zhang et al.）"
              value={uploadMeta.authors}
              onChange={(e) => setUploadMeta((m) => ({ ...m, authors: e.target.value }))}
            />
            <Input
              placeholder="年份（如 2024）"
              value={uploadMeta.year}
              onChange={(e) => setUploadMeta((m) => ({ ...m, year: e.target.value }))}
            />
          </div>
          <Input
            placeholder="期刊 / 会议名称（如 IEEE TIFS, CVPR）"
            value={uploadMeta.venue}
            onChange={(e) => setUploadMeta((m) => ({ ...m, venue: e.target.value }))}
          />
          <Select
            mode="tags"
            placeholder="归属研究方向（可多选或输入后回车，留空由 AI 归类）"
            value={uploadMeta.categories}
            onChange={(vals) => setUploadMeta((m) => ({ ...m, categories: vals }))}
            options={allCategoryNames.map((n) => ({ label: n, value: n }))}
          />
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
            <Text type="secondary" style={{ fontSize: 12 }}>
              若知识库已存在相同文献，强制覆盖重解析
            </Text>
            <Switch
              size="small"
              checked={uploadMeta.overwrite}
              onChange={(val) => setUploadMeta((m) => ({ ...m, overwrite: val }))}
            />
          </div>
        </div>
      </Modal>
    </div>
  );
}
