"""第 6 步：FastAPI 后端服务入口。

启动方式（任选其一）：
1. 在 VS Code 中打开本文件，直接点击右上角 ▶ 运行 Python 文件；
2. 或在 backend 目录下运行：uvicorn main:app --reload

启动后访问 http://127.0.0.1:8000/docs 即可在浏览器中可视化测试全部接口。
"""

import json
import sys
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

# 保证在任何目录运行 main.py 时都能正确导入 core.*
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from core.agent_graph import run_research_agent, stream_research_agent
from core.category_manager import (
    auto_classify_papers,
    create_category,
    delete_category,
    list_categories,
    normalize_category_name,
    rename_category,
    set_paper_categories,
)
from core.config import PDF_DIR
from core.history_manager import (
    clear_chat_records,
    delete_chat_record,
    delete_research_record,
    get_research_record,
    list_chat_records,
    list_research_records,
    save_chat_record,
    save_research_record,
)
from core.pdf_parser import make_paper_id
from core.vector_store import (
    delete_paper,
    get_vector_store,
    index_pdf,
    list_indexed_papers,
    query_with_citations,
)
from core.zotero_client import (
    check_zotero_status,
    export_papers_bibtex,
    list_zotero_local_items,
    save_papers_to_zotero,
)

app = FastAPI(
    title="AI 科研论文研究助手 API",
    description="基于 Agent 与 RAG 的科研文献智能检索与分析平台后端服务（支持本地知识库管理、PDF 预览、引用溯源问答与 LangGraph 流式科研报告生成）",
    version="0.2.0",
)

# 允许第 7 步的 React 前端（默认 5173/3000 端口）跨域访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    """文献问答请求体。"""

    question: str = Field(..., min_length=1, description="要询问的科研问题（支持中文提问）")
    top_k: int = Field(default=12, ge=1, le=30, description="检索参考的原文片段数量")
    paper_ids: list[str] | None = Field(
        default=None,
        description="限定检索的论文 paper_id 列表；不传或传空则在整个本地知识库中跨论文检索",
    )
    categories: list[str] | None = Field(
        default=None,
        description="可选：限定在指定研究方向（可传多个方向）下的论文范围内提问",
    )
    scope_label: str | None = Field(
        default=None,
        description="可选：前端展示的作用域标签",
    )


class ResearchRequest(BaseModel):
    """LangGraph 自动科研调研请求体。"""

    topic: str = Field(..., min_length=2, description="研究需求描述（如：近年来基于深度学习的射频指纹识别跨域泛化方法，5篇）")
    max_papers: int = Field(default=3, ge=1, le=12, description="默认目标精读论文数量（若提问中已写明如‘5篇’，将自动以提问为准）")
    max_iterations: int = Field(default=2, ge=1, le=3, description="证据收集与自检反思的最大循环轮次")
    use_online_search: bool = Field(
        default=True,
        description="是否联网搜索 arXiv 新论文；若设为 False，则仅基于本地知识库已有论文生成综述报告",
    )
    min_score: int = Field(
        default=7,
        ge=4,
        le=9,
        description="相关性筛选严格度门槛（7=严格，6=适中，5=宽松）",
    )


class CategoryCreateRequest(BaseModel):
    """新建研究方向分类请求体。"""

    name: str = Field(..., min_length=1, description="研究方向名称（如：射频指纹识别）")


class CategoryRenameRequest(BaseModel):
    """重命名研究方向请求体。"""

    new_name: str = Field(..., min_length=1, description="新的研究方向名称")


class PaperCategoriesUpdateRequest(BaseModel):
    """更新单篇论文多方向标签请求体。"""

    categories: list[str] = Field(default_factory=list, description="该论文所属的研究方向列表（支持多选）")
    append: bool = Field(default=False, description="True 表示追加方向；False 表示覆盖为当前列表")


class AutoClassifyRequest(BaseModel):
    """AI 批量自动按方向归类请求体。"""

    overwrite: bool = Field(default=False, description="是否覆盖已有手工/历史分类；默认仅对未分类论文归类")


class ZoteroSaveRequest(BaseModel):
    """通过 Zotero 桌面端 127.0.0.1:23119 一键保存论文请求体。"""

    paper_ids: list[str] | None = Field(default=None, description="从本地知识库挑选要存入 Zotero 的 paper_id 列表")
    papers: list[dict[str, Any]] | None = Field(default=None, description="可选：直接传入论文元数据列表（如刚调研完的新论文）")
    target_collection_id: str | None = Field(default=None, description="可选：Zotero 目标分类 ID；不传则自动匹配同名分类或存入当前选中分类")
    extra_tags: list[str] | None = Field(default=None, description="可选：附加写入 Zotero 的额外标签")


class BibtexExportRequest(BaseModel):
    """导出标准 BibTeX 引文请求体。"""

    paper_ids: list[str] | None = Field(default=None, description="指定导出哪些 paper_id；不传则按 category 或全部导出")
    category: str | None = Field(default=None, description="可选：按指定研究方向导出该方向全部论文的 BibTeX")


def _format_sse(payload: dict[str, Any]) -> str:
    """将字典序列化为标准 SSE (Server-Sent Events) 数据行。"""
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.get("/api/health", summary="健康检查")
def health_check() -> dict[str, str]:
    """确认 FastAPI 后端服务已正常启动。"""
    return {"status": "ok", "message": "后端服务运行正常"}


@app.get("/api/papers", summary="获取本地知识库论文列表")
def get_papers(category: str | None = None) -> dict[str, Any]:
    """查询 ChromaDB 本地知识库论文（支持按研究方向过滤），同时返回全部方向分类统计。"""
    all_papers = list_indexed_papers()
    active_ids = {p["paper_id"] for p in all_papers}

    papers = list_indexed_papers(category=category) if category else all_papers
    enriched: list[dict[str, Any]] = []
    for paper in papers:
        item = dict(paper)
        source_file = str(item.get("source_file") or "")
        pdf_exists = bool(source_file and (PDF_DIR / source_file).is_file())
        item["pdf_available"] = pdf_exists
        item["pdf_url"] = f"/api/pdfs/{source_file}" if pdf_exists else ""
        enriched.append(item)

    return {
        "total": len(enriched),
        "all_total": len(all_papers),
        "papers": enriched,
        "categories": list_categories(active_paper_ids=active_ids),
    }


@app.post("/api/papers/upload", summary="手动上传本地 PDF 并入库")
async def upload_paper(
    file: UploadFile = File(..., description="本地英文或中文论文 PDF 文件"),
    title: str = Form(default="", description="可选：手动指定论文标题，留空则自动从 PDF 提取"),
    authors: str = Form(default="", description="可选：作者信息"),
    year: str = Form(default="", description="可选：发表年份"),
    venue: str = Form(default="", description="可选：发表期刊或会议名称（留空则尝试自动检索补全）"),
    categories: str = Form(default="", description="可选：逗号分隔的多个研究方向（留空则由 AI 自动归类 1~3 个方向）"),
    overwrite: bool = Form(default=False, description="若知识库已有同名论文，是否覆盖重解析"),
) -> dict[str, Any]:
    """上传本地 PDF（如校园网下载的闭源顶会论文）到 data/pdfs/ 并解析存入 ChromaDB。"""
    filename = file.filename or "uploaded_paper.pdf"
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="仅支持上传 .pdf 格式的文件")

    content = await file.read()
    if len(content) < 16 or not content.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="上传的文件不是有效的 PDF（缺少 %PDF 文件头）")

    pid = make_paper_id(filename)
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    saved_path = PDF_DIR / f"{pid}.pdf"
    saved_path.write_bytes(content)

    cat_list = [
        normalize_category_name(c)
        for c in categories.replace("，", ",").split(",")
        if normalize_category_name(c)
    ]

    result = await run_in_threadpool(
        index_pdf,
        pdf_path=saved_path,
        paper_id=pid,
        paper_title=title.strip() or None,
        authors=authors.strip(),
        year=year.strip(),
        venue=venue.strip(),
        categories=cat_list or None,
        overwrite=overwrite,
    )
    return result


@app.delete("/api/papers/{paper_id}", summary="从知识库删除指定论文")
def remove_paper(paper_id: str, delete_file: bool = False) -> dict[str, Any]:
    """删除 ChromaDB 中指定 paper_id 的全部向量片段，可选同时删除本地 PDF 文件。"""
    deleted_chunks = delete_paper(paper_id)
    file_deleted = False

    if delete_file:
        safe_id = make_paper_id(paper_id, paper_id)
        candidate = PDF_DIR / f"{safe_id}.pdf"
        if candidate.is_file():
            candidate.unlink()
            file_deleted = True

    if deleted_chunks == 0 and not file_deleted:
        raise HTTPException(status_code=404, detail=f"知识库中未找到论文：{paper_id}")

    return {
        "paper_id": paper_id,
        "deleted_chunks": deleted_chunks,
        "file_deleted": file_deleted,
    }


@app.get("/api/pdfs/{filename}", summary="在线预览原论文 PDF")
def serve_pdf(filename: str) -> FileResponse:
    """在浏览器内嵌返回 PDF 文件，支持前端通过 #page=页码 联动跳转到引用页。"""
    pdf_root = PDF_DIR.resolve()
    target = (pdf_root / filename).resolve()
    if target.parent != pdf_root or not target.is_file():
        raise HTTPException(status_code=404, detail=f"找不到 PDF 文件：{filename}")

    return FileResponse(
        path=str(target),
        media_type="application/pdf",
        content_disposition_type="inline",
    )


@app.post("/api/chat", summary="带引用溯源的文献追问与对比")
def chat_with_papers(req: ChatRequest) -> dict[str, Any]:
    """针对本地知识库（全部、指定研究方向或选定几篇论文）提问，返回带 [Ref-x] 溯源的回答并持久化历史。"""
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="问题不能为空")

    res = query_with_citations(
        question=question,
        top_k=req.top_k,
        paper_ids=req.paper_ids or None,
        categories=req.categories or None,
    )

    derived_scope = (
        req.scope_label
        or (f"已勾选 {len(req.paper_ids)} 篇" if req.paper_ids else None)
        or (f"方向：{'、'.join(req.categories)}" if req.categories else "全部文献")
    )
    saved = save_chat_record(
        question=question,
        answer=res.get("answer", ""),
        citations=res.get("citations") or [],
        scope_label=derived_scope,
        paper_ids=req.paper_ids,
        categories=req.categories,
    )
    return {
        **res,
        "id": saved["id"],
        "created_at": saved["created_at"],
        "scope_label": saved["scope_label"],
    }


@app.get("/api/history/research", summary="获取调研报告历史列表")
def list_research_history_api(limit: int = 50) -> dict[str, Any]:
    records = list_research_records(limit=limit)
    return {"total": len(records), "records": records}


@app.get("/api/history/research/{record_id}", summary="获取单条完整调研历史记录")
def get_research_history_api(record_id: str) -> dict[str, Any]:
    record = get_research_record(record_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"未找到调研历史记录：{record_id}")
    return record


@app.delete("/api/history/research/{record_id}", summary="删除单条调研历史记录")
def delete_research_history_api(record_id: str) -> dict[str, Any]:
    deleted = delete_research_record(record_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"未找到调研历史记录：{record_id}")
    return {"id": record_id, "deleted": True}


@app.get("/api/history/chat", summary="获取精读问答历史记录")
def list_chat_history_api(limit: int = 100) -> dict[str, Any]:
    records = list_chat_records(limit=limit)
    return {"total": len(records), "records": records}


@app.delete("/api/history/chat/{record_id}", summary="删除单条精读问答记录")
def delete_chat_history_api(record_id: str) -> dict[str, Any]:
    deleted = delete_chat_record(record_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"未找到问答记录：{record_id}")
    return {"id": record_id, "deleted": True}


@app.delete("/api/history/chat", summary="清空全部精读问答历史")
def clear_chat_history_api() -> dict[str, Any]:
    cleared = clear_chat_records()
    return {"cleared": cleared}


@app.get("/api/categories", summary="获取全部研究方向分类及论文数")
def get_categories_api() -> dict[str, Any]:
    """返回所有研究方向文件夹统计（单篇交叉论文可同时计入多个方向，底层文件零冗余）。"""
    active_ids = {p["paper_id"] for p in list_indexed_papers()}
    cats = list_categories(active_paper_ids=active_ids)
    return {"total": len(cats), "categories": cats}


@app.post("/api/categories", summary="新建研究方向分类")
def create_category_api(req: CategoryCreateRequest) -> dict[str, Any]:
    try:
        return create_category(req.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.patch("/api/categories/{category_name}", summary="重命名研究方向分类")
def rename_category_api(category_name: str, req: CategoryRenameRequest) -> dict[str, Any]:
    try:
        return rename_category(category_name, req.new_name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/categories/{category_name}", summary="删除研究方向标签（不删除论文）")
def delete_category_api(category_name: str) -> dict[str, Any]:
    return delete_category(category_name)


@app.put("/api/papers/{paper_id}/categories", summary="设置或追加论文的多方向标签")
def update_paper_categories_api(
    paper_id: str,
    req: PaperCategoriesUpdateRequest,
) -> dict[str, Any]:
    """支持为一篇交叉学科论文同时绑定多个研究方向。"""
    existing_ids = {p["paper_id"] for p in list_indexed_papers()}
    if paper_id not in existing_ids:
        raise HTTPException(status_code=404, detail=f"知识库中未找到论文：{paper_id}")
    updated = set_paper_categories(paper_id, req.categories, append=req.append)
    return {"paper_id": paper_id, "categories": updated}


@app.post("/api/categories/auto-classify", summary="AI 批量按研究方向自动归类")
def auto_classify_api(req: AutoClassifyRequest) -> dict[str, Any]:
    """使用大模型自动为本地知识库中未分类（或全部）论文分配 1~3 个研究方向。"""
    papers = list_indexed_papers()
    if not papers:
        return {"classified_count": 0, "mapping": {}, "categories": []}

    # 从 ChromaDB 取每篇论文的第一段原文辅助精确归类
    store = get_vector_store()
    raw = store.get(include=["metadatas", "documents"])
    first_snippets: dict[str, str] = {}
    for meta, doc in zip(raw.get("metadatas") or [], raw.get("documents") or []):
        pid = str((meta or {}).get("paper_id") or "")
        if pid and pid not in first_snippets and doc:
            first_snippets[pid] = str(doc)[:400]

    payload = [{**p, "snippet": first_snippets.get(p["paper_id"], "")} for p in papers]
    mapping = auto_classify_papers(payload, overwrite_existing=req.overwrite)
    active_ids = {p["paper_id"] for p in papers}
    return {
        "classified_count": len(mapping),
        "mapping": mapping,
        "categories": list_categories(active_paper_ids=active_ids),
    }


@app.get("/api/zotero/status", summary="检测本机 Zotero 桌面端连接状态")
def zotero_status_api() -> dict[str, Any]:
    """检测本机 127.0.0.1:23119 Zotero Connector 与本地 API 状态。"""
    return check_zotero_status()


@app.get("/api/zotero/items", summary="读取本机 Zotero 分类与文献列表")
def zotero_items_api(collection_key: str | None = None, limit: int = 50) -> dict[str, Any]:
    """当 Zotero 开启本地通信权限后，读取其文献与本地重复检测状态。"""
    try:
        return list_zotero_local_items(collection_key=collection_key, limit=limit)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"读取本地 Zotero 失败：{exc}") from exc


@app.post("/api/zotero/save", summary="一键将论文存入 Zotero 桌面端")
def zotero_save_api(req: ZoteroSaveRequest) -> dict[str, Any]:
    """通过 Zotero 127.0.0.1:23119 接口将论文（含作者、期刊/会议、多方向标签与 PDF）存入 Zotero。"""
    target_papers: list[dict[str, Any]] = []
    if req.paper_ids:
        all_map = {p["paper_id"]: p for p in list_indexed_papers()}
        for pid in req.paper_ids:
            if pid in all_map:
                target_papers.append(all_map[pid])
    if req.papers:
        target_papers.extend(req.papers)

    if not target_papers:
        raise HTTPException(status_code=400, detail="请至少选择或传入一篇有效论文")

    try:
        return save_papers_to_zotero(
            papers=target_papers,
            target_collection_id=req.target_collection_id,
            extra_tags=req.extra_tags,
        )
    except ConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"存入 Zotero 失败：{exc}") from exc


@app.post("/api/zotero/export-bibtex", summary="导出标准 BibTeX 引文（含多方向 keywords）")
def zotero_export_bibtex_api(req: BibtexExportRequest) -> dict[str, Any]:
    """兜底导出 .bib 内容，便于随时拖入或导入 Zotero。"""
    papers = list_indexed_papers(category=req.category)
    if req.paper_ids:
        wanted = set(req.paper_ids)
        papers = [p for p in papers if p["paper_id"] in wanted]
    return {"count": len(papers), "bibtex": export_papers_bibtex(papers)}


def _build_research_result(
    state: dict[str, Any],
    topic: str,
    default_max_papers: int,
) -> dict[str, Any]:
    return {
        "topic": state.get("topic", topic),
        "requested_count": state.get("requested_count", default_max_papers),
        "count_from_prompt": state.get("count_from_prompt", False),
        "suggested_categories": state.get("suggested_categories", []),
        "actual_count": state.get("actual_count", 0),
        "is_shortfall": state.get("is_shortfall", False),
        "shortfall_notice": state.get("shortfall_notice", ""),
        "term_mappings": state.get("term_mappings", []),
        "arxiv_queries": state.get("arxiv_queries", []),
        "selected_papers": state.get("selected_papers", []),
        "indexed_papers": state.get("indexed_papers", []),
        "steps_log": state.get("steps_log", []),
        "report": state.get("report", ""),
        "citations": state.get("citations", []),
    }


@app.post("/api/research", summary="运行科研调研 Agent（同步返回完整报告）")
def run_research(req: ResearchRequest) -> dict[str, Any]:
    """输入研究需求，自动执行“术语扩展 -> arXiv 检索粗筛 -> 下载入库 -> 反思补查 -> 综述报告生成”。"""
    topic = req.topic.strip()
    if len(topic) < 2:
        raise HTTPException(status_code=400, detail="研究需求描述过短")

    state = run_research_agent(
        topic=topic,
        max_papers=req.max_papers,
        max_iterations=req.max_iterations,
        use_online_search=req.use_online_search,
        min_score=req.min_score,
        verbose=False,
    )
    result_payload = _build_research_result(state, topic, req.max_papers)
    saved = save_research_record(result_payload, min_score=req.min_score)
    result_payload["history_id"] = saved["id"]
    result_payload["created_at"] = saved["created_at"]
    return result_payload


@app.post("/api/research/stream", summary="SSE 流式运行科研调研 Agent")
def stream_research(req: ResearchRequest) -> StreamingResponse:
    """通过 SSE 实时向前端推送 Agent 当前执行节点、筛选结果与最终研究报告。"""
    topic = req.topic.strip()
    if len(topic) < 2:
        raise HTTPException(status_code=400, detail="研究需求描述过短")

    def event_generator():
        yield _format_sse({"type": "start", "topic": topic})
        final_state: dict[str, Any] = {}
        try:
            for node_name, _, merged_state in stream_research_agent(
                topic=topic,
                max_papers=req.max_papers,
                max_iterations=req.max_iterations,
                use_online_search=req.use_online_search,
                min_score=req.min_score,
            ):
                final_state = merged_state
                yield _format_sse(
                    {
                        "type": "step",
                        "node": node_name,
                        "steps_log": merged_state.get("steps_log", []),
                        "requested_count": merged_state.get("requested_count"),
                        "count_from_prompt": merged_state.get("count_from_prompt", False),
                        "suggested_categories": merged_state.get("suggested_categories", []),
                        "actual_count": merged_state.get("actual_count"),
                        "is_shortfall": merged_state.get("is_shortfall", False),
                        "shortfall_notice": merged_state.get("shortfall_notice", ""),
                        "term_mappings": merged_state.get("term_mappings", []),
                        "arxiv_queries": merged_state.get("arxiv_queries", []),
                        "selected_papers": merged_state.get("selected_papers", []),
                        "iteration": merged_state.get("iteration", 0),
                    }
                )

            result_payload = _build_research_result(final_state, topic, req.max_papers)
            saved = save_research_record(result_payload, min_score=req.min_score)
            result_payload["history_id"] = saved["id"]
            result_payload["created_at"] = saved["created_at"]

            yield _format_sse(
                {
                    "type": "done",
                    "result": result_payload,
                }
            )
        except Exception as exc:
            yield _format_sse({"type": "error", "message": str(exc)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


FRONTEND_DIST_DIR = BACKEND_DIR.parent / "frontend" / "dist"
if (FRONTEND_DIST_DIR / "assets").is_dir():
    app.mount(
        "/assets",
        StaticFiles(directory=str(FRONTEND_DIST_DIR / "assets")),
        name="frontend-assets",
    )

if (FRONTEND_DIST_DIR / "index.html").is_file():
    _DIST_ROOT = FRONTEND_DIST_DIR.resolve()

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_frontend(full_path: str) -> FileResponse:
        """生产或 Docker 模式下由 FastAPI 单端口托管前端静态资源。"""
        if full_path == "api" or full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        if full_path:
            candidate = (_DIST_ROOT / full_path).resolve()
            if candidate.is_relative_to(_DIST_ROOT) and candidate.is_file():
                return FileResponse(str(candidate))
        return FileResponse(str(_DIST_ROOT / "index.html"))


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        app_dir=str(BACKEND_DIR),
    )
