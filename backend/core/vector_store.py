"""第 3 步：ChromaDB 本地向量知识库存储与带引用溯源问答模块。

核心能力：
1. 将 parse_pdf_to_chunks 解析出的文本块通过阿里云百炼向量模型存入本地 ChromaDB（自动去重）。
2. 查询本地知识库已收录论文列表、删除指定论文。
3. 检索相关原文片段时分配唯一短编号 [Ref-1], [Ref-2]...，强约束大模型只能基于原文作答并标注编号，
   彻底避免模型张冠李戴或编造页码，前端/终端可据此直接溯源到原论文、章节与页码。
"""

import re
import sys
import time
from pathlib import Path
from typing import Any

# 保证在 VS Code 中直接点击 ▶ 运行本文件时能正确导入 core.*
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from langchain_chroma import Chroma
from langchain_core.documents import Document

from core.category_manager import (
    UNCATEGORIZED_LABEL,
    auto_classify_single_paper,
    get_paper_categories,
    get_paper_ids_by_categories,
    remove_paper_from_categories,
    set_paper_categories,
)
from core.config import CHROMA_DIR, PDF_DIR
from core.llm import get_embeddings, get_llm
from core.pdf_parser import create_demo_pdf_if_empty, make_paper_id, parse_pdf_to_chunks

COLLECTION_NAME = "research_papers"


def get_vector_store() -> Chroma:
    """获取或初始化本地持久化的 ChromaDB 向量集合。"""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )


_ARXIV_BASE_RE = re.compile(r"^(\d{4}\.\d{4,5})(?:v\d+)?$")


def _base_arxiv_id(paper_id: str) -> str:
    """提取不带版本号的 arXiv 主编号（如 2401.06521v2 -> 2401.06521）。"""
    m = _ARXIV_BASE_RE.match(str(paper_id or "").strip())
    return m.group(1) if m else ""


def _norm_title(title: str) -> str:
    """标题归一化（小写并移除标点与空格），用于跨来源同名论文判重。"""
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", str(title or "").lower())


def find_existing_paper(paper_id: str = "", title: str = "") -> dict[str, Any] | None:
    """三重判重：1) 精确 paper_id 相同；2) 同 arXiv 主编号跨版本；3) 归一化标题相同。"""
    pid = str(paper_id or "").strip()
    base_id = _base_arxiv_id(pid)
    norm_t = _norm_title(title)

    papers = list_indexed_papers()
    for p in papers:
        if pid and p["paper_id"] == pid:
            return {**p, "duplicate_reason": "paper_id 完全一致"}
        if base_id and _base_arxiv_id(p["paper_id"]) == base_id:
            return {**p, "duplicate_reason": f"arXiv 主编号一致 ({base_id})"}
        if len(norm_t) >= 12 and _norm_title(p["title"]) == norm_t:
            return {**p, "duplicate_reason": "论文标题完全一致"}
    return None


def has_paper(paper_id: str, title: str = "") -> bool:
    """判断论文是否已在向量库中（支持三重判重）。"""
    return find_existing_paper(paper_id=paper_id, title=title) is not None


def delete_paper(paper_id: str) -> int:
    """从向量库中删除指定论文的所有文本块并清理分类标签，返回删除条数。"""
    store = get_vector_store()
    existing = store.get(where={"paper_id": paper_id})
    ids = existing.get("ids") or []
    if ids:
        store.delete(ids=ids)
    remove_paper_from_categories(paper_id)
    return len(ids)


def add_paper_chunks(docs: list[Document]) -> int:
    """将带元数据的文本块写入 ChromaDB，返回写入条数。"""
    if not docs:
        return 0
    store = get_vector_store()
    ids = [str(doc.metadata["chunk_id"]) for doc in docs]
    store.add_documents(documents=docs, ids=ids)
    return len(docs)


def index_pdf(
    pdf_path: str | Path,
    paper_id: str | None = None,
    paper_title: str | None = None,
    authors: str = "",
    year: str = "",
    venue: str = "",
    categories: list[str] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """一键完成“三重去重检查 -> PDF 解析 -> 向量化入库 -> 多方向自动归类”。"""
    path = Path(pdf_path)
    pid = make_paper_id(path, paper_id)

    existing = find_existing_paper(paper_id=pid, title=paper_title or "")
    if existing:
        existing_id = existing["paper_id"]
        if not overwrite:
            if categories:
                set_paper_categories(existing_id, categories, append=True)
            return {
                "paper_id": existing_id,
                "title": existing["title"],
                "authors": existing["authors"],
                "year": existing["year"],
                "venue": existing["venue"],
                "categories": get_paper_categories(existing_id),
                "status": "skipped",
                "duplicate_reason": existing.get("duplicate_reason", "已在知识库中"),
                "chunks_added": 0,
                "source_file": existing.get("source_file") or path.name,
            }
        delete_paper(existing_id)

    docs = parse_pdf_to_chunks(
        pdf_path=path,
        paper_id=pid,
        paper_title=paper_title,
        authors=authors,
        year=year,
        venue=venue,
    )
    added = add_paper_chunks(docs)
    first_meta = docs[0].metadata if docs else {}
    resolved_title = str(first_meta.get("title") or path.stem)
    resolved_venue = str(first_meta.get("venue") or "")

    if categories:
        assigned_cats = set_paper_categories(pid, categories, append=True)
    else:
        snippet = docs[0].page_content[:500] if docs else ""
        assigned_cats = auto_classify_single_paper(
            paper_id=pid,
            title=resolved_title,
            snippet=snippet,
            venue=resolved_venue,
        )

    return {
        "paper_id": pid,
        "title": resolved_title,
        "authors": first_meta.get("authors", ""),
        "year": first_meta.get("year", ""),
        "venue": resolved_venue,
        "categories": assigned_cats,
        "status": "indexed",
        "chunks_added": added,
        "page_count": first_meta.get("page_count", 0),
        "source_file": path.name,
    }


def list_indexed_papers(category: str | None = None) -> list[dict[str, Any]]:
    """汇总本地 ChromaDB 知识库论文清单（含多方向分类标签，支持按单个方向过滤）。"""
    store = get_vector_store()
    data = store.get(include=["metadatas"])
    metadatas = data.get("metadatas") or []

    papers_map: dict[str, dict[str, Any]] = {}
    for meta in metadatas:
        if not meta:
            continue
        pid = str(meta.get("paper_id") or "")
        if not pid:
            continue
        if pid not in papers_map:
            papers_map[pid] = {
                "paper_id": pid,
                "title": str(meta.get("title") or pid),
                "authors": str(meta.get("authors") or "未知作者"),
                "year": str(meta.get("year") or ""),
                "venue": str(meta.get("venue") or "arXiv Preprint"),
                "categories": get_paper_categories(pid),
                "source_file": str(meta.get("source_file") or ""),
                "page_count": int(meta.get("page_count") or 0),
                "chunk_count": 0,
                "table_chunk_count": 0,
            }
        papers_map[pid]["chunk_count"] += 1
        if meta.get("chunk_type") == "table":
            papers_map[pid]["table_chunk_count"] += 1

    papers = list(papers_map.values())
    if category and category.strip():
        target = category.strip()
        if target == UNCATEGORIZED_LABEL:
            papers = [p for p in papers if not p["categories"]]
        else:
            papers = [p for p in papers if target in p["categories"]]

    return sorted(papers, key=lambda x: x["title"].lower())


def _informative_length(text: str) -> int:
    """计算去掉 HTML 图片占位注释与空白后的有效字符长度，过滤页眉/图注碎片。"""
    cleaned = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL).strip()
    return len(cleaned)


_TABLE_QUERY_RE = re.compile(
    r"表|数据|指标|准确率|实验|结果|对比|消融|table|metric|accuracy|dataset|result|benchmark|auroc|oscr|f1|flops|params",
    re.IGNORECASE,
)
_REF_HEADING_RE = re.compile(
    r"(?im)^(?:#+\s*)?(?:\*\*|__)?(?:references|bibliography)(?:\*\*|__)?\s*$"
)
_REF_NUMBERED_RE = re.compile(r"(?:^|\n|\s)\[\d{1,3}\]\s+[A-Z][a-zA-Z.'-]{1,}")
_REF_BIB_SIGNALS_RE = re.compile(
    r"\b(?:vol\.|no\.|pp\.|doi:|arxiv:\d{4}\.\d{4,5}|proc\.|ieee\s+trans\.|in\s+proceedings|trans\.)\b",
    re.IGNORECASE,
)
_REF_AUTHOR_INITIAL_RE = re.compile(r"\b[A-Z][a-z]+,\s+[A-Z]\.")
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")


def _looks_like_references(text: str, section: str = "", chunk_type: str = "text") -> bool:
    """识别并过滤未正确打标或漏标章节名的参考文献列表片段（存量已入库文献同样生效）。"""
    if chunk_type == "table":
        return False
    if section == "References":
        return True
    if not text:
        return False
    if _REF_HEADING_RE.search(text):
        return True

    years = len(_YEAR_RE.findall(text))
    if len(_REF_NUMBERED_RE.findall(text)) >= 2 and years >= 2:
        return True
    if len(_REF_BIB_SIGNALS_RE.findall(text)) >= 3 and years >= 3:
        return True
    if len(_REF_AUTHOR_INITIAL_RE.findall(text)) >= 4 and years >= 3:
        return True
    return False


def retrieve_evidence(
    query: str,
    top_k: int = 5,
    paper_ids: list[str] | None = None,
    exclude_references: bool = True,
    max_per_paper: int | None = None,
    force_tables: bool = False,
    ensure_each_paper: bool = False,
) -> list[dict[str, Any]]:
    """从向量库双通道检索论文片段：实验类问题优先保底召回表格块，再补齐正文片段。"""
    store = get_vector_store()

    where_filter: dict[str, Any] | None = None
    if paper_ids:
        where_filter = (
            {"paper_id": paper_ids[0]}
            if len(paper_ids) == 1
            else {"paper_id": {"$in": paper_ids}}
        )

    # 单篇精读时不限每篇条数；多论文对比时默认每篇最多取 2 条，避免单篇刷屏
    if max_per_paper is not None:
        effective_cap = max_per_paper
    elif paper_ids and len(paper_ids) == 1:
        effective_cap = top_k
    else:
        effective_cap = 2

    selected: list[tuple[Document, float]] = []
    seen_chunk_keys: set[str] = set()
    per_paper_count: dict[str, int] = {}

    def _chunk_key(doc: Document) -> str:
        return str(doc.metadata.get("chunk_id") or f"{doc.metadata.get('paper_id')}_{doc.page_content[:80]}")

    # 通道 A：当问题涉及实验数据/指标/对比时，单独从 chunk_type="table" 通道保底召回表格块
    wants_tables = force_tables or bool(_TABLE_QUERY_RE.search(query))
    if wants_tables:
        table_filter: dict[str, Any] = (
            {"$and": [{"chunk_type": "table"}, where_filter]}
            if where_filter
            else {"chunk_type": "table"}
        )
        table_quota = min(3, max(2, top_k // 2))
        try:
            table_hits = store.similarity_search_with_score(
                query=query,
                k=max(top_k * 3, 12),
                filter=table_filter,
            )
            for doc, distance in table_hits:
                pid = str(doc.metadata.get("paper_id") or "")
                ck = _chunk_key(doc)
                if ck in seen_chunk_keys or per_paper_count.get(pid, 0) >= effective_cap:
                    continue
                selected.append((doc, distance))
                seen_chunk_keys.add(ck)
                per_paper_count[pid] = per_paper_count.get(pid, 0) + 1
                if len(selected) >= table_quota:
                    break
        except Exception:
            pass

    # 通道 B：常规语义检索补足剩余名额（过滤参考文献与短页眉噪音）
    fetch_k = max(top_k * 6, 36)
    raw_results = store.similarity_search_with_score(
        query=query,
        k=fetch_k,
        filter=where_filter,
    )

    candidates = [
        item
        for item in raw_results
        if (
            not exclude_references
            or not _looks_like_references(
                item[0].page_content,
                str(item[0].metadata.get("section") or ""),
                str(item[0].metadata.get("chunk_type") or "text"),
            )
        )
        and (_informative_length(item[0].page_content) >= 120 or item[0].metadata.get("chunk_type") == "table")
    ]
    if not candidates:
        candidates = raw_results

    for doc, distance in candidates:
        if len(selected) >= top_k:
            break
        pid = str(doc.metadata.get("paper_id") or "")
        ck = _chunk_key(doc)
        if ck in seen_chunk_keys or per_paper_count.get(pid, 0) >= effective_cap:
            continue
        selected.append((doc, distance))
        seen_chunk_keys.add(ck)
        per_paper_count[pid] = per_paper_count.get(pid, 0) + 1

    if len(selected) < top_k:
        for doc, distance in candidates:
            if len(selected) >= top_k:
                break
            ck = _chunk_key(doc)
            if ck in seen_chunk_keys:
                continue
            selected.append((doc, distance))
            seen_chunk_keys.add(ck)
            pid = str(doc.metadata.get("paper_id") or "")
            per_paper_count[pid] = per_paper_count.get(pid, 0) + 1

    # 多论文范围保底召回：当指定了 2~12 篇论文时，确保每篇论文至少命中 1 条最相关片段
    effective_top_k = top_k
    if ensure_each_paper and paper_ids and 2 <= len(paper_ids) <= 12:
        effective_top_k = max(top_k, len(paper_ids))
        missing_pids = [pid for pid in paper_ids if per_paper_count.get(pid, 0) == 0]
        guaranteed_extras: list[tuple[Document, float]] = []

        for pid in missing_pids:
            try:
                per_paper_hits = store.similarity_search_with_score(
                    query=query,
                    k=8,
                    filter={"paper_id": pid},
                )
            except Exception:
                per_paper_hits = []

            if not per_paper_hits:
                continue

            filtered_hits = [
                item
                for item in per_paper_hits
                if (
                    not exclude_references
                    or not _looks_like_references(
                        item[0].page_content,
                        str(item[0].metadata.get("section") or ""),
                        str(item[0].metadata.get("chunk_type") or "text"),
                    )
                )
                and (
                    _informative_length(item[0].page_content) >= 120
                    or item[0].metadata.get("chunk_type") == "table"
                )
            ]
            chosen_doc, chosen_dist = (filtered_hits or per_paper_hits)[0]
            ck = _chunk_key(chosen_doc)
            if ck not in seen_chunk_keys:
                guaranteed_extras.append((chosen_doc, chosen_dist))
                seen_chunk_keys.add(ck)
                per_paper_count[pid] = per_paper_count.get(pid, 0) + 1

        if guaranteed_extras:
            # 若已有片段已占满名额，先腾出重复论文的第 2 条以后片段，保证每篇至少占 1 席
            while len(selected) + len(guaranteed_extras) > effective_top_k:
                drop_idx = next(
                    (
                        i
                        for i in range(len(selected) - 1, -1, -1)
                        if per_paper_count.get(str(selected[i][0].metadata.get("paper_id") or ""), 0) > 1
                    ),
                    -1,
                )
                if drop_idx < 0:
                    break
                removed_pid = str(selected[drop_idx][0].metadata.get("paper_id") or "")
                selected.pop(drop_idx)
                per_paper_count[removed_pid] = max(0, per_paper_count.get(removed_pid, 1) - 1)
            selected.extend(guaranteed_extras)

    citations: list[dict[str, Any]] = []
    for idx, (doc, distance) in enumerate(selected[:effective_top_k], start=1):
        meta = doc.metadata
        citations.append(
            {
                "ref_id": f"Ref-{idx}",
                "paper_id": str(meta.get("paper_id") or ""),
                "title": str(meta.get("title") or ""),
                "authors": str(meta.get("authors") or "未知作者"),
                "year": str(meta.get("year") or ""),
                "venue": str(meta.get("venue") or "arXiv Preprint"),
                "chunk_type": str(meta.get("chunk_type") or "text"),
                "page": int(meta.get("page") or 1),
                "section": str(meta.get("section") or ""),
                "source_file": str(meta.get("source_file") or ""),
                "distance": round(float(distance), 4),
                "snippet": doc.page_content,
            }
        )
    return citations


def normalize_citation_tags(text: str) -> str:
    """将模型偶发输出的 <Ref-1> 或 `[Ref-1]` 统一规范化为 [Ref-1]，便于前端解析与点击高亮。"""
    cleaned = re.sub(r"`?<(Ref-\d+)>`?", r"[\1]", text)
    cleaned = re.sub(r"`((?:\[Ref-\d+\])+)`", r"\1", cleaned)
    return cleaned


def query_with_citations(
    question: str,
    top_k: int = 12,
    paper_ids: list[str] | None = None,
    categories: list[str] | None = None,
) -> dict[str, Any]:
    """基于本地知识库回答科研问题，支持按 paper_ids 或研究方向 categories 过滤，并附带 [Ref-x] 引用。"""
    target_paper_ids = list(paper_ids) if paper_ids else None
    if categories:
        all_pids = {p["paper_id"] for p in list_indexed_papers()}
        cat_pids = set(get_paper_ids_by_categories(categories, all_paper_ids=all_pids))
        if target_paper_ids is not None:
            target_paper_ids = [pid for pid in target_paper_ids if pid in cat_pids]
        else:
            target_paper_ids = sorted(cat_pids)

        if not target_paper_ids:
            return {
                "question": question,
                "answer": f"所选研究方向（{'、'.join(categories)}）下暂无符合条件的论文。",
                "citations": [],
            }

    if target_paper_ids and 2 <= len(target_paper_ids) <= 12:
        effective_top_k = max(top_k, min(30, len(target_paper_ids) * 2))
        citations = retrieve_evidence(
            question,
            top_k=effective_top_k,
            paper_ids=target_paper_ids,
            ensure_each_paper=True,
        )
    else:
        citations = retrieve_evidence(question, top_k=top_k, paper_ids=target_paper_ids)
    if not citations:
        return {
            "question": question,
            "answer": "本地知识库暂无文献，请先将 PDF 放入 backend/data/pdfs/ 或通过接口上传论文。",
            "citations": [],
        }

    evidence_blocks = []
    for item in citations:
        kind_label = "实验表格" if item.get("chunk_type") == "table" else "正文段落"
        evidence_blocks.append(
            f"[{item['ref_id']}] (论文: {item['title']} | 作者: {item.get('authors', '')} | "
            f"期刊/会议: {item.get('venue', '')} ({item.get('year', '')}) | "
            f"第 {item['page']} 页 | 章节: {item['section']} | 类型: {kind_label})\n"
            f"{item['snippet']}"
        )
    context_text = "\n\n---\n\n".join(evidence_blocks)

    prompt = f"""你是一个严谨的科研文献分析助手。请**仅依据**下面提供的论文原文片段（带有 [Ref-x] 编号）回答用户问题。

硬性要求：
1. 用清晰、结构化的中文作答（分点总结核心方法、数据集与实验指标、研究不足等）。
2. 保持学术文献的克制引用风格：仅在段落末尾、关键数据或核心论点句末标注最相关的 1～2 个编号（例如 `[Ref-1]`），避免每个小分句都重复堆砌编号，也不要连续挂出 3 个以上冗余编号。
3. 严禁编造编号、严禁补充原文中未出现的数据或指标；如果原文片段未提及某项内容，请明确说明“当前检索片段未提及”。
4. 若检索片段涵盖多篇不同论文，请在回答中尽量全面覆盖各篇相关论文并进行横向对比，不要只挑其中 2~3 篇作答。

【检索到的论文原文片段】
{context_text}

【用户问题】
{question}
"""

    llm = get_llm(temperature=0.1)
    reply = llm.invoke(prompt)

    return {
        "question": question,
        "answer": normalize_citation_tags(str(reply.content)),
        "citations": citations,
    }


if __name__ == "__main__":
    # 若目录下已有用户自己的真实论文，清理掉之前生成的示例 PDF 及向量记录
    pdf_files = sorted(PDF_DIR.glob("*.pdf"))
    demo_pdf = PDF_DIR / "demo_open_set_recognition.pdf"
    if len(pdf_files) > 1 and demo_pdf.exists():
        demo_pdf.unlink()
        delete_paper("demo_open_set_recognition")
        print("已清理测试示例 PDF（保留你的真实论文）。")
    elif not pdf_files:
        create_demo_pdf_if_empty(PDF_DIR)

    pdf_files = sorted(PDF_DIR.glob("*.pdf"))
    total_pdfs = len(pdf_files)
    print(f"1. 正在扫描并入库 backend/data/pdfs/ 下的 {total_pdfs} 篇 PDF...")
    for idx, pdf_file in enumerate(pdf_files, start=1):
        t0 = time.time()
        print(f"  [{idx}/{total_pdfs}] 正在处理：{pdf_file.name} ...", flush=True)
        res = index_pdf(pdf_file)
        elapsed = round(time.time() - t0, 1)
        print(f"      完成 ({elapsed}s) -> {res}", flush=True)

    papers = list_indexed_papers()
    print(f"\n2. 当前本地知识库已收录 {len(papers)} 篇论文：")
    for idx, paper in enumerate(papers, start=1):
        print(
            f"  {idx}. {paper['title']} (文件: {paper['source_file']}, "
            f"共 {paper['page_count']} 页, {paper['chunk_count']} 个片段)"
        )

    test_question = (
        "对比知识库中关于神经网络谱偏差（Spectral Bias）与频域分析（Frequency / Fourier）的几篇论文，"
        "它们各自的核心研究问题、方法和主要结论是什么？"
    )
    print(f"\n3. 正在进行多论文对比问答测试...\n问题：{test_question}\n")
    result = query_with_citations(test_question, top_k=6)

    print("【AI 回答】\n" + result["answer"])
    print("\n【引用原文溯源映射】")
    for cit in result["citations"]:
        preview = cit["snippet"][:120].replace("\n", " ")
        print(
            f"[{cit['ref_id']}] {cit['title']} | 第 {cit['page']} 页 | "
            f"章节: {cit['section']} | 向量距离: {cit['distance']}\n"
            f"    原文预览: {preview}..."
        )
