"""第 4 步：arXiv 论文自动检索、大模型摘要粗筛与 PDF 自动下载入库模块。

核心设计（两阶段漏斗筛选，大幅节省时间与 Token）：
1. 第一阶段（低成本元信息检索）：调用 arxiv API 搜索候选论文，只拉取标题、年份与摘要。
2. 第二阶段（大模型摘要粗筛）：让 qwen-plus 根据研究方向给摘要打分（1~10 分），只挑选高相关论文。
3. 按需下载与入库：仅下载高分论文 PDF 到 backend/data/pdfs/，校验 %PDF 文件头后自动调用 index_pdf 存入 ChromaDB。
"""

import json
import re
import sys
from pathlib import Path
from typing import Any

# 保证在 VS Code 中直接点击 ▶ 运行本文件时能正确导入 core.*
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import arxiv
import httpx

from core.category_manager import get_paper_categories, set_paper_categories
from core.config import PDF_DIR
from core.llm import get_llm
from core.paper_metadata import enrich_paper_metadata, parse_venue_from_arxiv
from core.pdf_parser import make_paper_id
from core.vector_store import find_existing_paper, index_pdf, list_indexed_papers


def _clean_whitespace(text: str) -> str:
    """将 arXiv 返回的多余换行与空格合并为单空格。"""
    return re.sub(r"\s+", " ", str(text or "")).strip()


def search_arxiv_papers(
    query: str,
    max_results: int = 10,
    sort_by: str = "relevance",
) -> list[dict[str, Any]]:
    """根据英文检索式搜索 arXiv 论文元数据（仅拉取元信息与摘要，不下载 PDF）。"""
    criterion = (
        arxiv.SortCriterion.SubmittedDate
        if sort_by == "submitted"
        else arxiv.SortCriterion.Relevance
    )
    client = arxiv.Client(
        page_size=min(max(max_results, 1), 50),
        delay_seconds=1.5,
        num_retries=3,
    )
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=criterion,
    )

    papers: list[dict[str, Any]] = []
    for result in client.results(search):
        short_id = str(result.get_short_id())
        pid = make_paper_id(short_id, short_id)
        published_dt = result.published
        raw_authors = [a.name for a in (result.authors or [])]
        authors_str = ", ".join(raw_authors[:6]) + (" et al." if len(raw_authors) > 6 else "")
        venue_str = parse_venue_from_arxiv(result.journal_ref, result.comment)
        papers.append(
            {
                "paper_id": pid,
                "arxiv_id": short_id,
                "title": _clean_whitespace(result.title),
                "authors": authors_str or "未知作者",
                "year": str(published_dt.year) if published_dt else "",
                "venue": venue_str,
                "published": published_dt.strftime("%Y-%m-%d") if published_dt else "",
                "summary": _clean_whitespace(result.summary),
                "pdf_url": str(result.pdf_url or f"https://arxiv.org/pdf/{short_id}"),
                "entry_id": str(result.entry_id or ""),
                "categories": list(result.categories or []),
            }
        )
    return papers


def _parse_json_array(raw_text: str) -> list[dict[str, Any]]:
    """容错解析大模型返回的 JSON 数组（自动剥离 ```json 代码块包裹）。"""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    else:
        bracket_match = re.search(r"\[.*\]", cleaned, re.DOTALL)
        if bracket_match:
            cleaned = bracket_match.group(0).strip()

    parsed = json.loads(cleaned)
    if not isinstance(parsed, list):
        raise ValueError("大模型返回结果不是 JSON 数组")
    return [item for item in parsed if isinstance(item, dict)]


def filter_relevant_papers(
    research_topic: str,
    candidates: list[dict[str, Any]],
    top_n: int = 3,
    min_score: int = 7,
) -> list[dict[str, Any]]:
    """两阶段漏斗粗筛：仅用标题与摘要让大模型严格打分，宁缺毋滥，不拿无关论文凑数。"""
    if not candidates:
        return []

    candidate_lines: list[str] = []
    for item in candidates:
        abstract_text = str(item.get("summary") or "（本地文献，请主要依据标题与领域相关性判断）")
        candidate_lines.append(
            f"- paper_id: {item['paper_id']}\n"
            f"  year: {item.get('year', '')}\n"
            f"  venue: {item.get('venue', '')}\n"
            f"  title: {item['title']}\n"
            f"  abstract: {abstract_text}"
        )
    candidates_text = "\n\n".join(candidate_lines)

    prompt = f"""你是一个极度严谨的学术文献相关性评审专家。请根据用户的研究方向，对下列候选论文进行严格的相关性打分（1~10 分）。

评分标准（必须严格执行，宁缺毋滥）：
- 8~10 分：核心研究对象、问题设定与技术方向高度契合用户需求；
- 7 分：明确属于该研究方向且具有直接参考价值；
- 1~6 分：仅泛泛包含宽泛词汇（如只涉及 deep learning / neural network）或属于不同研究对象/不同任务方向。**严禁为了凑数给边缘或无关论文打 7 分及以上！**

【用户研究方向】
{research_topic}

【候选论文列表】
{candidates_text}

请严格只输出一个合法的 JSON 数组（不要输出任何额外说明文字），每条包含：
- "paper_id": 候选论文的 paper_id（必须原样复制）
- "score": 整数 1 到 10
- "reason": 一句话中文理由（说明它为什么相关或不相关）

示例格式：
[
  {{"paper_id": "2502.20981v3", "score": 9, "reason": "直接研究了开放集设定下的原型分布学习"}}
]
"""

    score_map: dict[str, tuple[int, str]] = {}
    try:
        llm = get_llm(temperature=0.0)
        reply = llm.invoke(prompt)
        rows = _parse_json_array(str(reply.content))
        for row in rows:
            pid = str(row.get("paper_id") or "").strip()
            if not pid:
                continue
            try:
                score = int(row.get("score", 0))
            except (TypeError, ValueError):
                score = 0
            reason = str(row.get("reason") or "").strip()
            score_map[pid] = (score, reason)
    except Exception as exc:
        print(f"⚠️ 摘要打分 JSON 解析异常，降级为按检索默认排序入选：{exc}")

    enriched: list[dict[str, Any]] = []
    for idx, item in enumerate(candidates):
        copy_item = dict(item)
        if not score_map:
            copy_item["relevance_score"] = min_score if idx < top_n else 4
            copy_item["relevance_reason"] = "默认按检索排序入选"
        else:
            score, reason = score_map.get(item["paper_id"], (0, "模型未返回评分"))
            copy_item["relevance_score"] = score
            copy_item["relevance_reason"] = reason
        enriched.append(copy_item)

    enriched.sort(
        key=lambda x: (int(x.get("relevance_score", 0)), str(x.get("year", ""))),
        reverse=True,
    )

    # 严格宁缺毋滥：只保留达到 min_score 门槛的高相关论文，不足时绝不拿低分论文凑数
    selected = [p for p in enriched if int(p.get("relevance_score", 0)) >= min_score][:top_n]

    # 对最终入选论文补全期刊/会议与作者信息
    final_selected: list[dict[str, Any]] = []
    for paper in selected:
        item = dict(paper)
        meta = enrich_paper_metadata(
            paper_id=item["paper_id"],
            title=item.get("title", ""),
            authors=item.get("authors", ""),
            year=item.get("year", ""),
            venue=item.get("venue", ""),
        )
        item["authors"] = meta["authors"]
        item["year"] = meta["year"]
        item["venue"] = meta["venue"]
        final_selected.append(item)

    return final_selected


def download_paper_pdf(
    paper_info: dict[str, Any],
    save_dir: Path = PDF_DIR,
) -> Path:
    """下载单篇 arXiv 论文 PDF 到本地目录，并校验 %PDF 文件头防止存下错误网页。"""
    save_dir.mkdir(parents=True, exist_ok=True)
    raw_id = str(paper_info.get("paper_id") or paper_info.get("arxiv_id") or "paper")
    pid = make_paper_id(raw_id, raw_id)
    target_path = save_dir / f"{pid}.pdf"

    if target_path.exists() and target_path.stat().st_size > 1024:
        return target_path

    pdf_url = str(paper_info.get("pdf_url") or "").strip()
    if not pdf_url:
        raise ValueError(f"论文 {pid} 缺少有效的 pdf_url")

    temp_path = save_dir / f"{pid}.pdf.part"
    try:
        with httpx.Client(
            follow_redirects=True,
            timeout=90.0,
            headers={"User-Agent": "PaperResearchAgent/0.1"},
        ) as client:
            with client.stream("GET", pdf_url) as resp:
                resp.raise_for_status()
                with temp_path.open("wb") as f:
                    for chunk in resp.iter_bytes(chunk_size=65536):
                        if chunk:
                            f.write(chunk)

        with temp_path.open("rb") as f:
            magic = f.read(4)
        if magic != b"%PDF":
            raise ValueError(f"下载内容不是有效的 PDF 文件（文件头为 {magic!r}）：{pdf_url}")

        temp_path.replace(target_path)
        return target_path
    except Exception:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise


def search_download_and_index(
    research_topic: str,
    search_query: str,
    max_search_results: int = 8,
    max_download: int = 2,
    min_score: int = 7,
    categories: list[str] | None = None,
) -> list[dict[str, Any]]:
    """串联：arXiv 搜索候选 -> 大模型摘要粗筛 -> 三重判重拦截至停止 -> 下载高分 PDF -> 解析存入 ChromaDB。"""
    candidates = search_arxiv_papers(search_query, max_results=max_search_results)
    if not candidates:
        return []

    selected = filter_relevant_papers(
        research_topic=research_topic,
        candidates=candidates,
        top_n=max_download,
        min_score=min_score,
    )

    results: list[dict[str, Any]] = []
    for paper in selected:
        item = dict(paper)
        try:
            existing = find_existing_paper(item["paper_id"], item.get("title", ""))
            if existing:
                eid = existing["paper_id"]
                if categories:
                    set_paper_categories(eid, categories, append=True)
                item["paper_id"] = eid
                item["local_pdf"] = str(PDF_DIR / existing.get("source_file", ""))
                item["index_status"] = "skipped"
                item["duplicate_reason"] = existing.get("duplicate_reason", "已在知识库中")
                item["categories"] = get_paper_categories(eid)
                item["chunks_added"] = 0
                item["error"] = ""
            else:
                local_pdf = download_paper_pdf(item)
                index_res = index_pdf(
                    pdf_path=local_pdf,
                    paper_id=item["paper_id"],
                    paper_title=item["title"],
                    authors=item["authors"],
                    year=item["year"],
                    venue=item.get("venue", ""),
                    categories=categories,
                )
                item["local_pdf"] = str(local_pdf)
                item["index_status"] = index_res.get("status", "unknown")
                item["categories"] = index_res.get("categories", [])
                item["chunks_added"] = int(index_res.get("chunks_added", 0))
                item["error"] = ""
        except Exception as exc:
            item["local_pdf"] = ""
            item["index_status"] = "failed"
            item["chunks_added"] = 0
            item["error"] = str(exc)
        results.append(item)

    return results


if __name__ == "__main__":
    topic = "基于深度学习的开放集识别方法，重点关注超球面/原型特征学习与不确定性估计"
    query = "ti:open AND ti:set AND (abs:prototype OR abs:hyperspherical OR abs:uncertainty)"

    print(f"1. 正在 arXiv 搜索候选论文...\n   检索式：{query}")
    candidates = search_arxiv_papers(query, max_results=6)
    print(f"   共找到 {len(candidates)} 篇候选论文：")
    for idx, p in enumerate(candidates, start=1):
        print(f"   {idx}. [{p['paper_id']}] ({p['year']}) {p['title']}")

    print("\n2. 正在使用大模型对标题和摘要进行相关性打分（挑选 Top 2）...")
    selected_papers = filter_relevant_papers(topic, candidates, top_n=2, min_score=6)
    for idx, p in enumerate(selected_papers, start=1):
        print(
            f"   入选 {idx}: [{p['paper_id']}] 评分 {p['relevance_score']}/10 | "
            f"{p['title']}\n       理由：{p['relevance_reason']}"
        )

    print("\n3. 正在下载入选论文 PDF 并入库 ChromaDB...")
    final_items: list[dict[str, Any]] = []
    for p in selected_papers:
        item = dict(p)
        try:
            pdf_path = download_paper_pdf(item)
            idx_res = index_pdf(
                pdf_path=pdf_path,
                paper_id=item["paper_id"],
                paper_title=item["title"],
                authors=item["authors"],
                year=item["year"],
            )
            item["local_pdf"] = str(pdf_path)
            item["index_status"] = idx_res.get("status", "unknown")
            item["chunks_added"] = idx_res.get("chunks_added", 0)
            print(f"   -> {item['paper_id']}: 下载至 {pdf_path.name} | 入库结果: {idx_res}")
        except Exception as exc:
            print(f"   -> {item['paper_id']} 处理失败：{exc}")
        final_items.append(item)

    indexed = list_indexed_papers()
    print(f"\n4. 当前本地知识库已累计收录 {len(indexed)} 篇论文。")
