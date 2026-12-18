"""第 5 步（升级版）：基于 LangGraph 的科研文献自动调研 Agent 工作流（参考 PaperQA2 思路）。

升级能力：
1. 动态解析用户提问中的目标论文篇数（如“5篇”），动态放大候选检索池。
2. 严格相关性打分门槛（min_score=7），数量不足时绝不拿无关文献凑数，并如实输出“现在该方向论文不足 N 篇”。
3. 证据收集时开启实验表格专属召回通道（force_tables），报告强制带上每篇论文的作者、期刊/会议（Venue）与年份。
"""

import json
import re
import sys
from pathlib import Path
from typing import Any, Iterator, TypedDict

# 保证在 VS Code 中直接点击 ▶ 运行本文件时能正确导入 core.*
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from langgraph.graph import END, START, StateGraph

from core.category_manager import (
    auto_classify_single_paper,
    get_paper_categories,
    list_categories,
    normalize_category_name,
    set_paper_categories,
)
from core.config import DATA_DIR, PDF_DIR
from core.llm import get_llm
from core.paper_search import download_paper_pdf, filter_relevant_papers, search_arxiv_papers
from core.vector_store import (
    find_existing_paper,
    index_pdf,
    list_indexed_papers,
    normalize_citation_tags,
    retrieve_evidence,
)


class ResearchState(TypedDict, total=False):
    """LangGraph 共享状态字典（相当于各个节点共用的研究记事本）。"""

    # 输入参数
    topic: str
    max_papers: int
    max_iterations: int
    use_online_search: bool
    min_score: int

    # 第 1 节点产出：动态篇数 + 推荐归类方向 + 中英文术语映射与检索式
    requested_count: int
    count_from_prompt: bool
    suggested_categories: list[str]
    term_mappings: list[dict[str, Any]]
    arxiv_queries: list[str]
    evidence_queries: list[str]

    # 第 2、3 节点产出：候选、入选与短缺状态
    candidate_count: int
    selected_papers: list[dict[str, Any]]
    indexed_papers: list[dict[str, Any]]
    target_paper_ids: list[str]
    actual_count: int
    is_shortfall: bool
    shortfall_notice: str

    # 第 4 节点（含自检循环）产出：证据池与补充检索词
    evidence_pool: list[dict[str, Any]]
    iteration: int
    evidence_sufficient: bool
    missing_aspect: str
    followup_queries: list[str]

    # 第 5 节点产出：最终报告与引用映射
    report: str
    citations: list[dict[str, Any]]

    # 过程日志
    steps_log: list[str]


_CN_NUM_MAP = {
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
    "十一": 11,
    "十二": 12,
}


def _extract_count_from_prompt(topic: str) -> int | None:
    """从自然语言提问中提取目标论文篇数（如 '5篇'、'五篇'、'5 papers'），限制在 1~12 之间。"""
    m = re.search(r"(\d+)\s*(?:篇|papers?)\b", topic, re.IGNORECASE)
    if m:
        val = int(m.group(1))
        return max(1, min(val, 12))

    m_cn = re.search(r"(十一|十二|[一二两三四五六七八九十])\s*篇", topic)
    if m_cn:
        val = _CN_NUM_MAP.get(m_cn.group(1))
        if val:
            return max(1, min(val, 12))

    return None


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    """容错解析大模型返回的 JSON 对象（自动剥离 ```json 代码块）。"""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    else:
        brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0).strip()

    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("大模型返回内容不是 JSON 对象")
    return parsed


def analyze_query_node(state: ResearchState) -> dict[str, Any]:
    """节点 1：提取目标篇数 + 拆解中英文学术术语/缩写（如 射频指纹识别 -> RFF / RFFI / SEI）。"""
    topic = state["topic"]
    logs = list(state.get("steps_log") or [])
    default_count = max(1, min(int(state.get("max_papers") or 3), 12))
    regex_count = _extract_count_from_prompt(topic)
    existing_cat_names = [c["name"] for c in list_categories()]
    existing_cats_str = "、".join(existing_cat_names) if existing_cat_names else "（暂无）"

    prompt = f"""你是一个精通中英文学术文献检索的科研助理。请分析用户的中文研究需求，将其转化为精准的英文学术术语、行业通用缩写、等价同义术语，以及规范的 arXiv 检索式。

【用户研究需求】
{topic}

【本地知识库已有研究方向分类】
{existing_cats_str}

请严格只输出一个合法 JSON 对象，包含以下 5 个字段：
1. "requested_paper_count": 若用户明确提到需要几篇论文（如“5篇”、“3 papers”），返回对应整数（1~12）；若未指定，返回 null。
2. "suggested_categories": 长度为 1~2 的数组，给出本次调研论文最适合归属的中文研究方向名（若与【已有研究方向分类】一致必须优先复用原名；若为全新方向请给出简练规范的中文方向名，如 ["射频指纹识别"]）。
3. "term_mappings": 数组，列出核心中文术语对应的英文扩展，每项格式：
   {{
     "zh": "中文术语",
     "en_full": ["英文学术全称1", "英文学术全称2"],
     "abbreviations": ["常用缩写1", "常用缩写2"],
     "synonyms": ["等价学术同义术语1"]
   }}
   （例如：“射频指纹识别”必须扩展出 "Radio Frequency Fingerprinting"、"Radio Frequency Fingerprint Identification"、缩写 "RFF" / "RFFI"、同义词 "Specific Emitter Identification" / "SEI"；“开放集识别”扩展出 "Open-Set Recognition"、"OSR" 等。）
4. "arxiv_queries": 长度为 3 的数组，给出 3 条互补的 arXiv API 检索式：
   - 第 1 条（精准检索）：核心领域全称/缩写/同义词（OR） AND 子方向聚焦词（OR）。
   - 第 2 条（中度扩展）：核心领域全称/缩写/同义词（OR） AND 方法关键词（如 deep learning / neural network / generalization）。
   - 第 3 条（高召回覆盖）：仅聚焦核心领域最核心术语（OR），确保目标篇数较多时不漏搜。
   - **arXiv 语法硬性限制**：只能使用 `all:`、`ti:`、`abs:`、大写 `AND`/`OR`、英文双引号 `"..."` 和圆括号；**严禁使用 `year:`、`date:`、`after:` 等 arXiv 不支持的字段**。多词短语务必加英文双引号。
5. "evidence_queries": 长度为 3 的数组，给出 3 条用于在向量库中检索正文与表格的英文查询句，分别覆盖：
   - (a) 研究背景、模型架构与核心创新点；
   - (b) 实验数据集、评价指标、对比实验表格与定量准确率结果；
   - (c) 方法局限性、挑战与未来研究方向。
"""

    term_mappings: list[dict[str, Any]] = []
    arxiv_queries: list[str] = []
    evidence_queries: list[str] = []
    suggested_categories: list[str] = []
    llm_count: int | None = None

    try:
        llm = get_llm(temperature=0.1)
        reply = llm.invoke(prompt)
        data = _parse_json_object(str(reply.content))

        raw_cnt = data.get("requested_paper_count")
        if isinstance(raw_cnt, int) and 1 <= raw_cnt <= 12:
            llm_count = raw_cnt

        raw_cats = data.get("suggested_categories") or []
        if isinstance(raw_cats, list):
            suggested_categories = [
                normalize_category_name(str(c))
                for c in raw_cats
                if normalize_category_name(str(c))
            ][:2]

        raw_mappings = data.get("term_mappings") or []
        if isinstance(raw_mappings, list):
            term_mappings = [m for m in raw_mappings if isinstance(m, dict)]

        raw_arxiv = data.get("arxiv_queries") or []
        if isinstance(raw_arxiv, list):
            arxiv_queries = [str(q).strip() for q in raw_arxiv if str(q).strip()][:3]

        raw_ev = data.get("evidence_queries") or []
        if isinstance(raw_ev, list):
            evidence_queries = [str(q).strip() for q in raw_ev if str(q).strip()][:3]
    except Exception as exc:
        logs.append(f"⚠️ 术语拆解解析异常，启用兜底检索词：{exc}")

    if regex_count is not None:
        requested_count = regex_count
        count_from_prompt = True
    elif llm_count is not None:
        requested_count = llm_count
        count_from_prompt = True
    else:
        requested_count = default_count
        count_from_prompt = False

    if not arxiv_queries:
        arxiv_queries = [f'all:"{topic}"']
    if not evidence_queries:
        evidence_queries = [
            f"{topic} methodology architecture core innovation",
            f"{topic} experimental datasets evaluation metrics accuracy table comparison",
            f"{topic} limitations challenges future work",
        ]

    abbr_preview: list[str] = []
    for m in term_mappings:
        zh = m.get("zh", "")
        abbrs = m.get("abbreviations") or []
        syns = m.get("synonyms") or []
        combined = [str(x) for x in [*abbrs, *syns] if x]
        if zh and combined:
            abbr_preview.append(f"{zh} -> {', '.join(combined[:4])}")

    mapping_str = "；".join(abbr_preview) if abbr_preview else "已生成英文检索式"
    count_desc = f"目标篇数 {requested_count} 篇（{'按提问动态调整' if count_from_prompt else '默认配置'}）"
    logs.append(f"[1. 需求拆解与术语扩展] {count_desc} | {mapping_str} | 生成 {len(arxiv_queries)} 组 arXiv 检索式")

    return {
        "requested_count": requested_count,
        "count_from_prompt": count_from_prompt,
        "suggested_categories": suggested_categories,
        "term_mappings": term_mappings,
        "arxiv_queries": arxiv_queries,
        "evidence_queries": evidence_queries,
        "steps_log": logs,
    }


def _build_plain_fallback_query(term_mappings: list[dict[str, Any]], topic: str) -> str:
    """当布尔表达式未命中时，从术语映射中拼一个简洁的高召回英文关键词检索式。"""
    for mapping in term_mappings:
        en_full = mapping.get("en_full") or []
        if en_full:
            return f'all:"{en_full[0]}"'
    return topic


def search_and_filter_node(state: ResearchState) -> dict[str, Any]:
    """节点 2：按目标篇数动态扩大候选池并严格打分筛选（不足时绝不凑数）。"""
    logs = list(state.get("steps_log") or [])
    requested_count = int(state.get("requested_count") or state.get("max_papers") or 3)
    min_score = max(1, min(10, int(state.get("min_score") or 7)))

    if not state.get("use_online_search", True):
        local_papers = list_indexed_papers()
        if not local_papers:
            logs.append("[2. 论文检索与粗筛] 本地知识库为空，共 0 篇论文。")
            return {
                "candidate_count": 0,
                "selected_papers": [],
                "steps_log": logs,
            }

        local_candidates = [
            {
                "paper_id": p["paper_id"],
                "title": p["title"],
                "authors": p.get("authors", "未知作者"),
                "year": p.get("year", ""),
                "venue": p.get("venue", "arXiv Preprint"),
                "categories": p.get("categories", []),
                "summary": "",
                "source_file": p.get("source_file", ""),
            }
            for p in local_papers
        ]
        selected = filter_relevant_papers(
            research_topic=state["topic"],
            candidates=local_candidates,
            top_n=requested_count,
            min_score=min_score,
        )
        logs.append(
            f"[2. 本地库检索与核验] 从本地 {len(local_candidates)} 篇论文中核验（>={min_score}分）出 "
            f"{len(selected)}/{requested_count} 篇相关论文。"
        )
        return {
            "candidate_count": len(local_candidates),
            "selected_papers": selected,
            "steps_log": logs,
        }

    queries = state.get("arxiv_queries") or []
    per_query_limit = min(20, max(8, requested_count * 3))
    candidates_by_id: dict[str, dict[str, Any]] = {}

    for query in queries:
        try:
            found = search_arxiv_papers(query, max_results=per_query_limit)
            for paper in found:
                pid = str(paper.get("paper_id") or "")
                if pid and pid not in candidates_by_id:
                    candidates_by_id[pid] = paper
        except Exception as exc:
            logs.append(f"⚠️ arXiv 检索子句执行失败 ({query}): {exc}")

    # 若精确检索不足，尝试简洁兜底检索式扩大候选池
    if len(candidates_by_id) < requested_count:
        fallback_q = _build_plain_fallback_query(
            state.get("term_mappings") or [],
            state["topic"],
        )
        try:
            for paper in search_arxiv_papers(fallback_q, max_results=max(10, requested_count * 3)):
                pid = str(paper.get("paper_id") or "")
                if pid and pid not in candidates_by_id:
                    candidates_by_id[pid] = paper
        except Exception as exc:
            logs.append(f"⚠️ arXiv 兜底检索失败 ({fallback_q}): {exc}")

    unique_candidates = list(candidates_by_id.values())
    if not unique_candidates:
        logs.append(f"[2. 论文检索与粗筛] 未检索到符合该方向的论文（目标 {requested_count} 篇，实际 0 篇）。")
        return {
            "candidate_count": 0,
            "selected_papers": [],
            "steps_log": logs,
        }

    selected = filter_relevant_papers(
        research_topic=state["topic"],
        candidates=unique_candidates,
        top_n=requested_count,
        min_score=min_score,
    )
    logs.append(
        f"[2. 论文检索与粗筛] 共检索去重 {len(unique_candidates)} 篇候选论文，"
        f"经相关性打分（>={min_score}分）选出 {len(selected)}/{requested_count} 篇。"
    )
    return {
        "candidate_count": len(unique_candidates),
        "selected_papers": selected,
        "steps_log": logs,
    }


def _build_shortfall_notice(requested_count: int, actual_count: int) -> tuple[bool, str]:
    """当实际高相关论文少于用户要求篇数时，生成明确、如实的不足说明。"""
    if actual_count >= requested_count:
        return False, ""
    if actual_count == 0:
        return (
            True,
            f"现在该方向论文不足 {requested_count} 篇（经检索与严格相关性核验，当前未找到符合该方向的高相关论文，实际共 0 篇）。",
        )
    return (
        True,
        f"现在该方向论文不足 {requested_count} 篇（经检索与严格相关性核验，当前该方向高相关论文仅 {actual_count} 篇；以下仅基于这 {actual_count} 篇论文如实分析，不以低相关文献凑数）。",
    )


def download_and_index_node(state: ResearchState) -> dict[str, Any]:
    """节点 3：下载并入库入选论文，统计实际可用篇数与是否不足。"""
    logs = list(state.get("steps_log") or [])
    selected = state.get("selected_papers") or []
    requested_count = int(state.get("requested_count") or state.get("max_papers") or 3)
    use_online = bool(state.get("use_online_search", True))

    if not use_online:
        target_ids = [str(p["paper_id"]) for p in selected if p.get("paper_id")]
        actual_count = len(target_ids)
        is_shortfall, shortfall_notice = _build_shortfall_notice(requested_count, actual_count)
        logs.append(
            f"[3. 本地文献锁定] 锁定 {actual_count}/{requested_count} 篇本地高相关文献进入精读。"
            + (f" ({shortfall_notice})" if is_shortfall else "")
        )
        return {
            "indexed_papers": selected,
            "target_paper_ids": target_ids,
            "actual_count": actual_count,
            "is_shortfall": is_shortfall,
            "shortfall_notice": shortfall_notice,
            "steps_log": logs,
        }

    indexed_papers: list[dict[str, Any]] = []
    target_paper_ids: list[str] = []

    if not selected:
        is_shortfall, shortfall_notice = _build_shortfall_notice(requested_count, 0)
        logs.append(f"[3. 下载与入库] {shortfall_notice}")
        return {
            "indexed_papers": [],
            "target_paper_ids": [],
            "actual_count": 0,
            "is_shortfall": is_shortfall,
            "shortfall_notice": shortfall_notice,
            "steps_log": logs,
        }

    suggested_cats = list(state.get("suggested_categories") or [])
    new_count = 0
    skip_count = 0
    for paper in selected:
        item = dict(paper)
        try:
            existing = find_existing_paper(item["paper_id"], item.get("title", ""))
            if existing:
                eid = existing["paper_id"]
                if suggested_cats:
                    set_paper_categories(eid, suggested_cats, append=True)
                item["paper_id"] = eid
                item["local_pdf"] = str(PDF_DIR / existing.get("source_file", ""))
                item["index_status"] = "skipped"
                item["duplicate_reason"] = existing.get("duplicate_reason", "已在知识库中")
                item["chunks_added"] = 0
                item["authors"] = existing.get("authors") or item.get("authors") or "未知作者"
                item["venue"] = existing.get("venue") or item.get("venue") or "arXiv Preprint"
                item["categories"] = get_paper_categories(eid)
                item["error"] = ""
                if eid not in target_paper_ids:
                    target_paper_ids.append(eid)
                skip_count += 1
            else:
                pdf_path = download_paper_pdf(item)
                res = index_pdf(
                    pdf_path=pdf_path,
                    paper_id=item["paper_id"],
                    paper_title=item["title"],
                    authors=item.get("authors", ""),
                    year=item.get("year", ""),
                    venue=item.get("venue", ""),
                    categories=suggested_cats or None,
                )
                status = str(res.get("status") or "unknown")
                item["local_pdf"] = str(pdf_path)
                item["index_status"] = status
                item["chunks_added"] = int(res.get("chunks_added", 0))
                item["authors"] = str(res.get("authors") or item.get("authors") or "未知作者")
                item["venue"] = str(res.get("venue") or item.get("venue") or "arXiv Preprint")
                item["categories"] = list(res.get("categories") or [])
                item["error"] = ""
                if status in {"indexed", "skipped"} and item["paper_id"] not in target_paper_ids:
                    target_paper_ids.append(item["paper_id"])
                if status == "indexed":
                    new_count += 1
                elif status == "skipped":
                    skip_count += 1
        except Exception as exc:
            item["local_pdf"] = ""
            item["index_status"] = "failed"
            item["chunks_added"] = 0
            item["error"] = str(exc)
        indexed_papers.append(item)

    actual_count = len(target_paper_ids)
    is_shortfall, shortfall_notice = _build_shortfall_notice(requested_count, actual_count)
    logs.append(
        f"[3. 下载与入库] 新入库 {new_count} 篇，复用缓存 {skip_count} 篇，实际可用 {actual_count}/{requested_count} 篇。"
        + (f" ({shortfall_notice})" if is_shortfall else "")
    )
    return {
        "indexed_papers": indexed_papers,
        "target_paper_ids": target_paper_ids,
        "actual_count": actual_count,
        "is_shortfall": is_shortfall,
        "shortfall_notice": shortfall_notice,
        "steps_log": logs,
    }


def gather_evidence_node(state: ResearchState) -> dict[str, Any]:
    """节点 4a：双通道检索方法、实验表格与局限性原文证据。"""
    logs = list(state.get("steps_log") or [])
    actual_count = int(state.get("actual_count") or 0)
    target_ids = state.get("target_paper_ids") or []

    # 若高相关论文数为 0，绝不去无关本地库里凑片段，直接返回空证据池
    if actual_count == 0 or not target_ids:
        logs.append("[4. 证据收集] 当前符合方向的高相关论文为 0 篇，跳过证据检索。")
        return {
            "evidence_pool": [],
            "iteration": 1,
            "steps_log": logs,
        }

    current_iter = int(state.get("iteration") or 0)
    queries = (
        list(state.get("evidence_queries") or [])
        if current_iter == 0
        else list(state.get("followup_queries") or [])
    )

    merged: list[dict[str, Any]] = list(state.get("evidence_pool") or [])
    seen_keys = {
        (item.get("paper_id", ""), int(item.get("page", 0)), str(item.get("snippet", ""))[:120])
        for item in merged
    }

    per_query_k = max(4, min(8, actual_count * 2))
    added_count = 0
    for q_idx, q in enumerate(queries):
        if not q:
            continue
        hits = retrieve_evidence(
            query=q,
            top_k=per_query_k,
            paper_ids=target_ids,
            max_per_paper=2,
            force_tables=(current_iter == 0 and q_idx == 1),
        )
        for hit in hits:
            key = (hit["paper_id"], int(hit["page"]), hit["snippet"][:120])
            if key not in seen_keys:
                seen_keys.add(key)
                merged.append(hit)
                added_count += 1

    # 动态扩容证据池上限，确保多篇论文及其实验表格都能保留
    pool_limit = max(15, actual_count * 4)
    merged.sort(
        key=lambda x: (
            0 if x.get("chunk_type") == "table" else 1,
            float(x.get("distance", 1.0)),
        )
    )

    capped: list[dict[str, Any]] = []
    capped_keys: set[tuple[str, int, str]] = set()
    per_paper: dict[str, int] = {}

    for item in merged:
        pid = str(item.get("paper_id") or "")
        k = (pid, int(item.get("page", 0)), str(item.get("snippet", ""))[:120])
        if per_paper.get(pid, 0) < 4:
            capped.append(item)
            capped_keys.add(k)
            per_paper[pid] = per_paper.get(pid, 0) + 1
        if len(capped) >= pool_limit:
            break

    if len(capped) < pool_limit:
        for item in merged:
            k = (str(item.get("paper_id") or ""), int(item.get("page", 0)), str(item.get("snippet", ""))[:120])
            if k not in capped_keys:
                capped.append(item)
                capped_keys.add(k)
            if len(capped) >= pool_limit:
                break

    final_pool: list[dict[str, Any]] = []
    for idx, item in enumerate(capped, start=1):
        copy_item = dict(item)
        copy_item["ref_id"] = f"Ref-{idx}"
        final_pool.append(copy_item)

    next_iter = current_iter + 1
    table_cnt = sum(1 for x in final_pool if x.get("chunk_type") == "table")
    logs.append(
        f"[4. 证据收集（第 {next_iter} 轮）] 新增 {added_count} 条原文证据，"
        f"当前证据池共 {len(final_pool)} 条（含实验表格 {table_cnt} 条，覆盖 {len({x['paper_id'] for x in final_pool})} 篇论文）。"
    )
    return {
        "evidence_pool": final_pool,
        "iteration": next_iter,
        "steps_log": logs,
    }


def evaluate_evidence_node(state: ResearchState) -> dict[str, Any]:
    """节点 4b：自检证据池是否充分（PaperQA2 核心反思循环），缺少实验数据或局限性时补充检索词。"""
    logs = list(state.get("steps_log") or [])
    iteration = int(state.get("iteration") or 1)
    max_iterations = int(state.get("max_iterations") or 2)
    pool = state.get("evidence_pool") or []

    if not pool or iteration >= max_iterations:
        logs.append(f"[4. 证据自检] 已达到轮次上限或完成收集（第 {iteration}/{max_iterations} 轮），进入报告生成。")
        return {
            "evidence_sufficient": True,
            "missing_aspect": "",
            "followup_queries": [],
            "steps_log": logs,
        }

    digest_lines = [
        f"[{item['ref_id']}] {item['title']} (第{item['page']}页, {item.get('chunk_type', 'text')}): "
        f"{item['snippet'][:220].replace(chr(10), ' ')}..."
        for item in pool
    ]
    digest_text = "\n".join(digest_lines)

    prompt = f"""你是科研证据质量审查员。请检查下面已收集的论文片段，是否足以支撑撰写高质量的对比研究报告。

【用户研究需求】
{state['topic']}

【已收集证据摘要】
{digest_text}

检查标准（需尽量覆盖以下 3 个维度）：
1. 至少涉及各篇论文的核心方法与技术路线；
2. 包含一定的实验数据集、评价指标或表格定量性能数据；
3. 包含方法局限性、挑战或待解决的问题。

请严格只输出一个 JSON 对象：
{{
  "sufficient": true 或 false,
  "missing_aspect": "若为 false，简述最缺哪类信息（如‘缺少数据集与定量对比结果’）；若为 true 填空字符串",
  "followup_queries": ["若为 false，给出 1~2 条英文向量检索词用于补充检索；若为 true 给空数组 []"]
}}
"""

    sufficient = True
    missing_aspect = ""
    followup_queries: list[str] = []

    try:
        llm = get_llm(temperature=0.0)
        reply = llm.invoke(prompt)
        data = _parse_json_object(str(reply.content))
        sufficient = bool(data.get("sufficient", True))
        missing_aspect = str(data.get("missing_aspect") or "").strip()
        raw_fq = data.get("followup_queries") or []
        if isinstance(raw_fq, list):
            followup_queries = [str(q).strip() for q in raw_fq if str(q).strip()][:2]
    except Exception as exc:
        logs.append(f"⚠️ 证据自检解析异常，直接进入报告生成：{exc}")
        sufficient = True

    if sufficient or not followup_queries:
        logs.append("[4. 证据自检] 证据已覆盖核心方法与实验信息，准备生成研究报告。")
        sufficient = True
    else:
        logs.append(f"[4. 证据自检] 发现信息缺口（{missing_aspect}），将触发第 {iteration + 1} 轮补充检索。")

    return {
        "evidence_sufficient": sufficient,
        "missing_aspect": missing_aspect,
        "followup_queries": followup_queries,
        "steps_log": logs,
    }


def route_after_evaluation(state: ResearchState) -> str:
    """条件边路由函数：决定回到 gather_evidence 补查，还是进入 write_report。"""
    if (
        not state.get("evidence_sufficient", True)
        and int(state.get("iteration") or 1) < int(state.get("max_iterations") or 2)
        and bool(state.get("followup_queries"))
        and bool(state.get("evidence_pool"))
    ):
        return "gather_evidence"
    return "write_report"


def write_report_node(state: ResearchState) -> dict[str, Any]:
    """节点 5：汇总所有已验证的 [Ref-x] 证据（含表格数值、作者与期刊会议），生成研究报告。"""
    logs = list(state.get("steps_log") or [])
    pool = state.get("evidence_pool") or []
    requested_count = int(state.get("requested_count") or state.get("max_papers") or 3)
    actual_count = int(state.get("actual_count") or 0)
    is_shortfall = bool(state.get("is_shortfall", False))
    shortfall_notice = str(state.get("shortfall_notice") or "")

    if actual_count == 0 or not pool:
        notice = shortfall_notice or f"现在该方向论文不足 {requested_count} 篇（未检索到符合要求的高相关论文原文片段）。"
        queries_text = "\n".join(f"- `{q}`" for q in (state.get("arxiv_queries") or []))
        empty_report = (
            f"> **⚠️ 文献数量如实说明**：{notice}\n\n"
            "## 一、检索情况说明\n\n"
            f"本次针对需求 **“{state.get('topic', '')}”** 已尝试以下学术检索式，但经相关性严格核验后暂无满足要求的文献：\n"
            f"{queries_text or '- （无）'}\n\n"
            "建议适当放宽限定词或拆分为更通用的研究子问题后重试。"
        )
        logs.append("[5. 报告生成] 高相关文献为 0 篇，已如实输出不足提示。")
        return {
            "report": empty_report,
            "citations": [],
            "steps_log": logs,
        }

    paper_meta_lines = []
    for p in state.get("indexed_papers") or state.get("selected_papers") or []:
        if p.get("index_status") == "failed":
            continue
        paper_meta_lines.append(
            f"- [{p.get('paper_id')}] **{p.get('title')}** | "
            f"作者: {p.get('authors', '未知作者')} | "
            f"期刊/会议: {p.get('venue', 'arXiv Preprint')} | "
            f"年份: {p.get('year', '')} | 入选理由: {p.get('relevance_reason', '')}"
        )
    paper_meta_text = "\n".join(paper_meta_lines) if paper_meta_lines else "（基于本地知识库文献）"

    evidence_blocks = []
    for item in pool:
        kind_label = "实验表格" if item.get("chunk_type") == "table" else "正文段落"
        evidence_blocks.append(
            f"[{item['ref_id']}] (论文: {item['title']} | 作者: {item.get('authors', '')} | "
            f"期刊/会议: {item.get('venue', '')} ({item.get('year', '')}) | "
            f"第 {item['page']} 页 | 章节: {item['section']} | 类型: {kind_label})\n"
            f"{item['snippet']}"
        )
    evidence_text = "\n\n---\n\n".join(evidence_blocks)

    mappings_text = json.dumps(state.get("term_mappings") or [], ensure_ascii=False, indent=2)
    shortfall_instruction = (
        f"\n【重要前提（篇数不足如实声明）】\n用户期望 {requested_count} 篇，但实际仅找到 {actual_count} 篇高相关论文：{shortfall_notice}\n"
        if is_shortfall
        else ""
    )

    prompt = f"""你是一位严谨的深度学习科研助手。请严格依据下面提供的论文元信息与带编号原文片段（[Ref-1]..[Ref-{len(pool)}]），撰写一份高质量的中文科研文献调研报告。

【用户研究需求】
{state['topic']}
{shortfall_instruction}
【中英文学术术语扩展映射】
{mappings_text}

【本次精读论文元信息（共 {actual_count} 篇，含作者与期刊/会议）】
{paper_meta_text}

【带编号论文原文与实验表格证据片段】
{evidence_text}

写作硬性规范：
1. **克制且精准的引用溯源**：仅在核心观点、定量实验数值、段落末尾或对比表格关键单元格中标注最直接相关的 1～2 个 `[Ref-x]` 编号（例如 `[Ref-1]`）。**避免每个短语或分句后面都重复堆砌引用，严禁连续堆叠 3 个及以上冗余编号**，更不能编造超出 `[Ref-1]`~`[Ref-{len(pool)}]` 范围的编号！
2. **禁止编造数据**：若某篇论文的检索片段未提及具体数值指标或数据集，请如实写明“当前检索片段未提及”，绝不猜测或虚构数字。
3. **必须展示作者与发表期刊/会议**：在“代表性论文精读”与“多论文方法横向对比表”中，每篇论文必须清晰写出其 **作者** 与 **期刊/会议（年份）**。
4. **重点提取实验表格数据**：若证据中包含 `类型: 实验表格`（`[Experimental Table]`），务必将其中的数据集、对比模型和具体数值指标（如准确率、AUROC、FLOPs 等）提取到第四章表格中！
5. 请严格按以下 **5 个 Markdown 章节**组织报告：
   ## 一、研究需求与学术术语映射
   简述本次调研的核心问题，并列出中英文专业术语/缩写对照（如全称、缩写、等价学术术语）。
   ## 二、代表性论文精读
   按论文逐篇梳理，每篇标题下方明确列出：**作者**、**期刊/会议（年份）**，随后梳理研究背景、核心方法、主要创新点（附 `[Ref-x]`）。
   ## 三、多论文方法横向对比
   使用标准 Markdown 表格对比各篇论文：`论文标题 | 作者 | 期刊/会议（年份） | 核心技术路线/架构 | 关键解决机制 | 主要亮点 | 引用溯源`
   ## 四、实验数据提取汇总
   使用标准 Markdown 表格汇总各篇论文使用的公开数据集、评价指标、对比基线及具体定量实验数值（如精确到小数点的准确率或提升幅度，附 `[Ref-x]`）。
   ## 五、研究不足与未来研究方向
   基于论文讨论与局限性分析当前方法存在的共性或各自短板，并结合本次文献给出 2～3 条可落地的科研切入点。
"""

    llm = get_llm(temperature=0.15)
    reply = llm.invoke(prompt)
    report_md = normalize_citation_tags(str(reply.content))

    if is_shortfall and shortfall_notice:
        report_md = f"> **⚠️ 文献数量如实说明**：{shortfall_notice}\n\n{report_md}"

    logs.append(f"[5. 报告生成] 研究报告撰写完成（共 {len(report_md)} 字，引用 {len(pool)} 条可溯源原文）。")
    return {
        "report": report_md,
        "citations": pool,
        "steps_log": logs,
    }


def build_research_graph():
    """组装并编译 LangGraph 科研文献调研状态机。"""
    builder = StateGraph(ResearchState)

    builder.add_node("analyze_query", analyze_query_node)
    builder.add_node("search_and_filter", search_and_filter_node)
    builder.add_node("download_and_index", download_and_index_node)
    builder.add_node("gather_evidence", gather_evidence_node)
    builder.add_node("evaluate_evidence", evaluate_evidence_node)
    builder.add_node("write_report", write_report_node)

    builder.add_edge(START, "analyze_query")
    builder.add_edge("analyze_query", "search_and_filter")
    builder.add_edge("search_and_filter", "download_and_index")
    builder.add_edge("download_and_index", "gather_evidence")
    builder.add_edge("gather_evidence", "evaluate_evidence")
    builder.add_conditional_edges(
        "evaluate_evidence",
        route_after_evaluation,
        {
            "gather_evidence": "gather_evidence",
            "write_report": "write_report",
        },
    )
    builder.add_edge("write_report", END)

    return builder.compile()


def stream_research_agent(
    topic: str,
    max_papers: int = 3,
    max_iterations: int = 2,
    use_online_search: bool = True,
    min_score: int = 7,
) -> Iterator[tuple[str, dict[str, Any], dict[str, Any]]]:
    """流式执行科研 Agent，每完成一个节点就 yield (node_name, node_update, merged_state)。"""
    graph = build_research_graph()
    initial_state: ResearchState = {
        "topic": topic,
        "max_papers": max_papers,
        "max_iterations": max_iterations,
        "use_online_search": use_online_search,
        "min_score": max(1, min(10, int(min_score))),
        "iteration": 0,
        "evidence_pool": [],
        "steps_log": [],
    }
    merged_state: dict[str, Any] = dict(initial_state)

    for event in graph.stream(initial_state, stream_mode="updates"):
        for node_name, node_update in event.items():
            if isinstance(node_update, dict):
                merged_state.update(node_update)
                yield node_name, node_update, dict(merged_state)


def run_research_agent(
    topic: str,
    max_papers: int = 3,
    max_iterations: int = 2,
    use_online_search: bool = True,
    min_score: int = 7,
    verbose: bool = True,
) -> dict[str, Any]:
    """同步运行科研 Agent 并返回最终完整状态（含 report、citations 与过程日志）。"""
    final_state: dict[str, Any] = {}
    printed_logs = 0

    for node_name, _, merged_state in stream_research_agent(
        topic=topic,
        max_papers=max_papers,
        max_iterations=max_iterations,
        use_online_search=use_online_search,
        min_score=min_score,
    ):
        final_state = merged_state
        if verbose:
            logs = merged_state.get("steps_log") or []
            while printed_logs < len(logs):
                print(f"  >> ({node_name}) {logs[printed_logs]}", flush=True)
                printed_logs += 1

    return final_state


def _save_markdown_report(result: dict[str, Any], output_path: Path) -> Path:
    """将完整报告与引用原文附录保存为 Markdown，方便在 VS Code 中预览。"""
    lines = [
        "# AI 科研文献自动调研报告",
        "",
        f"> **研究需求**：{result.get('topic', '')}",
        "",
        result.get("report", ""),
        "",
        "---",
        "",
        "## 附录：引用原文溯源映射",
        "",
    ]
    for cit in result.get("citations") or []:
        snippet_preview = str(cit.get("snippet") or "").replace("\n", " ")[:280]
        lines.append(
            f"- **[{cit['ref_id']}]** `{cit['paper_id']}` | **{cit['title']}** | "
            f"作者：{cit.get('authors', '')} | 期刊/会议：{cit.get('venue', '')} ({cit.get('year', '')}) | "
            f"第 {cit['page']} 页 | 章节：{cit['section']}\n"
            f"  > {snippet_preview}..."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


if __name__ == "__main__":
    test_topic = "帮我查找近年来基于深度学习的射频指纹识别方法，重点关注信道鲁棒性或跨域泛化能力，2篇"
    print(f"正在启动 LangGraph 科研文献调研 Agent...\n研究需求：{test_topic}\n")

    final_result = run_research_agent(
        topic=test_topic,
        max_papers=2,
        max_iterations=2,
        use_online_search=True,
        verbose=True,
    )
    report_file = _save_markdown_report(final_result, DATA_DIR / "latest_report.md")
    print(f"\n报告已保存至：{report_file}")
