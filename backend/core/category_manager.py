"""多方向文献分类管理模块（单份实体存储 + 1 对多方向映射，类似 Zotero 多文件夹机制）。

存储结构 (backend/data/paper_categories.json)：
{
  "categories": ["射频指纹识别", "开放集识别", ...],
  "paper_map": {
    "2612.03530v1": ["开放集识别", "无线通信与射频安全"],
    "2206.00390v2": ["轴承故障诊断", "深度学习可解释性"]
  }
}
"""

import json
import re
import sys
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from core.config import CATEGORIES_PATH
from core.llm import get_llm

UNCATEGORIZED_LABEL = "未分类"


def normalize_category_name(name: str) -> str:
    """规范化研究方向名称（去首尾空白/引号/斜杠，限制在 32 字符以内）。"""
    cleaned = re.sub(r"[\s/\\]+", " ", str(name or "")).strip().strip("\"'“”‘’[]【】")
    if len(cleaned) > 32:
        cleaned = cleaned[:32].strip()
    return cleaned


def _load_store() -> dict[str, Any]:
    if not CATEGORIES_PATH.is_file():
        return {"categories": [], "paper_map": {}}
    try:
        raw = json.loads(CATEGORIES_PATH.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {"categories": [], "paper_map": {}}
        cats = [
            normalize_category_name(c)
            for c in (raw.get("categories") or [])
            if normalize_category_name(c) and normalize_category_name(c) != UNCATEGORIZED_LABEL
        ]
        cats = list(dict.fromkeys(cats))
        pmap: dict[str, list[str]] = {}
        for pid, c_list in (raw.get("paper_map") or {}).items():
            if not pid or not isinstance(c_list, list):
                continue
            cleaned_list = list(
                dict.fromkeys(
                    normalize_category_name(x)
                    for x in c_list
                    if normalize_category_name(x) and normalize_category_name(x) != UNCATEGORIZED_LABEL
                )
            )
            if cleaned_list:
                pmap[str(pid)] = cleaned_list
                for c in cleaned_list:
                    if c not in cats:
                        cats.append(c)
        return {"categories": cats, "paper_map": pmap}
    except Exception:
        return {"categories": [], "paper_map": {}}


def _save_store(data: dict[str, Any]) -> None:
    CATEGORIES_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = CATEGORIES_PATH.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(CATEGORIES_PATH)


def list_categories(active_paper_ids: set[str] | None = None) -> list[dict[str, Any]]:
    """列出所有研究方向及包含的论文数量与 paper_id 列表。"""
    store = _load_store()
    cats: list[str] = store["categories"]
    pmap: dict[str, list[str]] = store["paper_map"]

    cat_to_pids: dict[str, list[str]] = {c: [] for c in cats}
    for pid, p_cats in pmap.items():
        if active_paper_ids is not None and pid not in active_paper_ids:
            continue
        for c in p_cats:
            cat_to_pids.setdefault(c, []).append(pid)

    result = [
        {"name": name, "count": len(pids), "paper_ids": pids}
        for name, pids in sorted(cat_to_pids.items(), key=lambda item: (-len(item[1]), item[0]))
    ]

    if active_paper_ids is not None:
        uncategorized = sorted(pid for pid in active_paper_ids if not pmap.get(pid))
        if uncategorized:
            result.append(
                {
                    "name": UNCATEGORIZED_LABEL,
                    "count": len(uncategorized),
                    "paper_ids": uncategorized,
                }
            )

    return result


def create_category(name: str) -> dict[str, Any]:
    """新建一个研究方向分类文件夹。"""
    norm = normalize_category_name(name)
    if not norm or norm == UNCATEGORIZED_LABEL:
        raise ValueError("研究方向名称不能为空或使用保留词“未分类”")
    store = _load_store()
    if norm not in store["categories"]:
        store["categories"].append(norm)
        _save_store(store)
    return {"name": norm, "created": True}


def rename_category(old_name: str, new_name: str) -> dict[str, Any]:
    """重命名研究方向，并同步更新所有论文的方向标签（不重算向量）。"""
    old_norm = normalize_category_name(old_name)
    new_norm = normalize_category_name(new_name)
    if not old_norm or not new_norm or new_norm == UNCATEGORIZED_LABEL:
        raise ValueError("研究方向名称无效")

    store = _load_store()
    if old_norm not in store["categories"]:
        raise KeyError(f"未找到研究方向：{old_norm}")

    store["categories"] = [c for c in store["categories"] if c != old_norm]
    if new_norm not in store["categories"]:
        store["categories"].append(new_norm)

    affected = 0
    for pid, c_list in list(store["paper_map"].items()):
        if old_norm in c_list:
            updated = [new_norm if c == old_norm else c for c in c_list]
            store["paper_map"][pid] = list(dict.fromkeys(updated))
            affected += 1

    _save_store(store)
    return {"old_name": old_norm, "new_name": new_norm, "affected_papers": affected}


def delete_category(name: str) -> dict[str, Any]:
    """删除指定研究方向标签（仅移出该方向，绝不删除论文实体）。"""
    norm = normalize_category_name(name)
    store = _load_store()
    existed = norm in store["categories"]
    store["categories"] = [c for c in store["categories"] if c != norm]

    affected = 0
    for pid in list(store["paper_map"].keys()):
        if norm in store["paper_map"][pid]:
            remaining = [c for c in store["paper_map"][pid] if c != norm]
            if remaining:
                store["paper_map"][pid] = remaining
            else:
                del store["paper_map"][pid]
            affected += 1

    _save_store(store)
    return {"name": norm, "existed": existed, "affected_papers": affected}


def get_paper_categories(paper_id: str) -> list[str]:
    """获取单篇论文所属的全部研究方向列表。"""
    store = _load_store()
    return list(store["paper_map"].get(str(paper_id), []))


def set_paper_categories(
    paper_id: str,
    categories: list[str],
    append: bool = False,
) -> list[str]:
    """设置或追加单篇论文的多个研究方向（自动去重并注册新方向）。"""
    pid = str(paper_id or "").strip()
    if not pid:
        raise ValueError("paper_id 不能为空")

    cleaned = [
        normalize_category_name(c)
        for c in (categories or [])
        if normalize_category_name(c) and normalize_category_name(c) != UNCATEGORIZED_LABEL
    ]

    store = _load_store()
    existing = list(store["paper_map"].get(pid, [])) if append else []
    merged = list(dict.fromkeys([*existing, *cleaned]))

    if merged:
        store["paper_map"][pid] = merged
        for c in merged:
            if c not in store["categories"]:
                store["categories"].append(c)
    elif pid in store["paper_map"]:
        del store["paper_map"][pid]

    _save_store(store)
    return merged


def remove_paper_from_categories(paper_id: str) -> None:
    """删除论文时清理其分类映射记录。"""
    pid = str(paper_id or "").strip()
    if not pid:
        return
    store = _load_store()
    if pid in store["paper_map"]:
        del store["paper_map"][pid]
        _save_store(store)


def get_paper_ids_by_categories(
    categories: list[str],
    all_paper_ids: set[str] | None = None,
    match_all: bool = False,
) -> list[str]:
    """根据 1 个或多个研究方向筛选匹配的 paper_id 列表（支持 '未分类'）。"""
    target_cats = [normalize_category_name(c) for c in (categories or []) if normalize_category_name(c)]
    if not target_cats:
        return sorted(all_paper_ids) if all_paper_ids is not None else []

    store = _load_store()
    pmap: dict[str, list[str]] = store["paper_map"]
    candidate_ids = sorted(all_paper_ids) if all_paper_ids is not None else sorted(pmap.keys())

    matched: list[str] = []
    for pid in candidate_ids:
        p_cats = set(pmap.get(pid, []))
        if UNCATEGORIZED_LABEL in target_cats and not p_cats:
            matched.append(pid)
            continue
        real_targets = [c for c in target_cats if c != UNCATEGORIZED_LABEL]
        if not real_targets:
            continue
        if match_all:
            if all(c in p_cats for c in real_targets):
                matched.append(pid)
        else:
            if any(c in p_cats for c in real_targets):
                matched.append(pid)

    return matched


def _parse_json_dict(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    else:
        brace = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace:
            cleaned = brace.group(0).strip()
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("大模型返回不是 JSON 对象")
    return parsed


def auto_classify_papers(
    papers: list[dict[str, Any]],
    overwrite_existing: bool = False,
) -> dict[str, list[str]]:
    """使用大模型将一批论文自动归入 1~3 个中文研究方向（优先复用已有方向，交叉论文自动多标签）。"""
    store = _load_store()
    existing_cats = list(store["categories"])
    pmap = store["paper_map"]

    targets = [
        p
        for p in papers
        if p.get("paper_id") and (overwrite_existing or not pmap.get(str(p["paper_id"])))
    ]
    if not targets:
        return {str(p["paper_id"]): list(pmap.get(str(p["paper_id"]), [])) for p in papers if p.get("paper_id")}

    # 分批处理，避免单次列表过长
    results: dict[str, list[str]] = {}
    batch_size = 20
    llm = get_llm(temperature=0.0, enable_thinking=False)

    for start in range(0, len(targets), batch_size):
        batch = targets[start : start + batch_size]
        paper_lines = []
        for p in batch:
            snippet = str(p.get("snippet") or "").replace("\n", " ")[:260]
            paper_lines.append(
                f"- paper_id: {p['paper_id']}\n"
                f"  title: {p.get('title', '')}\n"
                f"  venue: {p.get('venue', '')}\n"
                f"  excerpt: {snippet}"
            )

        existing_str = "、".join(existing_cats) if existing_cats else "（暂无，请根据论文实际领域创建简练规范的中文研究方向名）"
        prompt = f"""你是一个学术文献管理专家。请为下面每篇论文分配 **1 至 3 个**简练规范的中文研究方向标签，便于按方向整理文献库。

规则：
1. 若某篇论文与【已有研究方向】匹配，**必须优先复用已有名称**，避免出现同义重复分类（例如已有“射频指纹识别”就不要另建“RFFI识别”）。
2. 若论文属于跨领域交叉研究，可同时分配 2~3 个方向（例如“开放集识别”+“无线与射频安全”，或“轴承故障诊断”+“深度学习可解释性”）。
3. 分类名保持学术、简练（通常 4~10 个汉字，如：射频指纹识别、开放集识别、神经网络谱偏差、频域分析、轴承故障诊断、时间序列可解释性、无线通信对抗攻击）。

【已有研究方向】
{existing_str}

【待分类论文列表】
{chr(10).join(paper_lines)}

请严格只输出一个 JSON 对象，key 为 paper_id，value 为方向数组，例如：
{{
  "2411.03636v1": ["射频指纹识别", "跨域泛化"],
  "2206.00390v2": ["轴承故障诊断", "深度学习可解释性"]
}}
"""
        try:
            reply = llm.invoke(prompt)
            parsed = _parse_json_dict(str(reply.content))
            for p in batch:
                pid = str(p["paper_id"])
                raw_cats = parsed.get(pid)
                if isinstance(raw_cats, list) and raw_cats:
                    saved = set_paper_categories(pid, [str(c) for c in raw_cats[:3]], append=False)
                    results[pid] = saved
                    for c in saved:
                        if c not in existing_cats:
                            existing_cats.append(c)
        except Exception as exc:
            print(f"⚠️ 自动归类异常：{exc}")

    return results


def auto_classify_single_paper(
    paper_id: str,
    title: str,
    snippet: str = "",
    venue: str = "",
    hint_categories: list[str] | None = None,
) -> list[str]:
    """为单篇新入库论文自动分配 1~3 个研究方向，并合并显式提示的方向标签。"""
    current = get_paper_categories(paper_id)
    if not current:
        auto_classify_papers(
            [{"paper_id": paper_id, "title": title, "venue": venue, "snippet": snippet[:500]}],
            overwrite_existing=False,
        )
    if hint_categories:
        return set_paper_categories(paper_id, hint_categories, append=True)
    return get_paper_categories(paper_id)
