"""科研调研报告与精读问答记录的本地 JSON 持久化管理模块。"""

import json
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from core.config import DATA_DIR

RESEARCH_HISTORY_PATH = DATA_DIR / "research_history.json"
CHAT_HISTORY_PATH = DATA_DIR / "chat_history.json"

MAX_RESEARCH_RECORDS = 100
MAX_CHAT_RECORDS = 200

_LOCK = threading.Lock()


def _load_records(path: Path) -> list[dict[str, Any]]:
    """安全读取 JSON 历史列表，损坏或不存在时返回空列表。"""
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [row for row in data if isinstance(row, dict)]
    except Exception:
        pass
    return []


def _save_records(path: Path, records: list[dict[str, Any]]) -> None:
    """使用临时文件原子写回 JSON，防止并发写入或异常中断损坏文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def save_research_record(result: dict[str, Any], min_score: int = 7) -> dict[str, Any]:
    """保存一条完整的科研调研结果（含报告、命中论文、过程日志与引用溯源）。"""
    record_id = f"res_{int(time.time() * 1000)}_{uuid4().hex[:6]}"
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    record = {
        "id": record_id,
        "history_id": record_id,
        "created_at": created_at,
        "min_score": int(min_score),
        "topic": str(result.get("topic") or ""),
        "requested_count": int(result.get("requested_count") or 0),
        "count_from_prompt": bool(result.get("count_from_prompt", False)),
        "suggested_categories": list(result.get("suggested_categories") or []),
        "actual_count": int(result.get("actual_count") or 0),
        "is_shortfall": bool(result.get("is_shortfall", False)),
        "shortfall_notice": str(result.get("shortfall_notice") or ""),
        "term_mappings": list(result.get("term_mappings") or []),
        "arxiv_queries": list(result.get("arxiv_queries") or []),
        "selected_papers": list(result.get("selected_papers") or []),
        "indexed_papers": list(result.get("indexed_papers") or []),
        "steps_log": list(result.get("steps_log") or []),
        "report": str(result.get("report") or ""),
        "citations": list(result.get("citations") or []),
    }

    with _LOCK:
        records = _load_records(RESEARCH_HISTORY_PATH)
        records.insert(0, record)
        records = records[:MAX_RESEARCH_RECORDS]
        _save_records(RESEARCH_HISTORY_PATH, records)

    return record


def list_research_records(limit: int = 50) -> list[dict[str, Any]]:
    """返回按时间倒序排列的调研历史摘要列表。"""
    with _LOCK:
        records = _load_records(RESEARCH_HISTORY_PATH)

    summaries: list[dict[str, Any]] = []
    for item in records[: max(1, limit)]:
        summaries.append(
            {
                "id": item.get("id", ""),
                "created_at": item.get("created_at", ""),
                "topic": item.get("topic", ""),
                "requested_count": item.get("requested_count", 0),
                "actual_count": item.get("actual_count", 0),
                "is_shortfall": bool(item.get("is_shortfall", False)),
                "min_score": item.get("min_score", 7),
                "suggested_categories": item.get("suggested_categories") or [],
            }
        )
    return summaries


def get_research_record(record_id: str) -> dict[str, Any] | None:
    """按记录 ID 读取完整调研结果。"""
    with _LOCK:
        records = _load_records(RESEARCH_HISTORY_PATH)
    for item in records:
        if item.get("id") == record_id:
            return item
    return None


def delete_research_record(record_id: str) -> bool:
    """删除指定 ID 的调研历史。"""
    with _LOCK:
        records = _load_records(RESEARCH_HISTORY_PATH)
        filtered = [item for item in records if item.get("id") != record_id]
        if len(filtered) == len(records):
            return False
        _save_records(RESEARCH_HISTORY_PATH, filtered)
    return True


def save_chat_record(
    question: str,
    answer: str,
    citations: list[dict[str, Any]],
    scope_label: str = "全部文献",
    paper_ids: list[str] | None = None,
    categories: list[str] | None = None,
) -> dict[str, Any]:
    """保存一条精读问答记录。"""
    record_id = f"chat_{int(time.time() * 1000)}_{uuid4().hex[:6]}"
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    record = {
        "id": record_id,
        "created_at": created_at,
        "question": str(question or ""),
        "answer": str(answer or ""),
        "citations": list(citations or []),
        "scope_label": str(scope_label or "全部文献"),
        "paper_ids": list(paper_ids) if paper_ids else [],
        "categories": list(categories) if categories else [],
    }

    with _LOCK:
        records = _load_records(CHAT_HISTORY_PATH)
        records.insert(0, record)
        records = records[:MAX_CHAT_RECORDS]
        _save_records(CHAT_HISTORY_PATH, records)

    return record


def list_chat_records(limit: int = 100) -> list[dict[str, Any]]:
    """返回按时间倒序排列的精读问答记录列表。"""
    with _LOCK:
        records = _load_records(CHAT_HISTORY_PATH)
    return records[: max(1, limit)]


def delete_chat_record(record_id: str) -> bool:
    """删除指定 ID 的精读问答记录。"""
    with _LOCK:
        records = _load_records(CHAT_HISTORY_PATH)
        filtered = [item for item in records if item.get("id") != record_id]
        if len(filtered) == len(records):
            return False
        _save_records(CHAT_HISTORY_PATH, filtered)
    return True


def clear_chat_records() -> int:
    """清空全部精读问答记录，返回清理条数。"""
    with _LOCK:
        records = _load_records(CHAT_HISTORY_PATH)
        count = len(records)
        if count > 0:
            _save_records(CHAT_HISTORY_PATH, [])
    return count
