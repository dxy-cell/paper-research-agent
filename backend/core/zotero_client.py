"""Zotero 桌面端本地 HTTP 接口联动模块（方法二：127.0.0.1:23119）。

功能：
1. 检测本机 Zotero 桌面端是否正在运行，以及当前选中的 Zotero 分类文件夹（Connector API）。
2. 一键将 AI 检索/知识库中的论文（含标题、作者、期刊/会议、年份、多方向标签与 PDF 原文件）
   推送保存至 Zotero 桌面端（自动匹配同名 Zotero 分类或存入当前选中分类）。
3. 若用户在 Zotero 设置 -> 高级 中勾选了“允许本地其他应用与 Zotero 通信”，还支持直接读取本地分类与文献。
4. 兜底提供标准 BibTeX (.bib) 导出，即使未开 Zotero 也能随时导入。
"""

import json
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import httpx

from core.config import PDF_DIR, ZOTERO_LOCAL_URL
from core.paper_metadata import ARXIV_ID_RE
from core.vector_store import find_existing_paper

_CONNECTOR_HEADERS = {
    "X-Zotero-Connector-API-Version": "3",
    "Content-Type": "application/json",
}


def _resolve_zotero_url(base_url: str | None = None) -> str:
    return (base_url or os.getenv("ZOTERO_LOCAL_URL") or ZOTERO_LOCAL_URL).strip().rstrip("/")


def check_zotero_status(base_url: str | None = None) -> dict[str, Any]:
    """检测 Zotero 桌面端 (127.0.0.1:23119) 运行状态、当前选中分类与本地读取权限。"""
    url = _resolve_zotero_url(base_url)

    try:
        with httpx.Client(trust_env=False, timeout=2.5) as client:
            ping_resp = client.get(f"{url}/connector/ping", headers=_CONNECTOR_HEADERS)
            if ping_resp.status_code >= 400:
                return {
                    "running": False,
                    "local_api_enabled": False,
                    "base_url": url,
                    "selected_collection": None,
                    "targets": [],
                    "collections": [],
                    "message": f"Zotero Connector 响应异常 ({ping_resp.status_code})",
                }

            selected_collection: dict[str, Any] | None = None
            targets: list[dict[str, Any]] = []
            try:
                sel_resp = client.post(
                    f"{url}/connector/getSelectedCollection",
                    headers=_CONNECTOR_HEADERS,
                    json={},
                )
                if sel_resp.status_code == 200 and sel_resp.text.strip():
                    sel_data = sel_resp.json()
                    if isinstance(sel_data, dict):
                        selected_collection = {
                            "id": sel_data.get("id"),
                            "name": sel_data.get("name") or sel_data.get("libraryName") or "我的文库",
                            "libraryID": sel_data.get("libraryID", 1),
                        }
                        raw_targets = sel_data.get("targets") or []
                        if isinstance(raw_targets, list):
                            targets = [t for t in raw_targets if isinstance(t, dict)]
            except Exception:
                pass

            local_api_enabled = False
            collections: list[dict[str, Any]] = []
            try:
                api_resp = client.get(f"{url}/api/users/0/collections?limit=100")
                if api_resp.status_code == 200:
                    local_api_enabled = True
                    raw_cols = api_resp.json()
                    if isinstance(raw_cols, list):
                        for c in raw_cols:
                            data = c.get("data") or {}
                            collections.append(
                                {
                                    "key": c.get("key") or data.get("key") or "",
                                    "name": data.get("name") or "",
                                    "parentCollection": data.get("parentCollection") or False,
                                }
                            )
            except Exception:
                pass

            return {
                "running": True,
                "local_api_enabled": local_api_enabled,
                "base_url": url,
                "selected_collection": selected_collection,
                "targets": targets,
                "collections": collections,
                "message": "已连接到本地 Zotero 桌面端",
            }
    except Exception:
        return {
            "running": False,
            "local_api_enabled": False,
            "base_url": url,
            "selected_collection": None,
            "targets": [],
            "collections": [],
            "message": "未检测到正在运行的 Zotero 桌面端（请先打开本机 Zotero 软件）",
        }


def _split_creators(authors_str: str) -> list[dict[str, str]]:
    """将逗号分隔的作者字符串转为 Zotero creators 结构。"""
    raw = str(authors_str or "").strip()
    if not raw or raw == "未知作者":
        return []
    raw = re.sub(r"\s+et\s+al\.?$", "", raw, flags=re.IGNORECASE).strip()
    creators: list[dict[str, str]] = []
    for part in raw.split(","):
        name = part.strip()
        if not name:
            continue
        tokens = name.split()
        if len(tokens) == 1:
            creators.append({"lastName": tokens[0], "firstName": "", "creatorType": "author"})
        else:
            creators.append(
                {
                    "firstName": " ".join(tokens[:-1]),
                    "lastName": tokens[-1],
                    "creatorType": "author",
                }
            )
    return creators


def _infer_item_type_and_venue(venue: str) -> tuple[str, dict[str, str]]:
    """根据期刊/会议名称推断 Zotero 条目类型与出版物字段。"""
    v = str(venue or "").strip()
    lower = v.lower()
    if not v or "arxiv" in lower or v == "未标注期刊/会议":
        return "preprint", {"repository": "arXiv"} if "arxiv" in lower else {}

    conf_keywords = (
        "conference",
        "iclr",
        "icml",
        "neurips",
        "nips",
        "cvpr",
        "iccv",
        "eccv",
        "aaai",
        "ijcai",
        "acl",
        "emnlp",
        "kdd",
        "infocom",
        "icassp",
        "globecom",
        "icarcv",
        "proceedings",
        "symposium",
        "workshop",
    )
    if any(kw in lower for kw in conf_keywords):
        return "conferencePaper", {"proceedingsTitle": v, "conferenceName": v}

    return "journalArticle", {"publicationTitle": v}


def _build_zotero_item(
    paper: dict[str, Any],
    extra_tags: list[str] | None = None,
) -> tuple[dict[str, Any], list[str], Path | None]:
    """将本系统论文对象转化为 Zotero Connector 标准保存条目，并定位本地 PDF 原文件。"""
    pid = str(paper.get("paper_id") or "").strip()
    title = str(paper.get("title") or pid or "Untitled Paper").strip()
    venue = str(paper.get("venue") or "").strip()
    year = str(paper.get("year") or "").strip()
    authors = str(paper.get("authors") or "").strip()

    item_type, venue_fields = _infer_item_type_and_venue(venue)
    arxiv_match = ARXIV_ID_RE.match(pid)
    entry_url = str(paper.get("entry_id") or "").strip()
    if not entry_url and arxiv_match:
        entry_url = f"https://arxiv.org/abs/{arxiv_match.group(1)}"

    tags_list = list(
        dict.fromkeys(
            str(t).strip()
            for t in [*(paper.get("categories") or []), *(extra_tags or [])]
            if str(t).strip()
        )
    )

    pdf_path: Path | None = None
    source_file = str(paper.get("source_file") or "").strip()
    if source_file and (PDF_DIR / source_file).is_file():
        pdf_path = PDF_DIR / source_file
    elif pid and (PDF_DIR / f"{pid}.pdf").is_file():
        pdf_path = PDF_DIR / f"{pid}.pdf"

    item_id = f"pra-item-{uuid.uuid4().hex[:10]}"
    item: dict[str, Any] = {
        "id": item_id,
        "itemType": item_type,
        "title": title,
        "creators": _split_creators(authors),
        "date": year,
        "abstractNote": str(paper.get("summary") or paper.get("relevance_reason") or "").strip(),
        "url": entry_url,
        "extra": f"arXiv:{pid}" if arxiv_match else "",
        "tags": [{"tag": t} for t in tags_list],
        **venue_fields,
    }
    return item, tags_list, pdf_path


def save_papers_to_zotero(
    papers: list[dict[str, Any]],
    target_collection_id: str | None = None,
    extra_tags: list[str] | None = None,
    fastapi_base_url: str = "http://127.0.0.1:8000",
    base_url: str | None = None,
) -> dict[str, Any]:
    """通过 127.0.0.1:23119 Connector 接口一键将论文（含作者/期刊/多方向标签/PDF）存入 Zotero。"""
    if not papers:
        raise ValueError("待保存到 Zotero 的论文列表为空")

    status = check_zotero_status(base_url=base_url)
    if not status["running"]:
        raise ConnectionError(status["message"])

    url = status["base_url"]
    effective_target_id = target_collection_id
    target_name = (status.get("selected_collection") or {}).get("name") or "当前 Zotero 选中分类"

    if effective_target_id and status.get("targets"):
        matched_tgt = next(
            (tgt for tgt in status["targets"] if str(tgt.get("id")) == str(effective_target_id)),
            None,
        )
        if matched_tgt and matched_tgt.get("name"):
            target_name = str(matched_tgt["name"])

    # 若未显式指定 target_collection_id，尝试按论文的研究方向名自动匹配 Zotero 已有目标分类
    if not effective_target_id and status.get("targets"):
        first_cats = [str(c).strip().lower() for c in (papers[0].get("categories") or []) if str(c).strip()]
        for tgt in status["targets"]:
            tgt_name = str(tgt.get("name") or "").strip()
            if tgt_name.lower() in first_cats:
                effective_target_id = tgt.get("id")
                target_name = tgt_name
                break

    zotero_items: list[dict[str, Any]] = []
    item_pdf_pairs: list[tuple[dict[str, Any], Path | None]] = []
    all_tags: list[str] = []
    for p in papers:
        z_item, item_tags, pdf_path = _build_zotero_item(
            p,
            extra_tags=extra_tags,
        )
        zotero_items.append(z_item)
        item_pdf_pairs.append((z_item, pdf_path))
        for t in item_tags:
            if t not in all_tags:
                all_tags.append(t)

    session_id = f"pra-{uuid.uuid4().hex[:12]}"
    primary_uri = zotero_items[0].get("url") or "https://arxiv.org"
    attachments_saved = 0

    with httpx.Client(trust_env=False, timeout=30.0) as client:
        save_resp = client.post(
            f"{url}/connector/saveItems",
            headers=_CONNECTOR_HEADERS,
            json={
                "items": zotero_items,
                "uri": primary_uri,
                "sessionID": session_id,
            },
        )
        if save_resp.status_code not in (200, 201):
            raise RuntimeError(f"Zotero 保存失败 ({save_resp.status_code}): {save_resp.text[:200]}")

        for z_item, pdf_path in item_pdf_pairs:
            if not pdf_path or not pdf_path.is_file():
                continue
            try:
                pdf_bytes = pdf_path.read_bytes()
                clean_title = re.sub(r"\s+", " ", str(z_item.get("title") or "paper")).strip()[:80]
                x_metadata = json.dumps(
                    {
                        "sessionID": session_id,
                        "parentItemID": z_item["id"],
                        "title": f"{clean_title}.pdf",
                        "url": z_item.get("url") or "",
                    },
                    ensure_ascii=True,
                )
                att_resp = client.post(
                    f"{url}/connector/saveAttachment",
                    headers={
                        "X-Zotero-Connector-API-Version": "3",
                        "Content-Type": "application/pdf",
                        "Content-Length": str(len(pdf_bytes)),
                        "X-Metadata": x_metadata,
                    },
                    content=pdf_bytes,
                )
                if att_resp.status_code in (200, 201):
                    attachments_saved += 1
            except Exception:
                pass

        if effective_target_id or all_tags:
            try:
                update_payload: dict[str, Any] = {"sessionID": session_id}
                if effective_target_id:
                    update_payload["target"] = effective_target_id
                if all_tags:
                    update_payload["tags"] = all_tags
                client.post(
                    f"{url}/connector/updateSession",
                    headers=_CONNECTOR_HEADERS,
                    json=update_payload,
                    timeout=5.0,
                )
            except Exception:
                pass

    att_note = f"，含 {attachments_saved} 份 PDF 附件" if attachments_saved > 0 else ""
    return {
        "saved_count": len(zotero_items),
        "attachments_saved": attachments_saved,
        "target_collection_id": effective_target_id,
        "target_collection_name": target_name,
        "applied_tags": all_tags,
        "session_id": session_id,
        "message": f"已成功将 {len(zotero_items)} 篇论文发送至 Zotero（目标位置：{target_name}{att_note}）",
    }


def list_zotero_local_items(
    collection_key: str | None = None,
    limit: int = 50,
    base_url: str | None = None,
) -> dict[str, Any]:
    """当用户在 Zotero 开启本地通信权限时，通过 127.0.0.1:23119 读取 Zotero 分类与文献列表。"""
    status = check_zotero_status(base_url=base_url)
    if not status["running"]:
        return {
            "running": False,
            "local_api_enabled": False,
            "collections": [],
            "items": [],
            "message": status["message"],
        }

    if not status["local_api_enabled"]:
        return {
            "running": True,
            "local_api_enabled": False,
            "collections": [],
            "items": [],
            "message": "Zotero 正在运行（已支持一键保存），如需在本系统读取 Zotero 文献列表，请在 Zotero 顶部菜单「编辑 -> 设置 -> 高级」中勾选“允许此计算机上的其他应用程序与 Zotero 通信”。",
        }

    url = status["base_url"]
    col_map = {c["key"]: c["name"] for c in status["collections"] if c.get("key")}
    endpoint = (
        f"{url}/api/users/0/collections/{collection_key}/items/top?limit={limit}"
        if collection_key
        else f"{url}/api/users/0/items/top?limit={limit}"
    )

    items_out: list[dict[str, Any]] = []
    with httpx.Client(trust_env=False, timeout=8.0) as client:
        resp = client.get(endpoint)
        resp.raise_for_status()
        for raw in resp.json():
            data = raw.get("data") or {}
            if data.get("itemType") in {"attachment", "note", "annotation"}:
                continue
            title = str(data.get("title") or "").strip()
            if not title:
                continue
            creators = [
                " ".join(x for x in [c.get("firstName", ""), c.get("lastName", ""), c.get("name", "")] if x).strip()
                for c in (data.get("creators") or [])
            ]
            col_names = [col_map[k] for k in (data.get("collections") or []) if k in col_map]
            existing = find_existing_paper(title=title)
            items_out.append(
                {
                    "zotero_key": raw.get("key") or data.get("key") or "",
                    "title": title,
                    "authors": ", ".join(c for c in creators if c) or "未知作者",
                    "year": str(data.get("date") or "")[:4],
                    "venue": str(
                        data.get("publicationTitle")
                        or data.get("proceedingsTitle")
                        or data.get("conferenceName")
                        or ""
                    ),
                    "collections": col_names,
                    "already_indexed": existing is not None,
                    "indexed_paper_id": existing["paper_id"] if existing else "",
                }
            )

    return {
        "running": True,
        "local_api_enabled": True,
        "collections": status["collections"],
        "items": items_out,
        "message": f"已从 Zotero 读取 {len(items_out)} 篇文献",
    }


def export_papers_bibtex(papers: list[dict[str, Any]]) -> str:
    """将论文列表导出为标准 BibTeX (.bib) 字符串（含多方向 keywords，方便随时导入 Zotero）。"""
    entries: list[str] = []
    for idx, p in enumerate(papers, start=1):
        pid = str(p.get("paper_id") or f"paper{idx}")
        cite_key = re.sub(r"[^a-zA-Z0-9_]+", "_", pid)
        title = str(p.get("title") or "Untitled").replace("{", "").replace("}", "")
        authors = str(p.get("authors") or "Unknown").replace(" et al.", " and others")
        year = str(p.get("year") or "2024")[:4]
        venue = str(p.get("venue") or "arXiv Preprint")
        item_type, _ = _infer_item_type_and_venue(venue)
        keywords = ", ".join(str(c) for c in (p.get("categories") or []) if str(c).strip())

        if item_type == "conferencePaper":
            entry_head = f"@inproceedings{{{cite_key},"
            venue_line = f"  booktitle = {{{venue}}},"
        else:
            entry_head = f"@article{{{cite_key},"
            venue_line = f"  journal   = {{{venue}}},"

        lines = [
            entry_head,
            f"  title     = {{{title}}},",
            f"  author    = {{{authors}}},",
            f"  year      = {{{year}}},",
            venue_line,
        ]
        if keywords:
            lines.append(f"  keywords  = {{{keywords}}},")
        if ARXIV_ID_RE.match(pid):
            lines.append(f"  eprint    = {{{pid}}},")
        lines.append("}")
        entries.append("\n".join(lines))

    return "\n\n".join(entries)
