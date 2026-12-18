"""论文作者、年份与期刊/会议（Venue）元数据自动补全模块。

补全策略：
1. 若 paper_id 属于 arXiv 编号（如 1806.08734v3），优先读取 arXiv journal_ref 与 comment（如 Accepted at ICCV2023）。
2. 若仍未识别到正式发表期刊/会议，再查询 OpenAlex 公开学术库获取期刊/会议名称与作者。
3. 支持内存 + 本地 JSON 缓存（data/metadata_cache.json），避免对同一篇论文重复联网查询。
"""

import difflib
import json
import re
import sys
import urllib.parse
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import arxiv
import httpx

from core.config import DATA_DIR

ARXIV_ID_RE = re.compile(r"^(\d{4}\.\d{4,5})(?:v\d+)?$")
_CACHE_PATH = DATA_DIR / "metadata_cache.json"
_METADATA_CACHE: dict[str, dict[str, str]] = {}

_KNOWN_VENUES = (
    "ICLR",
    "ICML",
    "NeurIPS",
    "NIPS",
    "CVPR",
    "ICCV",
    "ECCV",
    "AAAI",
    "IJCAI",
    "ACL",
    "EMNLP",
    "NAACL",
    "KDD",
    "WWW",
    "SIGIR",
    "INFOCOM",
    "ICASSP",
    "GLOBECOM",
    "ICC",
    "ACM MM",
    "SIGMOD",
    "VLDB",
)

_IGNORED_OPENALEX_SOURCES = {
    "arxiv",
    "arxiv (cornell university)",
    "zenodo",
    "zenodo (cern european organization for nuclear research)",
    "biorxiv",
    "medrxiv",
    "ssrn electronic journal",
}


def _load_cache() -> None:
    if _METADATA_CACHE or not _CACHE_PATH.is_file():
        return
    try:
        raw = json.loads(_CACHE_PATH.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for k, v in raw.items():
                if isinstance(v, dict):
                    _METADATA_CACHE[str(k)] = {str(kk): str(vv) for kk, vv in v.items()}
    except Exception:
        pass


def _save_cache() -> None:
    try:
        _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        _CACHE_PATH.write_text(
            json.dumps(_METADATA_CACHE, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


def _clean_space(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _format_authors(author_names: list[str], limit: int = 6) -> str:
    cleaned = [_clean_space(name) for name in author_names if _clean_space(name)]
    if not cleaned:
        return ""
    if len(cleaned) > limit:
        return ", ".join(cleaned[:limit]) + " et al."
    return ", ".join(cleaned)


def parse_venue_from_arxiv(journal_ref: str | None, comment: str | None) -> str:
    """从 arXiv 的 journal_ref 或 comment 字段提取简洁规范的期刊/会议名称。"""
    jref = _clean_space(journal_ref or "")
    if jref:
        trimmed = re.split(r",\s*(?:vol\.|pp\.|no\.|\d{4}\b)", jref, maxsplit=1, flags=re.IGNORECASE)[0].strip()
        # 去掉末尾多余的卷号页码（如 Data Mining and Knowledge Discovery 33 (2019) 1183-1222）
        trimmed = re.sub(r"\s+\d+\s*\(\d{4}\)\s*[\d-]+$", "", trimmed).strip()
        return trimmed or jref

    cmt = _clean_space(comment or "")
    if not cmt:
        return ""

    # 1. 优先识别括号内的标准缩写+年份，例如 (ICLR 2019)
    paren_match = re.search(
        r"\(((?:" + "|".join(_KNOWN_VENUES) + r")\s*['’]?\d{2,4})\)",
        cmt,
        re.IGNORECASE,
    )
    if paren_match:
        return _clean_space(re.sub(r"([A-Za-z])(\d{4})", r"\1 \2", paren_match.group(1)))

    # 2. 识别 Accepted at / Accepted by / Published in 等描述
    acc_match = re.search(
        r"(?:accepted|published|appear(?:s|ing)?)\s+(?:at|in|by|to|for\s+publication\s+at)\s+([^.;,\n]+)",
        cmt,
        re.IGNORECASE,
    )
    if acc_match:
        candidate = _clean_space(acc_match.group(1))
        candidate = re.sub(r"([A-Za-z])(\d{4})", r"\1 \2", candidate)
        # 若里面本身包含 (ICLR 2019) 缩写，返回更简练的缩写
        inner_paren = re.search(r"\(([^)]+\d{4})\)", candidate)
        if inner_paren and len(inner_paren.group(1)) <= 20:
            return _clean_space(inner_paren.group(1))
        return candidate[:80]

    # 3. 兜底匹配常见顶会缩写 + 年份
    venue_match = re.search(
        r"\b((?:" + "|".join(_KNOWN_VENUES) + r")\s*[-]?\s*\d{4})\b",
        cmt,
        re.IGNORECASE,
    )
    if venue_match:
        return _clean_space(re.sub(r"([A-Za-z])(\d{4})", r"\1 \2", venue_match.group(1)))

    return ""


def lookup_openalex_venue_and_authors(
    arxiv_base_id: str = "",
    title: str = "",
) -> dict[str, str]:
    """通过 OpenAlex 公开学术 API 查询论文的期刊/会议、作者和发表年份。"""
    headers = {"User-Agent": "PaperResearchAgent/0.2"}
    work: dict[str, Any] | None = None

    try:
        with httpx.Client(timeout=6.0, headers=headers, follow_redirects=True) as client:
            if arxiv_base_id:
                url = f"https://api.openalex.org/works?filter=ids.arxiv:https://arxiv.org/abs/{arxiv_base_id}"
                resp = client.get(url)
                if resp.status_code == 200:
                    results = resp.json().get("results") or []
                    if results:
                        work = results[0]

            if work is None and len(_clean_space(title)) >= 10:
                encoded = urllib.parse.quote(_clean_space(title))
                url = f"https://api.openalex.org/works?search={encoded}&per-page=1"
                resp = client.get(url)
                if resp.status_code == 200:
                    results = resp.json().get("results") or []
                    if results:
                        candidate = results[0]
                        hit_title = _clean_space(candidate.get("title") or "")
                        ratio = difflib.SequenceMatcher(
                            None,
                            _clean_space(title).lower(),
                            hit_title.lower(),
                        ).ratio()
                        if ratio >= 0.84:
                            work = candidate
    except Exception:
        return {}

    if not isinstance(work, dict):
        return {}

    authors_list = [
        str((auth.get("author") or {}).get("display_name") or "")
        for auth in (work.get("authorships") or [])
        if isinstance(auth, dict)
    ]
    authors = _format_authors(authors_list)
    year = str(work.get("publication_year") or "").strip()

    source = (work.get("primary_location") or {}).get("source") or {}
    source_name = _clean_space(source.get("display_name") or "")
    if source_name.lower() in _IGNORED_OPENALEX_SOURCES:
        source_name = ""

    # 若主位置是 arXiv，继续检查其他 locations 里是否有正式期刊/会议
    if not source_name:
        for loc in work.get("locations") or []:
            if not isinstance(loc, dict):
                continue
            src = (loc.get("source") or {}).get("display_name") or ""
            cleaned_src = _clean_space(src)
            if cleaned_src and cleaned_src.lower() not in _IGNORED_OPENALEX_SOURCES:
                source_name = cleaned_src
                break

    return {
        "authors": authors,
        "year": year,
        "venue": source_name,
    }


def enrich_paper_metadata(
    paper_id: str = "",
    title: str = "",
    authors: str = "",
    year: str = "",
    venue: str = "",
) -> dict[str, str]:
    """自动补全单篇论文的 title、authors、year、venue（支持缓存）。"""
    _load_cache()
    pid = str(paper_id or "").strip()
    cache_key = pid or _clean_space(title).lower()

    cached = _METADATA_CACHE.get(cache_key, {}) if cache_key else {}
    cur_title = _clean_space(title) or cached.get("title", "")
    cur_authors = _clean_space(authors) or cached.get("authors", "")
    cur_year = _clean_space(year) or cached.get("year", "")
    cur_venue = _clean_space(venue) or cached.get("venue", "")

    arxiv_match = ARXIV_ID_RE.match(pid)
    is_arxiv = bool(arxiv_match)
    need_lookup = not cur_authors or not cur_year or not cur_venue or cur_venue in {"arXiv Preprint", "未标注期刊/会议"}

    if is_arxiv and need_lookup and cache_key not in _METADATA_CACHE:
        arxiv_base = arxiv_match.group(1)
        try:
            client = arxiv.Client(page_size=1, delay_seconds=0.3, num_retries=2)
            results = list(client.results(arxiv.Search(id_list=[pid])))
            if results:
                r = results[0]
                if not cur_title:
                    cur_title = _clean_space(r.title)
                if not cur_authors:
                    cur_authors = _format_authors([a.name for a in (r.authors or [])])
                if not cur_year and r.published:
                    cur_year = str(r.published.year)
                parsed_venue = parse_venue_from_arxiv(r.journal_ref, r.comment)
                if parsed_venue:
                    cur_venue = parsed_venue
        except Exception:
            pass

        if not cur_venue:
            oa = lookup_openalex_venue_and_authors(arxiv_base_id=arxiv_base, title=cur_title)
            if oa.get("venue"):
                cur_venue = oa["venue"]
            if not cur_authors and oa.get("authors"):
                cur_authors = oa["authors"]
            if not cur_year and oa.get("year"):
                cur_year = oa["year"]

    elif not is_arxiv and need_lookup and len(cur_title) >= 10 and cache_key not in _METADATA_CACHE:
        oa = lookup_openalex_venue_and_authors(title=cur_title)
        if not cur_venue and oa.get("venue"):
            cur_venue = oa["venue"]
        if not cur_authors and oa.get("authors"):
            cur_authors = oa["authors"]
        if not cur_year and oa.get("year"):
            cur_year = oa["year"]

    if not cur_venue:
        cur_venue = "arXiv Preprint" if is_arxiv else "未标注期刊/会议"
    if not cur_authors:
        cur_authors = "未知作者"

    result = {
        "title": cur_title or pid or "Untitled Paper",
        "authors": cur_authors,
        "year": cur_year,
        "venue": cur_venue,
    }
    if cache_key:
        _METADATA_CACHE[cache_key] = result
        _save_cache()
    return result
