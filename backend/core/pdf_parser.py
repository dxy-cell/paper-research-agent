"""第 3 步：学术论文 PDF 解析与按页/章节分块模块。

核心能力：
1. 使用 pymupdf4llm 将双栏/带表格的论文 PDF 转为保留结构信息的 Markdown（按页输出）。
2. 自动识别当前文本所属的论文章节（Abstract / Introduction / Method / Experiments / Limitations 等）。
3. 使用 RecursiveCharacterTextSplitter 对过长页面做语义切分，同时保留 {paper_id, title, page, section} 元数据，
   方便后续第 3~7 步实现精确到“哪篇论文、第几页、哪一章”的引用溯源。
"""

import base64
import re
import sys
from pathlib import Path

# 保证在 VS Code 中直接点击 ▶ 运行本文件时能正确导入 core.*
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import pymupdf
import pymupdf4llm
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter

from core.config import PDF_DIR
from core.llm import get_vision_llm
from core.paper_metadata import enrich_paper_metadata

# 常见英文学术论文章节识别规则（按顺序匹配标题行）
_SECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Abstract", re.compile(r"^(?:#+\s*)?abstract\b", re.IGNORECASE)),
    (
        "Introduction",
        re.compile(r"^(?:#+\s*)?(?:\d+\.?\s+)?introduction\b", re.IGNORECASE),
    ),
    (
        "Related Work",
        re.compile(
            r"^(?:#+\s*)?(?:\d+\.?\s+)?(?:related\s+work|background|preliminaries)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Methodology",
        re.compile(
            r"^(?:#+\s*)?(?:\d+\.?\s+)?(?:method(?:ology)?|approach|proposed\s+method|framework|model)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Experiments",
        re.compile(
            r"^(?:#+\s*)?(?:\d+\.?\s+)?(?:experiments?|evaluation|experimental\s+results?|results(?:\s+and\s+discussion)?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Limitations",
        re.compile(
            r"^(?:#+\s*)?(?:\d+\.?\s+)?(?:limitations?|broader\s+impact|future\s+work)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Conclusion",
        re.compile(
            r"^(?:#+\s*)?(?:\d+\.?\s+)?(?:conclusions?|summary)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "References",
        re.compile(
            r"^(?:#+\s*)?(?:references|bibliography)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Appendix",
        re.compile(
            r"^(?:#+\s*)?(?:appendix|supplementary)\b",
            re.IGNORECASE,
        ),
    ),
]


def make_paper_id(pdf_path: str | Path, explicit_id: str | None = None) -> str:
    """生成稳定的论文唯一标识（仅保留字母、数字、点、下划线、短横线）。"""
    raw = explicit_id.strip() if explicit_id and explicit_id.strip() else Path(pdf_path).stem
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw).strip("_")
    return cleaned or "paper"


def _normalize_heading_line(raw_line: str) -> str:
    """剥离 Markdown 标题符号与加粗/斜体标记，便于匹配章节名。"""
    return raw_line.strip().lstrip("#").strip().strip("*_").strip()


def _split_page_by_headings(page_text: str) -> list[str]:
    """先按 Markdown 标题或独立章节行切分，避免把 Experiments 和 References 混在同一块里。"""
    blocks: list[str] = []
    current_lines: list[str] = []

    for line in page_text.splitlines():
        stripped = line.strip()
        normalized = _normalize_heading_line(line)
        is_md_heading = stripped.startswith("#")
        is_section_line = (
            bool(normalized)
            and len(normalized) <= 80
            and any(p.match(normalized) for _, p in _SECTION_PATTERNS)
        )
        if (is_md_heading or is_section_line) and current_lines:
            block = "\n".join(current_lines).strip()
            # 仅当前面已积累足够正文时才单独切块，避免把页眉标题切成孤立碎片
            if len(block) >= 120:
                blocks.append(block)
                current_lines = [line]
            else:
                current_lines.append(line)
        else:
            current_lines.append(line)

    if current_lines:
        block = "\n".join(current_lines).strip()
        if block:
            blocks.append(block)
    return blocks


def _detect_section(text_block: str, current_section: str) -> str:
    """扫描文本块的每一行，识别是否进入了新的论文章节。"""
    section = current_section
    for raw_line in text_block.splitlines():
        line = _normalize_heading_line(raw_line)
        if not line or len(line) > 80:
            continue
        for label, pattern in _SECTION_PATTERNS:
            if pattern.match(line):
                section = label
                break
    return section


def _extract_title_by_fontsize(pdf_path: Path) -> str:
    """从 PDF 首页上半部分按最大字号提取真实论文标题（解决多数 arXiv PDF 无内置标题元数据的问题）。"""
    doc = pymupdf.open(str(pdf_path))
    try:
        if len(doc) == 0:
            return ""
        page = doc[0]
        max_y = page.rect.height * 0.45
        ignored_prefixes = (
            "published as",
            "journal of latex",
            "noname manuscript",
            "preprint",
            "arxiv:",
        )
        candidates: list[tuple[float, float, str]] = []
        for block in page.get_text("dict").get("blocks", []):
            for line in block.get("lines", []):
                y0 = float(line["bbox"][1])
                if y0 > max_y:
                    continue
                spans = line.get("spans", [])
                line_text = re.sub(
                    r"\s+",
                    " ",
                    "".join(str(s.get("text") or "") for s in spans),
                ).strip()
                if (
                    not line_text
                    or line_text.isdigit()
                    or line_text.lower().startswith(ignored_prefixes)
                ):
                    continue
                max_sz = max(
                    (
                        round(float(s.get("size") or 0.0), 1)
                        for s in spans
                        if str(s.get("text") or "").strip()
                    ),
                    default=0.0,
                )
                candidates.append((max_sz, y0, line_text))

        if not candidates:
            return ""
        top_sz = max(item[0] for item in candidates)
        title_lines = [
            item[2]
            for item in sorted(candidates, key=lambda x: x[1])
            if abs(item[0] - top_sz) <= 0.6
        ]
        return " ".join(title_lines).strip()
    finally:
        doc.close()


def _resolve_title(
    paper_title: str | None,
    page_chunks: list[dict],
    pdf_path: Path,
) -> str:
    """按“手动传入 -> PDF 元数据 -> 首页最大字号标题 -> Markdown 主标题 -> 文件名”顺序确定论文标题。"""
    if paper_title and paper_title.strip():
        return paper_title.strip()

    if page_chunks:
        first_meta = page_chunks[0].get("metadata") or {}
        meta_title = str(first_meta.get("title") or "").strip()
        if (
            len(meta_title) > 8
            and not meta_title.lower().startswith(
                ("untitled", "document", "arxiv:", "microsoft word")
            )
        ):
            return meta_title

    font_title = _extract_title_by_fontsize(pdf_path)
    if len(font_title) >= 6:
        return font_title

    if page_chunks:
        first_text = str(page_chunks[0].get("text") or "")
        for raw_line in first_text.splitlines():
            line = raw_line.strip()
            if line.startswith("# "):
                candidate = line.lstrip("# ").strip()
                if len(candidate) >= 6:
                    return candidate

    return pdf_path.stem


_TABLE_CAPTION_RE = re.compile(
    r"^(?:#+\s*)?(?:\*\*|__)?(?:TABLE|Table)\s+(?:[IVX]+|\d+)\b[\s.:：-]?",
    re.IGNORECASE,
)
_PAGE_TABLE_CAPTION_RE = re.compile(
    r"(?:^|\n)\s*(?:TABLE|Table)\s+(?:[IVX]+|\d+)\b[\s.:：-]",
)
_MD_SEP_ROW_RE = re.compile(r"^\|(?:\s*:?-{2,}:?\s*\|)+\s*$")


def _sanitize_text(text: str) -> str:
    """清理 LaTeX 数学符号可能带出的空字节或异常 UTF-8 代理字符。"""
    return text.replace("\x00", "").encode("utf-8", "ignore").decode("utf-8").strip()


def _split_tables_and_prose(page_text: str) -> tuple[list[str], str]:
    """将单页 Markdown 拆分为“完整实验表格块列表”与“剩余正文”，避免表题和表格被拆散。"""
    lines = page_text.splitlines()
    n = len(lines)
    prose_lines: list[str] = []
    table_blocks: list[str] = []

    i = 0
    while i < n:
        stripped = lines[i].strip()
        if stripped.startswith("|") and "|" in stripped[1:]:
            j = i
            has_sep = False
            while j < n and lines[j].strip().startswith("|"):
                if _MD_SEP_ROW_RE.match(lines[j].strip()):
                    has_sep = True
                j += 1

            if has_sep and (j - i) >= 3:
                # 向上回溯最多 3 行抓取紧邻的 Table X 表题
                caption_lines: list[str] = []
                while prose_lines and len(caption_lines) < 3:
                    prev = prose_lines[-1].strip()
                    if not prev:
                        if caption_lines:
                            break
                        prose_lines.pop()
                        continue
                    if _TABLE_CAPTION_RE.match(prev) or (
                        caption_lines and not prev.startswith("#") and len(prev) <= 160
                    ):
                        caption_lines.insert(0, prose_lines.pop())
                    else:
                        break

                block_lines = [*caption_lines, *lines[i:j]]
                table_blocks.append("\n".join(block_lines).strip())
                i = j
                continue

        prose_lines.append(lines[i])
        i += 1

    return table_blocks, "\n".join(prose_lines).strip()


def _split_large_table(table_block: str, max_chars: int = 2400) -> list[str]:
    """若单个表格超长，则按行切分并在每个子块顶部自动保留表题与 Markdown 表头。"""
    if len(table_block) <= max_chars:
        return [table_block]

    lines = table_block.splitlines()
    sep_idx = -1
    for idx, line in enumerate(lines):
        if _MD_SEP_ROW_RE.match(line.strip()):
            sep_idx = idx
            break

    if sep_idx <= 0:
        return [table_block]

    header_block = "\n".join(lines[: sep_idx + 1])
    data_rows = lines[sep_idx + 1 :]
    if not data_rows:
        return [table_block]

    chunks: list[str] = []
    cur_rows: list[str] = []
    cur_len = len(header_block)

    for row in data_rows:
        if cur_rows and cur_len + len(row) + 1 > max_chars:
            chunks.append(header_block + "\n" + "\n".join(cur_rows))
            cur_rows = [row]
            cur_len = len(header_block) + len(row) + 1
        else:
            cur_rows.append(row)
            cur_len += len(row) + 1

    if cur_rows:
        chunks.append(header_block + "\n" + "\n".join(cur_rows))
    return chunks


def _page_needs_vision_table(raw_page_text: str, md_page_text: str) -> bool:
    """判断该页是否包含学术表格标题，但纯文本 Markdown 提取缺失或失败。"""
    if not _PAGE_TABLE_CAPTION_RE.search(raw_page_text or ""):
        return False
    has_md_table = "|---" in md_page_text and md_page_text.count("\n|") >= 3
    return not has_md_table


def _extract_tables_with_vision(
    pdf_doc: pymupdf.Document,
    page_idx: int,
    paper_title: str,
) -> list[str]:
    """调用阿里云百炼视觉模型 (qwen3-vl-plus) 看图提取复杂无框三线表为标准 Markdown 表格。"""
    try:
        pix = pdf_doc[page_idx].get_pixmap(dpi=135)
        img_b64 = base64.b64encode(pix.tobytes("png")).decode("ascii")
        vllm = get_vision_llm()
        prompt_text = (
            f"This is page {page_idx + 1} of the academic paper \"{paper_title}\".\n"
            "Extract ALL tables on this page accurately.\n"
            "For each table:\n"
            "1. Output its exact caption line (e.g., TABLE II: ...).\n"
            "2. Add a 1-sentence concise English summary of what datasets/metrics/methods the table compares.\n"
            "3. Output the complete Markdown table (`| ... |`) preserving all numeric values.\n"
            "If there are no tables on this page, reply ONLY with `NONE`."
        )
        msg = HumanMessage(
            content=[
                {"type": "text", "text": prompt_text},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
            ]
        )
        reply = str(vllm.invoke([msg]).content or "").strip()
        if not reply or reply.upper().startswith("NONE") or "|" not in reply:
            return []

        # 剥离可能包裹在最外层的 markdown 代码块
        reply = re.sub(r"^```(?:markdown)?\s*", "", reply, flags=re.IGNORECASE)
        reply = re.sub(r"\s*```$", "", reply).strip()

        parts = re.split(r"(?=(?:^|\n)(?:#+\s*)?(?:\*\*)?(?:TABLE|Table)\s+(?:[IVX]+|\d+)\b)", reply)
        return [p.strip() for p in parts if "|" in p]
    except Exception:
        return []


def parse_pdf_to_chunks(
    pdf_path: str | Path,
    paper_id: str | None = None,
    paper_title: str | None = None,
    authors: str = "",
    year: str = "",
    venue: str = "",
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    enable_vision_tables: bool = True,
    max_pages: int = 40,
) -> list[Document]:
    """解析本地 PDF 为带页码、章节、作者、期刊会议及表格专属标识的 Document 列表。"""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"找不到 PDF 文件：{path}")

    pdf_doc = pymupdf.open(str(path))
    try:
        total_pages = len(pdf_doc)
        if total_pages == 0:
            raise ValueError(f"PDF 解析结果为空：{path}")

        limit_pages = min(total_pages, max(1, int(max_pages)))
        normal_pages: list[int] = []
        heavy_vector_pages: list[int] = []
        for pno in range(limit_pages):
            if len(pdf_doc[pno].get_drawings()) > 4000:
                heavy_vector_pages.append(pno)
            else:
                normal_pages.append(pno)

        raw_pages: list[dict] = []
        if normal_pages:
            md_pages = pymupdf4llm.to_markdown(
                str(path),
                pages=normal_pages,
                page_chunks=True,
            )
            if isinstance(md_pages, list):
                if len(md_pages) == len(normal_pages):
                    for pno, item in zip(normal_pages, md_pages):
                        copy_item = dict(item)
                        meta = dict(copy_item.get("metadata") or {})
                        meta["page"] = pno + 1
                        meta["page_count"] = total_pages
                        copy_item["metadata"] = meta
                        raw_pages.append(copy_item)
                else:
                    raw_pages.extend(md_pages)

        for pno in heavy_vector_pages:
            raw_pages.append(
                {
                    "text": pdf_doc[pno].get_text("text") or "",
                    "metadata": {
                        "page": pno + 1,
                        "page_count": total_pages,
                    },
                }
            )

        raw_pages.sort(
            key=lambda item: int(
                (item.get("metadata") or {}).get("page_number")
                or (item.get("metadata") or {}).get("page")
                or 1
            )
        )
        if not raw_pages:
            raise ValueError(f"PDF 解析结果为空：{path}")

        pid = make_paper_id(path, paper_id)
        base_title = _resolve_title(paper_title, raw_pages, path)
        enriched = enrich_paper_metadata(
            paper_id=pid,
            title=base_title,
            authors=authors,
            year=year,
            venue=venue,
        )
        resolved_title = enriched["title"]
        resolved_authors = enriched["authors"]
        resolved_year = enriched["year"]
        resolved_venue = enriched["venue"]

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " "],
        )

        documents: list[Document] = []
        current_section = "Header / Abstract"
        vision_calls = 0

        for idx, page_item in enumerate(raw_pages):
            page_text = str(page_item.get("text") or "").strip()
            meta = page_item.get("metadata") or {}
            page_num = int(meta.get("page_number") or meta.get("page") or (idx + 1))

            if not page_text:
                continue

            table_blocks, prose_text = _split_tables_and_prose(page_text)

            # 若本页原始文本有 Table 标题但 Markdown 提取失败，调用视觉模型看图兜底提取（每篇最多 4 页）
            if enable_vision_tables and vision_calls < 4 and (page_num - 1) < len(pdf_doc):
                raw_page_str = pdf_doc[page_num - 1].get_text("text")
                if _page_needs_vision_table(raw_page_str, page_text):
                    vision_calls += 1
                    vision_tables = _extract_tables_with_vision(pdf_doc, page_num - 1, resolved_title)
                    table_blocks.extend(vision_tables)

            # 1. 先处理并保护完整实验表格块（chunk_type="table"）
            t_counter = 0
            for tbl in table_blocks:
                cleaned_tbl = _sanitize_text(tbl)
                if not cleaned_tbl:
                    continue
                for sub_tbl in _split_large_table(cleaned_tbl):
                    t_counter += 1
                    table_content = (
                        f"[Experimental Table | Paper: {resolved_title} | Venue: {resolved_venue} | Page {page_num}]\n"
                        f"{sub_tbl}"
                    )
                    documents.append(
                        Document(
                            page_content=table_content,
                            metadata={
                                "chunk_id": f"{pid}_p{page_num}_t{t_counter}",
                                "chunk_type": "table",
                                "paper_id": pid,
                                "title": resolved_title,
                                "authors": resolved_authors,
                                "year": resolved_year,
                                "venue": resolved_venue,
                                "page": page_num,
                                "page_count": total_pages,
                                "section": "Experiments / Table",
                                "source_file": path.name,
                            },
                        )
                    )

            # 2. 再切分剩余正文段落（chunk_type="text"）
            if prose_text:
                sub_chunks: list[str] = []
                for section_block in _split_page_by_headings(prose_text):
                    sub_chunks.extend(splitter.split_text(section_block))

                for c_idx, chunk_text in enumerate(sub_chunks, start=1):
                    cleaned_text = _sanitize_text(chunk_text)
                    if not cleaned_text:
                        continue

                    current_section = _detect_section(cleaned_text, current_section)
                    chunk_id = f"{pid}_p{page_num}_c{c_idx}"

                    documents.append(
                        Document(
                            page_content=cleaned_text,
                            metadata={
                                "chunk_id": chunk_id,
                                "chunk_type": "text",
                                "paper_id": pid,
                                "title": resolved_title,
                                "authors": resolved_authors,
                                "year": resolved_year,
                                "venue": resolved_venue,
                                "page": page_num,
                                "page_count": total_pages,
                                "section": current_section,
                                "source_file": path.name,
                            },
                        )
                    )
    finally:
        pdf_doc.close()

    return documents


def create_demo_pdf_if_empty(pdf_dir: Path = PDF_DIR) -> Path:
    """如果 data/pdfs/ 里还没有 PDF，自动生成一篇 2 页示例英文论文方便初学者立刻测试。"""
    pdf_dir.mkdir(parents=True, exist_ok=True)
    existing_pdfs = sorted(pdf_dir.glob("*.pdf"))
    if existing_pdfs:
        return existing_pdfs[0]

    demo_path = pdf_dir / "demo_open_set_recognition.pdf"
    doc = pymupdf.open()
    doc.set_metadata(
        {
            "title": "Hyperspherical Prototype Learning with Uncertainty Estimation for Open-Set Recognition",
            "author": "Demo Research Lab",
        }
    )

    page1 = doc.new_page()
    page1_lines = [
        "Hyperspherical Prototype Learning with Uncertainty Estimation for Open-Set Recognition",
        "",
        "Abstract",
        "Deep neural networks often make overconfident predictions when encountering unknown classes",
        "during open-set testing. In this paper, we propose Hyperspherical Evidential Prototype Learning",
        "(HEPL), which projects deep representations onto a unit hypersphere and models class-wise",
        "uncertainty using Dirichlet evidence.",
        "",
        "1. Introduction",
        "Traditional closed-set classifiers assume all test samples belong to known training categories.",
        "However, real-world visual recognition systems must reliably reject out-of-distribution and",
        "unknown-class samples while maintaining high accuracy on known classes.",
        "",
        "2. Methodology",
        "Our HEPL framework consists of two core modules:",
        "(1) Von Mises-Fisher (vMF) Hyperspherical Prototypes: Feature embeddings z are L2-normalized",
        "onto a d-dimensional unit hypersphere, and an angular margin loss enforces compact intra-class",
        "clusters separated by large cosine angles.",
        "(2) Dirichlet Energy Uncertainty Estimation: Instead of raw softmax probabilities, the network",
        "outputs non-negative evidence parameters alpha = e + 1 for a Dirichlet distribution. High",
        "epistemic uncertainty (low total evidence) indicates an unknown open-set sample.",
    ]
    page1.insert_text((50, 60), "\n".join(page1_lines), fontsize=11)

    page2 = doc.new_page()
    page2_lines = [
        "3. Experiments",
        "We evaluate HEPL on three standard open-set recognition benchmarks: CIFAR-100, TinyImageNet,",
        "and ImageNet-200.",
        "Evaluation metrics include AUROC (Area Under ROC Curve), OSCR (Open-Set Classification Rate),",
        "and Closed-Set Top-1 Accuracy.",
        "Experimental Results on TinyImageNet: HEPL achieves 94.8% AUROC, 83.2% OSCR, and 89.5%",
        "Closed-Set Accuracy, outperforming ARPL (91.4% AUROC) and OpenMax (86.7% AUROC).",
        "On CIFAR-100, HEPL reaches 91.6% AUROC with a clear margin over baseline softmax thresholding.",
        "",
        "4. Limitations",
        "Despite strong open-set rejection performance, HEPL has two main limitations:",
        "(1) Performance degrades under severe domain shift (e.g., sketch or weather corruption), where",
        "known-class features drift away from their fixed hyperspherical prototypes.",
        "(2) Fine-grained unknown classes that share high visual similarity with known categories remain",
        "challenging to separate using global cosine similarity alone.",
        "",
        "References",
        "[1] Bendale, A., & Boult, T. E. Towards Open Set Deep Networks. CVPR 2016.",
        "[2] Chen, G., et al. Adversarial Reciprocal Points Learning for Open Set Recognition. TPAMI 2021.",
    ]
    page2.insert_text((50, 60), "\n".join(page2_lines), fontsize=11)

    doc.save(str(demo_path))
    doc.close()
    return demo_path


if __name__ == "__main__":
    target_pdf = create_demo_pdf_if_empty()
    print(f"正在解析 PDF：{target_pdf}")
    chunks = parse_pdf_to_chunks(target_pdf)
    print(f"解析完成！共切分为 {len(chunks)} 个文本块。")
    sections = sorted({c.metadata["section"] for c in chunks})
    print(f"识别到的论文章节：{sections}\n")

    for i, chunk in enumerate(chunks[:2], start=1):
        print(f"--- 片段 {i} ---")
        print("元数据：", chunk.metadata)
        print("内容预览：", chunk.page_content[:200].replace("\n", " "), "...\n")
