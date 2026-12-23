"""استخراج النصوص والمعادلات والرسوم من ملفات PDF وتقطيعها إلى مقاطع دلالية.

المخرجات:
* ``data/processed/<اسم الملف>.md``: نص منظّف بمعادلات LaTeX.
* ``data/processed/figures/``: صور/رسوم مستخرجة من صفحات PDF.
* ``data/processed/chunks.json``: قائمة المقاطع مع Metadata كاملة.

التشغيل:
    python -m src.ingestion.pdf_ingest --config config.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.config_loader import (
    cfg_get,
    ensure_directories,
    load_config,
    resolve_path,
    setup_logging,
)

logger = logging.getLogger(__name__)

#: حدود حجم الصورة المستخرجة (بالبكسل) لتصفية الخطوط والزخارف الصغيرة.
MIN_FIGURE_PIXELS = 40

CONTENT_TYPE_PATTERNS: Dict[str, Tuple[Sequence[str], Sequence[str]]] = {
    "proof": (("برهان", "إثبات", "اشتقاق", "اشتق"), ("proof", "derivation", "derive")),
    "example": (("مثال", "تمرين", "حل"), ("example", "exercise", "solution", "worked")),
    "definition": (("تعريف",), ("definition",)),
    "law": (("قانون", "نظرية", "معادلة"), ("theorem", "law", "equation")),
}

#: بدايات الكتل المنطقية التي يجب أن تبقى في سطر مستقل عند إعادة تدفّق النص.
BLOCK_START = re.compile(
    r"^(?:مثال|تمرين|برهان|إثبات|قانون|نظرية|تعريف|ملاحظة|الفصل|الباب|"
    r"Example|Exercise|Proof|Law|Theorem|Definition|Note|Lemma|Corollary|Chapter)\b",
    re.IGNORECASE,
)

BLOCK_SPLITTER = re.compile(
    r"(?=(?:\n|^)(?:مثال\s*\d*|Example\s*\d*|برهان|Proof|إثبات|قانون|Theorem|تعريف|Definition))",
    re.IGNORECASE,
)


@dataclass
class ChunkRecord:
    """مقطع نصي واحد مع كل Metadata المطلوبة للاسترجاع والاستشهاد."""

    chunk_id: str
    course: str
    source_file: str
    chapter: str
    page: int
    content_type: str  # law | proof | example | definition | general
    text: str
    figures: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _fitz():
    """يستورد PyMuPDF عند الحاجة فقط، مع رسالة خطأ واضحة."""
    try:
        import fitz  # type: ignore
    except ImportError as exc:  # pragma: no cover - يعتمد على البيئة
        raise ImportError(
            "PyMuPDF غير مثبت. نفّذ: pip install pymupdf==1.24.14"
        ) from exc
    return fitz


def classify_content_type(text: str) -> str:
    """يصنّف المقطع: قانون / إثبات / مثال / تعريف / عام."""
    lowered = text.lower()
    for content_type, (ar_markers, en_markers) in CONTENT_TYPE_PATTERNS.items():
        if any(marker in text for marker in ar_markers):
            return content_type
        if any(marker in lowered for marker in en_markers):
            return content_type
    return "general"


def normalize_math_to_latex(raw_text: str) -> str:
    """يوحّد صيغة المعادلات إلى LaTeX ويصلح الأسطر المكسورة داخل الفقرات."""
    if not raw_text:
        return ""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = re.sub(r"[ \t]+\n", "\n", text)

    # \[ ... \] -> $$ ... $$   و   \( ... \) -> $ ... $
    text = re.sub(
        r"\\\[(.*?)\\\]",
        lambda m: f"$${m.group(1).strip()}$$",
        text,
        flags=re.DOTALL,
    )
    text = re.sub(
        r"\\\((.*?)\\\)",
        lambda m: f"${m.group(1).strip()}$",
        text,
        flags=re.DOTALL,
    )
    # كلمات مقسومة بشرطة في نهاية السطر
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    cleaned: List[str] = []
    in_math_block = False
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            cleaned.append("")
            continue
        if stripped.count("$$") % 2 == 1:
            in_math_block = not in_math_block
            cleaned.append(stripped)
            continue
        if in_math_block or (stripped.startswith("$$") and stripped.endswith("$$")):
            cleaned.append(stripped)
            continue
        if BLOCK_START.match(stripped):
            cleaned.append(stripped)
            continue
        if cleaned and cleaned[-1] and not cleaned[-1].endswith(("$$", "$")):
            cleaned[-1] = f"{cleaned[-1]} {stripped}"
        else:
            cleaned.append(stripped)

    return re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned)).strip()


def extract_chapter(text: str, fallback: str = "Chapter_1") -> str:
    """يستخرج اسم/رقم الفصل من بداية الصفحة إن وُجد."""
    match = re.search(
        r"(?:الفصل|الباب|Chapter|CHAPTER)\s*[:\-]?\s*([0-9]{1,3}|[IVXivx]{1,6})\b",
        text,
    )
    if match:
        return match.group(0).strip()[:40]
    return fallback


def semantic_chunk_page(
    text: str,
    course: str,
    source_file: str,
    page_num: int,
    max_chars: int = 1800,
    overlap_chars: int = 200,
    min_chars: int = 0,
    figures: Optional[Sequence[str]] = None,
) -> List[ChunkRecord]:
    """يقطّع صفحة إلى مقاطع مع منع قطع الإثباتات والأمثلة المحلولة."""
    figures = list(figures or [])
    chapter = extract_chapter(text)

    raw_blocks = [block.strip() for block in BLOCK_SPLITTER.split(text) if block.strip()]
    if not raw_blocks:
        return []

    chunks: List[ChunkRecord] = []
    buffer = ""
    index = 0

    def flush(current: str, idx: int) -> None:
        if not current.strip():
            return
        chunks.append(
            ChunkRecord(
                chunk_id=f"{Path(source_file).stem}_p{page_num}_c{idx}",
                course=course,
                source_file=source_file,
                chapter=chapter,
                page=page_num,
                content_type=classify_content_type(current),
                text=current.strip(),
                figures=figures,
            )
        )

    for block in raw_blocks:
        atomic = classify_content_type(block) in {"proof", "example"}
        if not buffer:
            buffer = block
        elif len(buffer) + len(block) + 2 <= max_chars or (atomic and len(buffer) < max_chars * 1.4):
            buffer = f"{buffer}\n\n{block}"
        else:
            flush(buffer, index)
            index += 1
            overlap = buffer[-overlap_chars:] if overlap_chars > 0 else ""
            buffer = f"{overlap}\n\n{block}".strip()

    flush(buffer, index)

    # دمج المقطع الأخير الصغير جداً مع سابقه بدل تركه وحده
    if min_chars > 0 and len(chunks) > 1 and len(chunks[-1].text) < min_chars:
        tail = chunks.pop()
        previous = chunks[-1]
        previous.text = f"{previous.text}\n\n{tail.text}".strip()
        previous.content_type = classify_content_type(previous.text)

    return chunks


def extract_page_figures(
    doc: Any,
    page: Any,
    pdf_stem: str,
    page_num: int,
    figures_dir: Optional[Path],
) -> List[str]:
    """يستخرج صور/رسوم الصفحة ويحفظها، ويرجع مساراتها النسبية."""
    if figures_dir is None:
        return []
    saved: List[str] = []
    try:
        images = page.get_images(full=True)
    except Exception as exc:  # pragma: no cover - يعتمد على ملف PDF
        logger.warning("تعذر قراءة صور الصفحة %d: %s", page_num, exc)
        return saved

    for position, image in enumerate(images, start=1):
        xref = image[0]
        try:
            pix = doc.extract_image(xref)
        except Exception as exc:  # pragma: no cover
            logger.warning("تعذر استخراج الصورة %d من الصفحة %d: %s", xref, page_num, exc)
            continue
        width = int(pix.get("width", 0))
        height = int(pix.get("height", 0))
        if width < MIN_FIGURE_PIXELS or height < MIN_FIGURE_PIXELS:
            continue
        extension = pix.get("ext", "png")
        target = figures_dir / f"{pdf_stem}_p{page_num}_img{position}.{extension}"
        try:
            figures_dir.mkdir(parents=True, exist_ok=True)
            target.write_bytes(pix["image"])
        except Exception as exc:  # pragma: no cover
            logger.warning("تعذر حفظ الصورة %s: %s", target, exc)
            continue
        saved.append(str(Path("figures") / target.name))
    return saved


def ingest_pdfs(
    config_path: str | Path | None = None,
    raw_dir: str | Path | None = None,
    limit: Optional[int] = None,
    course: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """يعالج كل ملفات PDF في ``data/raw`` ويكتب المقاطع إلى chunks.json."""
    cfg = load_config(config_path)
    setup_logging(cfg_get(cfg, "project.log_level", "INFO"))
    ensure_directories(cfg)

    raw_path = resolve_path(raw_dir or cfg_get(cfg, "paths.raw_dir", "data/raw"))
    processed_dir = resolve_path(cfg_get(cfg, "paths.processed_dir", "data/processed"))
    figures_dir = processed_dir / "figures"
    processed_dir.mkdir(parents=True, exist_ok=True)

    course_name = course or cfg_get(cfg, "ingestion.course_default", "General")
    max_chars = int(cfg_get(cfg, "ingestion.chunk_max_chars", 1800))
    overlap_chars = int(cfg_get(cfg, "ingestion.chunk_overlap_chars", 200))
    min_chars = int(cfg_get(cfg, "ingestion.min_chunk_chars", 0))

    pdf_files = sorted(Path(raw_path).glob("*.pdf"))
    if limit is not None:
        pdf_files = pdf_files[: int(limit)]
    if not pdf_files:
        logger.warning(
            "لا توجد ملفات PDF في %s. ضع الكتب/المحاضرات هناك ثم أعد التشغيل.", raw_path
        )

    fitz = _fitz()
    all_chunks: List[ChunkRecord] = []

    for pdf_path in pdf_files:
        logger.info("معالجة الملف: %s", pdf_path.name)
        try:
            doc = fitz.open(pdf_path)
        except Exception as exc:
            logger.error("فشل فتح الملف %s: %s", pdf_path.name, exc)
            continue

        markdown_lines: List[str] = [f"# {pdf_path.stem}\n"]
        try:
            for page_index in range(len(doc)):
                page_num = page_index + 1
                page = doc[page_index]
                try:
                    raw_text = page.get_text("text")
                except Exception as exc:
                    logger.error(
                        "فشل استخراج الصفحة %d من %s: %s", page_num, pdf_path.name, exc
                    )
                    continue

                normalized = normalize_math_to_latex(raw_text)
                page_figures = extract_page_figures(
                    doc, page, pdf_path.stem, page_num, figures_dir
                )
                if not normalized and not page_figures:
                    continue

                if normalized:
                    markdown_lines.append(f"## صفحة {page_num}\n\n{normalized}\n")
                if page_figures:
                    markdown_lines.append(
                        "### أشكال الصفحة\n\n"
                        + "\n".join(f"![شكل]({path})" for path in page_figures)
                        + "\n"
                    )

                all_chunks.extend(
                    semantic_chunk_page(
                        text=normalized,
                        course=course_name,
                        source_file=pdf_path.name,
                        page_num=page_num,
                        max_chars=max_chars,
                        overlap_chars=overlap_chars,
                        min_chars=min_chars,
                        figures=page_figures,
                    )
                )
        finally:
            doc.close()

        md_out = processed_dir / f"{pdf_path.stem}.md"
        try:
            md_out.write_text("\n".join(markdown_lines), encoding="utf-8")
            logger.info("تم حفظ Markdown النظيف في: %s", md_out)
        except OSError as exc:
            logger.error("تعذر كتابة %s: %s", md_out, exc)

    chunks_out = resolve_path(cfg_get(cfg, "paths.chunks_json", "data/processed/chunks.json"))
    chunks_out.parent.mkdir(parents=True, exist_ok=True)
    serialized = [chunk.to_dict() for chunk in all_chunks]
    chunks_out.write_text(
        json.dumps(serialized, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    by_type: Dict[str, int] = {}
    for chunk in all_chunks:
        by_type[chunk.content_type] = by_type.get(chunk.content_type, 0) + 1
    logger.info(
        "إجمالي المقاطع: %d %s -> %s", len(serialized), by_type or "{}", chunks_out
    )
    return serialized


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="استخراج وتقطيع ملفات PDF الهندسية.")
    parser.add_argument("--config", default=None, help="مسار config.yaml")
    parser.add_argument("--raw-dir", default=None, help="مجلد ملفات PDF (افتراضي data/raw)")
    parser.add_argument("--limit", type=int, default=None, help="أقصى عدد ملفات لمعالجتها")
    parser.add_argument("--course", default=None, help="اسم المادة المسجّل في Metadata")
    args = parser.parse_args(argv)

    chunks = ingest_pdfs(
        config_path=args.config,
        raw_dir=args.raw_dir,
        limit=args.limit,
        course=args.course,
    )
    print(f"تم إنشاء {len(chunks)} مقطعاً.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
