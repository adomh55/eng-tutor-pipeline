"""اختبارات وحدة الاستخراج من PDF والتقطيع الدلالي."""

from __future__ import annotations

import json
import struct
import unittest
import zlib
from pathlib import Path

from src.ingestion.pdf_ingest import (
    ChunkRecord,
    classify_content_type,
    extract_chapter,
    ingest_pdfs,
    normalize_math_to_latex,
    semantic_chunk_page,
)
from tests.helpers import make_temp_config, make_temp_dir


class NormalizeTests(unittest.TestCase):
    def test_display_math_conversion(self) -> None:
        raw = "نص قبل \\[a^2 + b^2 = c^2\\] نص بعد"
        normalized = normalize_math_to_latex(raw)
        self.assertIn("$$a^2 + b^2 = c^2$$", normalized)
        self.assertNotIn("\\[", normalized)

    def test_inline_math_conversion(self) -> None:
        normalized = normalize_math_to_latex("القيمة \\(x = 5\\) في الدارة")
        self.assertIn("$x = 5$", normalized)

    def test_empty_input(self) -> None:
        self.assertEqual(normalize_math_to_latex(""), "")

    def test_hyphenated_line_break_joined(self) -> None:
        normalized = normalize_math_to_latex("convo-\nlution")
        self.assertIn("convolution", normalized)


class ClassifyTests(unittest.TestCase):
    def test_content_types(self) -> None:
        self.assertEqual(classify_content_type("برهان: نفرض أن النظام خطي"), "proof")
        self.assertEqual(classify_content_type("مثال 1: أوجد التحويل"), "example")
        self.assertEqual(classify_content_type("تعريف الاستقرار"), "definition")
        self.assertEqual(classify_content_type("قانون أوم في الدوائر"), "law")
        self.assertEqual(classify_content_type("مقدمة عامة"), "general")
        self.assertEqual(classify_content_type("Proof of the theorem"), "proof")

    def test_extract_chapter(self) -> None:
        self.assertEqual(extract_chapter("الفصل 3: تحويلات لابلاس"), "الفصل 3")
        self.assertEqual(extract_chapter("Chapter 2 Signals"), "Chapter 2")
        self.assertEqual(extract_chapter("لا يوجد عنوان", "Chapter_1"), "Chapter_1")


class ChunkingTests(unittest.TestCase):
    def test_chunks_have_metadata(self) -> None:
        text = (
            "تعريف الاستقرار: النظام مستقر إذا كانت الأقطاب في النصف الأيسر.\n\n"
            "مثال 1: أوجد استجابة النظام.\n" + "تفاصيل الحل " * 60
        )
        chunks = semantic_chunk_page(
            text=text,
            course="Signals_and_Systems",
            source_file="signals.pdf",
            page_num=3,
            max_chars=400,
            overlap_chars=50,
        )
        self.assertTrue(chunks)
        for chunk in chunks:
            self.assertIsInstance(chunk, ChunkRecord)
            self.assertEqual(chunk.page, 3)
            self.assertEqual(chunk.course, "Signals_and_Systems")
            self.assertEqual(chunk.source_file, "signals.pdf")
            self.assertIn(chunk.content_type, {"law", "proof", "example", "definition", "general"})
            self.assertTrue(chunk.chunk_id.startswith("signals_p3_c"))

    def test_empty_page_returns_no_chunks(self) -> None:
        self.assertEqual(
            semantic_chunk_page("", "course", "file.pdf", 1, 1800, 200), []
        )

    def test_figures_are_carried(self) -> None:
        chunks = semantic_chunk_page(
            "قانون أوم في الدوائر الكهربائية.",
            "course",
            "file.pdf",
            1,
            1800,
            200,
            figures=["figures/file_p1_img1.png"],
        )
        self.assertEqual(chunks[0].figures, ["figures/file_p1_img1.png"])


def write_png(path: Path, size: int = 80) -> Path:
    """يكتب صورة PNG صغيرة بدون أي مكتبات خارجية."""
    raw = b"".join(b"\x00" + bytes([200, 30, 30]) * size for _ in range(size))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)
    return path


class IngestEndToEndTests(unittest.TestCase):
    def test_ingest_synthetic_pdf(self) -> None:
        try:
            import fitz
        except ImportError:  # pragma: no cover
            self.skipTest("PyMuPDF غير مثبت")

        directory = make_temp_dir()
        config_path = make_temp_config(directory)
        raw_dir = directory / "data/raw"

        pdf_path = raw_dir / "signals.pdf"
        document = fitz.open()
        page = document.new_page()
        page.insert_text(
            (72, 72),
            "Chapter 1: Ohm law\n\nExample 1: V = I * R\n\n"
            "The voltage equals the current times the resistance in a linear element.",
        )
        document.save(pdf_path)
        document.close()

        chunks = ingest_pdfs(config_path=config_path)
        self.assertGreaterEqual(len(chunks), 1)

        chunks_file = directory / "data/processed/chunks.json"
        self.assertTrue(chunks_file.exists())
        payload = json.loads(chunks_file.read_text(encoding="utf-8"))
        self.assertEqual(len(payload), len(chunks))
        for record in payload:
            for field in ("chunk_id", "course", "source_file", "chapter", "page", "content_type", "text"):
                self.assertIn(field, record)
            self.assertEqual(record["source_file"], "signals.pdf")

        markdown_file = directory / "data/processed/signals.md"
        self.assertTrue(markdown_file.exists())
        self.assertIn("صفحة 1", markdown_file.read_text(encoding="utf-8"))

    def test_figures_are_extracted(self) -> None:
        try:
            import fitz
        except ImportError:  # pragma: no cover
            self.skipTest("PyMuPDF غير مثبت")

        directory = make_temp_dir()
        config_path = make_temp_config(directory)
        png_path = write_png(directory / "figure.png")

        pdf_path = directory / "data/raw/with_figure.pdf"
        document = fitz.open()
        page = document.new_page()
        page.insert_text((72, 72), "Law: V = I * R in a linear resistor.")
        page.insert_image(fitz.Rect(60, 120, 140, 200), filename=str(png_path))
        document.save(pdf_path)
        document.close()

        chunks = ingest_pdfs(config_path=config_path)
        self.assertTrue(chunks)
        self.assertTrue(any(chunk["figures"] for chunk in chunks))
        figures_dir = directory / "data/processed/figures"
        saved = list(figures_dir.glob("with_figure_p*_img*"))
        self.assertTrue(saved, "لم يتم حفظ أي شكل من الصفحة")


if __name__ == "__main__":
    unittest.main()
