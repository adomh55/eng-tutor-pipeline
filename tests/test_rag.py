"""اختبارات وحدة الاسترجاع الهجين (بدون تنزيل نماذج)."""

from __future__ import annotations

import unittest
from typing import List

from src.rag.hybrid_retriever import (
    HybridRetriever,
    format_context,
    reciprocal_rank_fusion,
    tokenize_for_bm25,
)
from tests.helpers import make_temp_config, make_temp_dir, sample_chunk, write_chunks


class FakeDenseIndex:
    """فهرس متجهي وهمي: يعيد معرّفات محددة مسبقاً."""

    def __init__(self, ids: List[str]) -> None:
        self.ids = ids
        self.queries: List[str] = []

    def search(self, query: str, top_k: int) -> List[str]:
        self.queries.append(query)
        return self.ids[:top_k]


class FakeReranker:
    def __init__(self, scores: List[float]) -> None:
        self.scores = scores

    def score(self, query: str, texts: List[str]) -> List[float]:
        return self.scores[: len(texts)]


def build_chunks() -> List[dict]:
    return [
        sample_chunk(
            chunk_id="c_law",
            text="قانون أوم: V = I * R في مقاومة خطية ثابتة.",
            content_type="law",
        ),
        sample_chunk(
            chunk_id="c_laplace",
            text="تحويل لابلاس للدالة الأسية exp(-a t) يساوي 1/(s+a).",
            content_type="law",
            page=12,
        ),
        sample_chunk(
            chunk_id="c_example",
            text="مثال محلول: احسب استجابة النظام من الدرجة الثانية.",
            content_type="example",
            page=20,
        ),
    ]


class TokenizeTests(unittest.TestCase):
    def test_tokenize_keeps_arabic_and_math(self) -> None:
        tokens = tokenize_for_bm25("قانون Ohm: V=I*R")
        self.assertIn("قانون", tokens)
        self.assertIn("ohm", tokens)
        self.assertTrue(all(token.strip() for token in tokens))


class RRFTests(unittest.TestCase):
    def test_rrf_prefers_documents_in_both_lists(self) -> None:
        fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60)
        ordered = sorted(fused, key=fused.get, reverse=True)
        self.assertEqual(ordered[:2], ["a", "b"])
        self.assertGreater(fused["a"], fused["c"])

    def test_rrf_weights(self) -> None:
        fused = reciprocal_rank_fusion([["a"], ["b"]], k=60, weights=[1.0, 2.0])
        self.assertGreater(fused["b"], fused["a"])

    def test_rrf_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([["a"]], k=0)
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([["a"], ["b"]], k=60, weights=[1.0])


class RetrieverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = make_temp_dir()
        self.config_path = make_temp_config(self.directory)
        self.chunks = build_chunks()

    def test_bm25_only_retrieval(self) -> None:
        retriever = HybridRetriever(
            config_path=self.config_path,
            chunks=self.chunks,
            use_dense=False,
            load_reranker=False,
        )
        results = retriever.retrieve("تحويل لابلاس للدالة الأسية", top_k=2)
        self.assertTrue(results)
        self.assertEqual(results[0].chunk_id, "c_laplace")
        self.assertEqual(results[0].page, 12)

    def test_dense_and_bm25_fusion(self) -> None:
        dense = FakeDenseIndex(["c_example", "c_law"])
        retriever = HybridRetriever(
            config_path=self.config_path,
            chunks=self.chunks,
            dense_index=dense,
            load_reranker=False,
        )
        results = retriever.retrieve("قانون أوم", top_k=3)
        self.assertTrue(results)
        self.assertEqual(dense.queries, ["قانون أوم"])
        ids = [result.chunk_id for result in results]
        self.assertIn("c_law", ids)

    def test_reranker_reorders_candidates(self) -> None:
        dense = FakeDenseIndex(["c_law", "c_example"])
        retriever = HybridRetriever(
            config_path=self.config_path,
            chunks=self.chunks,
            dense_index=dense,
            reranker=FakeReranker([0.1, 0.9, 0.2]),
        )
        results = retriever.retrieve("سؤال عام", top_k=2)
        self.assertEqual(results[0].chunk_id, "c_example")

    def test_empty_corpus_returns_nothing(self) -> None:
        retriever = HybridRetriever(
            config_path=self.config_path,
            chunks=[],
            use_dense=False,
            load_reranker=False,
        )
        self.assertEqual(retriever.retrieve("أي سؤال"), [])

    def test_retrieve_context_contains_source_and_page(self) -> None:
        retriever = HybridRetriever(
            config_path=self.config_path,
            chunks=self.chunks,
            use_dense=False,
            load_reranker=False,
        )
        context = retriever.retrieve_context("قانون أوم", top_k=1)
        self.assertIn("signals.pdf", context)
        self.assertIn("ص1", context)

    def test_format_context_empty(self) -> None:
        self.assertIn("لا يوجد سياق مسترجع", format_context([]))


class MissingChunksFileTests(unittest.TestCase):
    def test_retriever_without_chunks_file_raises(self) -> None:
        directory = make_temp_dir()
        config_path = make_temp_config(directory)
        with self.assertRaises(FileNotFoundError):
            HybridRetriever(config_path=config_path, load_reranker=False)


if __name__ == "__main__":
    unittest.main()
