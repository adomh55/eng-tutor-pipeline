"""استرجاع هجين: Dense (ChromaDB) + BM25 + دمج RRF + إعادة ترتيب (Reranker).

المكتبات الثقيلة (chromadb, sentence-transformers) تُستورد عند الاستخدام فقط،
لذلك يمكن استيراد هذه الوحدة واختبار RRF وBM25 بدون تنزيل أي نموذج.

التشغيل للتجربة:
    python -m src.rag.hybrid_retriever --query "تحويل لابلاس للدالة الأسية"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.config_loader import cfg_get, load_config, resolve_path, setup_logging

logger = logging.getLogger(__name__)

#: تعبير التقطيع: يحافظ على الحروف العربية والرموز الرياضية والمتغيرات.
TOKEN_PATTERN = re.compile(r"[\w\u0600-\u06FF\\^_{}+=*/().-]+")


@dataclass
class RetrievalResult:
    chunk_id: str
    text: str
    source_file: str
    page: int
    chapter: str
    content_type: str
    score: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def tokenize_for_bm25(text: str) -> List[str]:
    """تقطيع بسيط مناسب للعربية والإنجليزية والرموز الرياضية."""
    return [token for token in TOKEN_PATTERN.findall(text.lower()) if token.strip()]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    k: int = 60,
    weights: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    """دمج عدة قوائم ترتيب بصيغة RRF: score(d) = Σ w_i / (k + rank_i(d))."""
    if k <= 0:
        raise ValueError("قيمة k في RRF يجب أن تكون أكبر من صفر.")
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("عدد الأوزان يجب أن يساوي عدد قوائم الترتيب.")

    scores: Dict[str, float] = {}
    for ranking, weight in zip(rankings, weights):
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + float(weight) / (k + rank + 1)
    return scores


def build_bm25_index(chunks: Sequence[Dict[str, Any]]) -> Optional[Any]:
    """يبني فهرس BM25 من المقاطع، أو يرجع None إن كانت المكتبة غير مثبتة."""
    try:
        from rank_bm25 import BM25Okapi  # type: ignore
    except ImportError:
        logger.warning("rank-bm25 غير مثبت، سيتم الاعتماد على البحث المتجهي فقط.")
        return None
    corpus = [tokenize_for_bm25(str(chunk.get("text", ""))) for chunk in chunks]
    if not corpus or not any(corpus):
        return None
    return BM25Okapi(corpus)


def format_context(results: Sequence[RetrievalResult], max_chars: int = 3000) -> str:
    """يجهّز السياق المسترجع مع المرجع ورقم الصفحة لإرساله إلى النموذج."""
    if not results:
        return "لا يوجد سياق مسترجع؛ الاعتماد على المبادئ الأولى فقط."
    parts: List[str] = []
    used = 0
    for result in results:
        block = (
            f"[{result.source_file} - ص{result.page} - {result.chapter} - "
            f"{result.content_type}]\n{result.text}"
        )
        if used + len(block) > max_chars and parts:
            break
        parts.append(block)
        used += len(block)
    return "\n\n---\n\n".join(parts)


class SentenceTransformerEmbedder:
    """غلاف حول SentenceTransformer يُحمّل النموذج عند أول استخدام."""

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # type: ignore

            logger.info("تحميل نموذج التضمين: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def encode(self, texts: Sequence[str]) -> List[List[float]]:
        model = self._load()
        vectors = model.encode(
            list(texts), normalize_embeddings=True, show_progress_bar=False
        )
        return [list(map(float, vector)) for vector in vectors]


class ChromaDenseIndex:
    """فهرس متجهي محلي عبر ChromaDB، مع إعادة بناء عند تغيّر المقاطع."""

    def __init__(
        self,
        chunks: Sequence[Dict[str, Any]],
        embedder: SentenceTransformerEmbedder,
        persist_dir: Path,
        collection_name: str,
        manifest_path: Optional[Path] = None,
    ) -> None:
        self.chunks = list(chunks)
        self.embedder = embedder
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self.manifest_path = manifest_path
        self._client: Any = None
        self._collection: Any = None

    # -- بنية الفهرس ---------------------------------------------------
    def _connect(self) -> Any:
        if self._collection is None:
            import chromadb  # type: ignore

            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name
            )
        return self._collection

    def _fingerprint(self) -> str:
        digest = hashlib.sha1()
        for chunk in self.chunks:
            digest.update(str(chunk.get("chunk_id", "")).encode("utf-8"))
            digest.update(str(chunk.get("text", ""))[:200].encode("utf-8"))
        digest.update(str(self.embedder.model_name).encode("utf-8"))
        return digest.hexdigest()

    def count(self) -> int:
        try:
            return int(self._connect().count())
        except Exception as exc:  # pragma: no cover - يعتمد على ChromaDB
            logger.error("تعذر قراءة عدد عناصر الفهرس: %s", exc)
            return 0

    def _stored_fingerprint(self) -> Optional[str]:
        if self.manifest_path is None or not self.manifest_path.exists():
            return None
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            return str(data.get("fingerprint"))
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("تعذر قراءة بيان الفهرس: %s", exc)
            return None

    def _save_fingerprint(self, fingerprint: str) -> None:
        if self.manifest_path is None:
            return
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"fingerprint": fingerprint, "count": len(self.chunks)}
        self.manifest_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def ensure_indexed(self) -> None:
        """يفهرس المقاطع، ويعيد البناء إن تغيّرت أو تغيّر نموذج التضمين."""
        if not self.chunks:
            return
        fingerprint = self._fingerprint()
        collection = self._connect()
        if self.count() == len(self.chunks) and self._stored_fingerprint() == fingerprint:
            logger.info("قاعدة Chroma مفهرسة مسبقاً (%d مقطع).", len(self.chunks))
            return

        logger.info("(إعادة) فهرسة %d مقطع في ChromaDB...", len(self.chunks))
        try:
            if self.count():
                self._client.delete_collection(self.collection_name)
                self._collection = self._client.get_or_create_collection(
                    name=self.collection_name
                )
                collection = self._collection
        except Exception as exc:  # pragma: no cover
            logger.warning("تعذر حذف الفهرس القديم، سيتم التحديث فوقه: %s", exc)

        texts = [str(chunk.get("text", "")) for chunk in self.chunks]
        ids = [str(chunk.get("chunk_id", f"chunk_{i}")) for i, chunk in enumerate(self.chunks)]
        metadatas = [
            {
                "source_file": str(chunk.get("source_file", "")),
                "page": int(chunk.get("page", 0) or 0),
                "chapter": str(chunk.get("chapter", "")),
                "content_type": str(chunk.get("content_type", "general")),
                "course": str(chunk.get("course", "")),
            }
            for chunk in self.chunks
        ]

        embeddings: List[List[float]] = []
        batch_size = 64
        for start in range(0, len(texts), batch_size):
            embeddings.extend(self.embedder.encode(texts[start : start + batch_size]))

        for start in range(0, len(ids), 128):
            collection.upsert(
                ids=ids[start : start + 128],
                documents=texts[start : start + 128],
                embeddings=embeddings[start : start + 128],
                metadatas=metadatas[start : start + 128],
            )
        self._save_fingerprint(fingerprint)
        logger.info("اكتملت الفهرسة: %d مقطع.", len(ids))

    def search(self, query: str, top_k: int) -> List[str]:
        if not self.chunks or top_k <= 0:
            return []
        collection = self._connect()
        vector = self.embedder.encode([query])
        response = collection.query(
            query_embeddings=vector, n_results=min(top_k, len(self.chunks))
        )
        ids = response.get("ids") or [[]]
        return list(ids[0]) if ids else []


class CrossEncoderReranker:
    """غلاف حول CrossEncoder لإعادة ترتيب المرشحين."""

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder  # type: ignore

            logger.info("تحميل Reranker: %s", self.model_name)
            self._model = CrossEncoder(self.model_name, device=self.device)
        return self._model

    def score(self, query: str, texts: Sequence[str]) -> List[float]:
        if not texts:
            return []
        model = self._load()
        scores = model.predict([(query, text) for text in texts])
        return [float(score) for score in scores]


class HybridRetriever:
    """الواجهة الموحدة للاسترجاع الهجين."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        load_reranker: Optional[bool] = None,
        chunks: Optional[Sequence[Dict[str, Any]]] = None,
        embedder: Optional[Any] = None,
        dense_index: Optional[Any] = None,
        reranker: Optional[Any] = None,
        use_dense: bool = True,
    ) -> None:
        self.cfg = load_config(config_path)
        setup_logging(cfg_get(self.cfg, "project.log_level", "INFO"))

        rag_cfg = self.cfg.get("rag", {})
        self.device = str(rag_cfg.get("device", "cpu"))
        self.top_k_dense = int(rag_cfg.get("top_k_dense", 8))
        self.top_k_bm25 = int(rag_cfg.get("top_k_bm25", 8))
        self.rrf_k = int(rag_cfg.get("rrf_k", 60))
        self.top_k_final = int(rag_cfg.get("top_k_final", 4))

        self.chunks: List[Dict[str, Any]] = (
            list(chunks) if chunks is not None else self._load_chunks()
        )
        self._id_to_chunk = {str(c.get("chunk_id")): c for c in self.chunks}

        self.bm25 = build_bm25_index(self.chunks)
        self.reranker = reranker
        if self.reranker is None and (
            load_reranker if load_reranker is not None else bool(rag_cfg.get("load_reranker", True))
        ):
            try:
                self.reranker = CrossEncoderReranker(
                    str(rag_cfg.get("reranker_model", "BAAI/bge-reranker-base")),
                    device=self.device,
                )
            except Exception as exc:  # pragma: no cover - يعتمد على البيئة
                logger.warning("تعذر تجهيز Reranker: %s", exc)

        self.dense_index = dense_index
        if not use_dense:
            self.dense_index = None
        if self.dense_index is None and self.chunks and use_dense:
            embedder = embedder or SentenceTransformerEmbedder(
                str(rag_cfg.get("embedding_model", "BAAI/bge-m3")), device=self.device
            )
            self.dense_index = ChromaDenseIndex(
                chunks=self.chunks,
                embedder=embedder,
                persist_dir=resolve_path(cfg_get(self.cfg, "paths.chroma_dir", "data/processed/chroma_db")),
                collection_name=str(rag_cfg.get("collection_name", "engineering_docs")),
                manifest_path=resolve_path(cfg_get(self.cfg, "paths.index_manifest", "data/processed/index_manifest.json")),
            )
            try:
                self.dense_index.ensure_indexed()
            except Exception as exc:  # pragma: no cover - يعتمد على البيئة
                logger.warning(
                    "تعذر بناء الفهرس المتجهي، سيتم الاعتماد على BM25 فقط: %s", exc
                )
                self.dense_index = None

    def _load_chunks(self) -> List[Dict[str, Any]]:
        chunks_path = resolve_path(
            cfg_get(self.cfg, "paths.chunks_json", "data/processed/chunks.json")
        )
        if not chunks_path.exists():
            raise FileNotFoundError(
                f"ملف المقاطع غير موجود: {chunks_path}. شغّل الاستخراج أولاً "
                "(python -m src.ingestion.pdf_ingest)."
            )
        try:
            data = json.loads(chunks_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"ملف المقاطع غير صالح ({chunks_path}): {exc}") from exc
        if not isinstance(data, list):
            raise ValueError("chunks.json يجب أن يحتوي قائمة من المقاطع.")
        return data

    # -- الاسترجاع ------------------------------------------------------
    def _bm25_ids(self, query: str) -> List[str]:
        if self.bm25 is None:
            return []
        try:
            scores = self.bm25.get_scores(tokenize_for_bm25(query))
        except Exception as exc:  # pragma: no cover
            logger.warning("فشل بحث BM25: %s", exc)
            return []
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [
            str(self.chunks[i].get("chunk_id"))
            for i in order[: self.top_k_bm25]
            if i < len(self.chunks)
        ]

    def _dense_ids(self, query: str) -> List[str]:
        if self.dense_index is None:
            return []
        try:
            return list(self.dense_index.search(query, self.top_k_dense))
        except Exception as exc:  # pragma: no cover
            logger.warning("فشل البحث المتجهي: %s", exc)
            return []

    def _to_result(self, chunk: Dict[str, Any], score: float) -> RetrievalResult:
        return RetrievalResult(
            chunk_id=str(chunk.get("chunk_id", "")),
            text=str(chunk.get("text", "")),
            source_file=str(chunk.get("source_file", "")),
            page=int(chunk.get("page", 0) or 0),
            chapter=str(chunk.get("chapter", "")),
            content_type=str(chunk.get("content_type", "general")),
            score=float(score),
        )

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[RetrievalResult]:
        """يرجع أفضل المقاطع مع النص والمرجع ورقم الصفحة والدرجة."""
        if not query or not query.strip() or not self.chunks:
            return []
        final_k = int(top_k or self.top_k_final)

        dense_ids = self._dense_ids(query)
        bm25_ids = self._bm25_ids(query)
        fused = reciprocal_rank_fusion([dense_ids, bm25_ids], k=self.rrf_k)
        if not fused:
            return []

        merged = sorted(fused.items(), key=lambda item: item[1], reverse=True)
        candidate_ids = [cid for cid, _ in merged[: max(final_k * 3, 8)]]
        candidates = [self._id_to_chunk[cid] for cid in candidate_ids if cid in self._id_to_chunk]
        if not candidates:
            return []

        if self.reranker is not None:
            try:
                scores = self.reranker.score(query, [str(c.get("text", "")) for c in candidates])
                if len(scores) == len(candidates):
                    ranked = sorted(zip(candidates, scores), key=lambda pair: pair[1], reverse=True)
                    return [self._to_result(chunk, score) for chunk, score in ranked[:final_k]]
            except Exception as exc:  # pragma: no cover - يعتمد على البيئة
                logger.warning("فشل إعادة الترتيب، سيتم استخدام RRF: %s", exc)

        return [self._to_result(chunk, fused.get(str(chunk.get("chunk_id")), 0.0)) for chunk in candidates[:final_k]]

    def retrieve_context(self, query: str, top_k: Optional[int] = None) -> str:
        """نص السياق الجاهز للإدراج في prompt النموذج."""
        return format_context(self.retrieve(query, top_k=top_k))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="تجربة الاسترجاع الهجين.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--no-reranker", action="store_true")
    args = parser.parse_args(argv)

    retriever = HybridRetriever(
        config_path=args.config, load_reranker=not args.no_reranker
    )
    results = retriever.retrieve(args.query, top_k=args.top_k)
    if not results:
        print("لا توجد نتائج.")
        return 0
    for position, result in enumerate(results, start=1):
        print(
            f"{position}. {result.source_file} | ص{result.page} | "
            f"{result.content_type} | score={result.score:.4f}"
        )
        print(result.text[:300].replace("\n", " "))
        print("-" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
