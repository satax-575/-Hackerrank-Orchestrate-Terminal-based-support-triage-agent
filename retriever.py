"""
retriever.py — Corpus loading, chunking, embedding (sentence-transformers),
               FAISS indexing, BM25, and hybrid Reciprocal-Rank Fusion retrieval.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import List, Optional, Tuple

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from schema import Chunk, Document, RetrievedChunk
from utils import get_logger, strip_html

_log = get_logger("retriever")

CHUNK_TOKENS  = 400                                                                
CHUNK_OVERLAP = 100                      
CHARS_PER_TOK = 4                                     

CHUNK_CHARS    = CHUNK_TOKENS  * CHARS_PER_TOK         
OVERLAP_CHARS  = CHUNK_OVERLAP * CHARS_PER_TOK        

TOP_K_RETRIEVE = 10                                            
TOP_K_RETURN   = 5                                       
RRF_K          = 60                       
MIN_SCORE      = 0.35                            

EMBED_MODEL = "all-MiniLM-L6-v2"

CACHE_DIR = Path(__file__).parent / ".cache"
FAISS_INDEX_PATH = CACHE_DIR / "corpus_index.faiss"
META_PATH        = CACHE_DIR / "chunk_meta.json"



def _chunk_text(text: str) -> List[str]:
    """Sliding-window chunker on characters (approximating tokens)."""
    step = CHUNK_CHARS - OVERLAP_CHARS
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_CHARS, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start += step
    return chunks or [text]



def _slug_to_title(slug: str) -> str:
    """Convert a filename slug to a human-readable title."""
    slug = re.sub(r"^\d+[-_]", "", slug)
    return slug.replace("-", " ").replace("_", " ").title()


def load_corpus(data_dir: str | Path) -> List[Document]:
    """Walk data_dir and load every .md file as a Document."""
    data_dir = Path(data_dir).resolve()
    docs: List[Document] = []
    for md_path in sorted(data_dir.rglob("*.md")):
        rel = md_path.relative_to(data_dir)
        parts = rel.parts
        domain = parts[0].lower()                              
        category_path = "/".join(rel.parts[:-1])                    
        title = _slug_to_title(md_path.stem)
        text = md_path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            continue
        doc_id = "/".join(rel.parts).replace(".md", "")
        docs.append(Document(
            doc_id=doc_id,
            domain=domain,
            category_path=category_path,
            title=title,
            text=text,
            file_path=str(md_path),
        ))
    _log.info("Loaded %d documents from corpus", len(docs))
    return docs


def build_chunks(docs: List[Document]) -> List[Chunk]:
    """Convert documents into overlapping chunks."""
    chunks: List[Chunk] = []
    for doc in docs:
        parts = _chunk_text(doc.text)
        for i, part in enumerate(parts):
            chunks.append(Chunk(
                chunk_id=f"{doc.doc_id}__chunk{i}",
                doc_id=doc.doc_id,
                domain=doc.domain,
                category_path=doc.category_path,
                title=doc.title,
                text=part,
                file_path=doc.file_path,
                chunk_index=i,
            ))
    _log.info("Built %d chunks from %d documents", len(chunks), len(docs))
    return chunks



def _get_mtime(data_dir: Path) -> float:
    """Return the maximum mtime across all .md files in data_dir."""
    mtimes = [p.stat().st_mtime for p in data_dir.rglob("*.md")]
    return max(mtimes) if mtimes else 0.0


def _cache_is_valid(data_dir: Path) -> bool:
    """Return True if the FAISS index and meta file exist and are newer than any corpus file."""
    if not FAISS_INDEX_PATH.exists() or not META_PATH.exists():
        return False
    cache_mtime = min(FAISS_INDEX_PATH.stat().st_mtime, META_PATH.stat().st_mtime)
    corpus_mtime = _get_mtime(data_dir)
    return cache_mtime >= corpus_mtime


class CorpusRetriever:
    """
    Full hybrid retriever:
    1. Semantic search via sentence-transformers + FAISS cosine similarity.
    2. Keyword search via BM25Okapi.
    3. Merge results with Reciprocal Rank Fusion (RRF).
    Optionally run query expansion via the LLM.
    """

    def __init__(self, data_dir: str | Path, rebuild: bool = False):
        self._data_dir = Path(data_dir).resolve()
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self._model = SentenceTransformer(EMBED_MODEL)
        self._chunks: List[Chunk] = []
        self._index: Optional[faiss.IndexFlatIP] = None
        self._bm25: Optional[BM25Okapi] = None

        if rebuild or not _cache_is_valid(self._data_dir):
            _log.info("Building corpus index (this may take a minute)…")
            self._build(rebuild)
        else:
            _log.info("Loading cached corpus index…")
            self._load_cache()

        self._build_bm25()


    def _build(self, rebuild: bool) -> None:
        docs   = load_corpus(self._data_dir)
        chunks = build_chunks(docs)
        texts  = [c.text for c in chunks]

        _log.info("Embedding %d chunks with %s…", len(chunks), EMBED_MODEL)
        embeddings = self._model.encode(
            texts,
            batch_size=64,
            show_progress_bar=False,
            normalize_embeddings=True,
        ).astype(np.float32)

        dim   = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)                                           
        index.add(embeddings)

        faiss.write_index(index, str(FAISS_INDEX_PATH))
        meta = [c.model_dump() for c in chunks]
        META_PATH.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

        self._chunks = chunks
        self._index  = index
        _log.info("Corpus index built and cached at %s", CACHE_DIR)

    def _load_cache(self) -> None:
        self._index = faiss.read_index(str(FAISS_INDEX_PATH))
        raw = json.loads(META_PATH.read_text(encoding="utf-8"))
        self._chunks = [Chunk(**r) for r in raw]
        _log.info("Loaded %d chunks from cache", len(self._chunks))

    def _build_bm25(self) -> None:
        tokenised = [c.text.lower().split() for c in self._chunks]
        self._bm25 = BM25Okapi(tokenised)
        _log.debug("BM25 index built over %d chunks", len(self._chunks))


    def _semantic_search(self, query: str, k: int = TOP_K_RETRIEVE) -> List[Tuple[int, float]]:
        """Return list of (chunk_idx, score) sorted descending."""
        q_emb = self._model.encode(
            [query], normalize_embeddings=True
        ).astype(np.float32)
        scores, idxs = self._index.search(q_emb, k)
        results = [(int(i), float(s)) for i, s in zip(idxs[0], scores[0]) if i >= 0]
        return results


    def _bm25_search(self, query: str, k: int = TOP_K_RETRIEVE) -> List[Tuple[int, float]]:
        """Return list of (chunk_idx, score) sorted descending."""
        tokens = query.lower().split()
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:k]
        return [(idx, float(sc)) for idx, sc in ranked if sc > 0]


    @staticmethod
    def _rrf_merge(
        sem_results: List[Tuple[int, float]],
        bm25_results: List[Tuple[int, float]],
        k: int = RRF_K,
    ) -> List[Tuple[int, float]]:
        """Reciprocal Rank Fusion: merge two ranked lists."""
        scores: dict[int, float] = {}
        for rank, (idx, _) in enumerate(sem_results):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
        for rank, (idx, _) in enumerate(bm25_results):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
        merged = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return merged


    def _filter_by_domain(
        self,
        candidates: List[Tuple[int, float]],
        domain: str,
    ) -> List[Tuple[int, float]]:
        """If domain is known, keep only chunks from that domain."""
        if not domain or domain.lower() in ("", "none", "cross-domain", "invalid"):
            return candidates
        d = domain.lower()
        return [(i, s) for i, s in candidates if self._chunks[i].domain == d]


    def retrieve(
        self,
        query: str,
        domain: str = "",
        extra_queries: Optional[List[str]] = None,
        top_k: int = TOP_K_RETURN,
    ) -> List[RetrievedChunk]:
        """
        Retrieve top_k chunks for `query` using hybrid RRF.
        extra_queries (from query expansion) are unioned before RRF.
        domain filter is applied after merging.
        """
        all_queries = [query] + (extra_queries or [])
        all_query_text = " ".join(all_queries)

        sem_results  = []
        bm25_results = []
        for q in all_queries:
            sem_results  += self._semantic_search(q,  TOP_K_RETRIEVE)
            bm25_results += self._bm25_search(q, TOP_K_RETRIEVE)

        sem_dedup: dict[int, float] = {}
        for idx, sc in sem_results:
            sem_dedup[idx] = max(sem_dedup.get(idx, -1), sc)
        bm25_dedup: dict[int, float] = {}
        for idx, sc in bm25_results:
            bm25_dedup[idx] = max(bm25_dedup.get(idx, -1), sc)

        sem_ranked  = sorted(sem_dedup.items(),  key=lambda x: x[1], reverse=True)
        bm25_ranked = sorted(bm25_dedup.items(), key=lambda x: x[1], reverse=True)

        merged = self._rrf_merge(sem_ranked, bm25_ranked)
        filtered = self._filter_by_domain(merged, domain)

        if not filtered:
            _log.warning("Domain filter removed all results for domain=%s; using unfiltered", domain)
            filtered = merged

        sem_score_map = dict(sem_ranked)
        results: List[RetrievedChunk] = []
        for idx, rrf_score in filtered[:top_k]:
            chunk = self._chunks[idx]
            sem_score = sem_score_map.get(idx, 0.0)
            results.append(RetrievedChunk(
                chunk=chunk,
                score=float(sem_score),                                               
                retrieval_method="hybrid",
            ))

        _log.debug(
            "retrieve(): query=%r domain=%s → %d results (top score=%.3f)",
            query[:80],
            domain,
            len(results),
            results[0].score if results else 0.0,
        )
        return results

    @property
    def max_score(self) -> float:
        """Convenience: max score from last retrieval (use results[0].score instead)."""
        return 0.0
