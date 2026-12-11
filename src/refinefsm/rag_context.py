"""RAG audit context (v13 Section 5.4 context ablation).

The rag-context ablation replaces the anchor gadget slices with the top-k
most similar source chunks of the vendored target files, retrieved for the
audit query (observed outcome + anchor reasons). Chunking is fixed-size line
windows with overlap; similarity is cosine over embeddings.

Embeddings call the zhipu open platform (``/api/paas/v4/embeddings``) with
the same ``ZHIPU_API_KEY`` the live LLM backend uses, cached on disk by
(model, sha256(text)) so repeats and matrix runs never re-embed a chunk.
When no key is available (deterministic backend runs) or the API fails, a
hashed bag-of-words vector is used instead and ``fallback=True`` is reported
so the run's stats disclose it - under the deterministic backend the context
is ignored anyway (hash-neutral), so this only affects cost, not results.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import urllib.request
from typing import Dict, List, Optional, Tuple

EMBED_URL = "https://open.bigmodel.cn/api/paas/v4/embeddings"
DEFAULT_MODEL = "embedding-3"
DEFAULT_K = 5
DEFAULT_CHUNK_LINES = 40
_BOW_DIMS = 256

_TOKEN_RE = re.compile(r"[A-Za-z_]\w*")


def chunk_file(path: str, chunk_lines: int, stride: Optional[int] = None) -> List[dict]:
    """Fixed-size line windows with overlap (default stride = half the
    window). Blank-only chunks are dropped (they carry no retrievable
    signal). Chunks are 1-based inclusive line spans of the file."""
    stride = stride if stride is not None else max(1, chunk_lines // 2)
    with open(path, "r", encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    out: List[dict] = []
    start = 1
    while start <= len(lines):
        end = min(start + chunk_lines - 1, len(lines))
        text = "\n".join(lines[start - 1:end])
        if text.strip():
            out.append({"file": path, "line_start": start, "line_end": end, "text": text})
        if end >= len(lines):
            break
        start += stride
    return out


def _hash_bow(texts: List[str]) -> List[List[float]]:
    """Deterministic fallback embedding: hashed bag-of-words, L2-normalized.
    Disclosed via the retriever's ``fallback`` flag - it is a lexical
    stand-in for the embedding model, not a hidden equivalent."""
    vecs: List[List[float]] = []
    for t in texts:
        v = [0.0] * _BOW_DIMS
        for tok in _TOKEN_RE.findall(t.lower()):
            h = hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest()
            v[int.from_bytes(h, "big") % _BOW_DIMS] += 1.0
        norm = sum(x * x for x in v) ** 0.5
        vecs.append([x / norm for x in v] if norm else v)
    return vecs


class _EmbedCache:
    """Disk cache keyed by (model, sha256(text)) -> vector. Loads once,
    saves on close (atomic tmp+rename) - matrix runs share one cache file."""

    def __init__(self, path: Optional[str]) -> None:
        self.path = path
        self.data: Dict[str, list] = {}
        self.dirty = False
        if path and os.path.isfile(path):
            try:
                self.data = json.load(open(path, encoding="utf-8"))
            except (OSError, ValueError):
                self.data = {}

    def get(self, model: str, text: str) -> Optional[list]:
        return self.data.get(f"{model}:{hashlib.sha256(text.encode('utf-8')).hexdigest()}")

    def put(self, model: str, text: str, vec: list) -> None:
        self.data[f"{model}:{hashlib.sha256(text.encode('utf-8')).hexdigest()}"] = vec
        self.dirty = True

    def close(self) -> None:
        if not (self.path and self.dirty):
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(self.path) or ".",
                                   suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(self.data, fh)
            os.replace(tmp, self.path)
        except OSError:
            pass


def _embed_api(texts: List[str], model: str, api_key: str) -> Optional[List[List[float]]]:
    """One batched embeddings call; None on any transport/API failure (the
    caller falls back - a half-embedded index must not mix vector spaces)."""
    body = json.dumps({"model": model, "input": texts}).encode("utf-8")
    req = urllib.request.Request(
        EMBED_URL, data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        # response order matches input order (zhipu embeddings API contract)
        return [[float(x) for x in item["embedding"]] for item in payload["data"]]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(x * x for x in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


class RagRetriever:
    """Chunk one or more vendored files and answer queries with top-k chunks.

    ``stats`` carries everything the paper reports: k, chunk size, embedding
    model, cache hit/miss counts, and whether the hashed-BoW fallback was
    used (deterministic runs / API failure)."""

    def __init__(self, files: List[str], chunk_lines: int = DEFAULT_CHUNK_LINES,
                 model: str = DEFAULT_MODEL, cache_path: Optional[str] = None,
                 api_key: Optional[str] = None) -> None:
        self.model = model
        self.chunk_lines = chunk_lines
        self.chunks: List[dict] = []
        for f in files:
            try:
                self.chunks.extend(chunk_file(f, chunk_lines))
            except OSError:
                continue
        self.stats = {"k": 0, "chunk_lines": chunk_lines, "model": model,
                      "n_chunks": len(self.chunks), "cache_hits": 0,
                      "cache_misses": 0, "fallback": False, "files": files}
        self._api_key = api_key or os.environ.get("ZHIPU_API_KEY", "")
        self._cache = _EmbedCache(cache_path)
        self._matrix: Optional[List[List[float]]] = None

    def _embed(self, texts: List[str]) -> List[List[float]]:
        out: List[Optional[List[float]]] = [self._cache.get(self.model, t) for t in texts]
        missing = [i for i, v in enumerate(out) if v is None]
        for i in [i for i, v in enumerate(out) if v is not None]:
            self.stats["cache_hits"] += 1
        if missing:
            self.stats["cache_misses"] += len(missing)
            new_texts = [texts[i] for i in missing]
            vecs: Optional[List[List[float]]] = None
            if self._api_key:
                vecs = _embed_api(new_texts, self.model, self._api_key)
                if vecs is None:
                    self.stats["fallback"] = True
            else:
                self.stats["fallback"] = True
            if vecs is None:
                vecs = _hash_bow(new_texts)
            for i, v in zip(missing, vecs):
                out[i] = v
                self._cache.put(self.model, texts[i], v)
        return [v for v in out if v is not None]

    def retrieve(self, query: str, k: int = DEFAULT_K) -> List[dict]:
        """Top-k chunks by cosine similarity to ``query``."""
        self.stats["k"] = k
        if not self.chunks:
            return []
        if self._matrix is None:
            self._matrix = self._embed([c["text"] for c in self.chunks])
        qv = self._embed([query])[0]
        scored = sorted(
            (( _cosine(qv, v), i) for i, v in enumerate(self._matrix)),
            reverse=True)
        picked: List[dict] = []
        seen_spans = set()  # drop near-duplicates from overlapping windows
        for score, i in scored:
            span = (self.chunks[i]["file"], self.chunks[i]["line_start"])
            if span in seen_spans:
                continue
            seen_spans.add(span)
            picked.append({**self.chunks[i], "score": round(score, 4)})
            if len(picked) >= k:
                break
        return picked

    def close(self) -> None:
        self._cache.close()
