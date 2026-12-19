"""Deterministic latency and scalability benchmarking across collection sizes."""
from __future__ import annotations

from collections.abc import Sequence
import ctypes
from pathlib import Path
import random
import time
import tracemalloc
from typing import Any

from core.evaluation import latency_summary_ms
from core.retrieval import (
    bm25_search,
    build_bm25_index,
    build_lexical_index,
    build_semantic_index,
    hybrid_search,
    semantic_search,
    tfidf_search,
)
from core.types import Passage


_TOPICS = (
    ("Hierarchical Navigable Small World (HNSW)", "vector graph layers nearest neighbor beam search", "M=16 efConstruction=200"),
    ("Raft consensus", "leader election heartbeat quorum AppendEntries term", "election timeout 150 ms to 300 ms"),
    ("Write-Ahead Logging (WAL)", "sequential durability log flush group commit recovery", "4 ms or 64 KiB fsync"),
    ("Token Bucket", "burst ceiling refill admission control HTTP 429 Retry-After", "250 tokens at 40 per second"),
    ("Proof Key for Code Exchange (PKCE)", "OAuth 2.1 S256 SHA-256 authorization code challenge", "43 to 128 characters"),
    ("Multi-Version Concurrency Control (MVCC)", "snapshot isolation tuple version vacuum SSI SQLSTATE 40001", "20 percent dead tuple threshold"),
    ("Okapi BM25", "term frequency saturation inverse document frequency length normalization", "k1=1.5 b=0.75"),
    ("Reciprocal Rank Fusion (RRF)", "ordinal rank fusion disparate candidate scoring", "smoothing constant k=60"),
    ("Extended Berkeley Packet Filter (eBPF)", "kernel bytecode verifier ring buffer syscall telemetry", "1.5 percent CPU overhead"),
    ("Kubernetes Pod Disruption Budget (PDB)", "voluntary eviction minAvailable readiness drain", "45 seconds grace period"),
)

_SCALABILITY_QUERIES = (
    "What is HNSW?",
    "When do Raft clusters trigger leader elections?",
    "How does WAL group commit batch fsync calls?",
    "HTTP 429 Retry-After token bucket rate limit",
    "What does PKCE stand for?",
    "How does MVCC prevent read locks?",
    "Okapi BM25 saturation k1 and b parameters",
    "What is Reciprocal Rank Fusion?",
    "How does eBPF verifier keep probes safe?",
    "Kubernetes Pod Disruption Budget voluntary eviction",
)


def _process_rss_mb() -> float | None:
    """Best-effort current process RSS in MiB using OS primitives without extra dependencies."""
    proc_status = Path("/proc/self/status")
    if proc_status.is_file():
        try:
            for line in proc_status.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return round(int(parts[1]) / 1024.0, 2)
        except OSError:
            pass
    if hasattr(ctypes, "windll"):
        try:
            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return round(counters.WorkingSetSize / (1024.0 * 1024.0), 2)
        except Exception:
            pass
    return None


def generate_synthetic_passages(count: int, *, seed: int = 42) -> list[Passage]:
    """Generate a deterministic synthetic corpus of `count` varied technical passages."""
    if count < 1:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    adjectives = ("resilient", "distributed", "deterministic", "bounded", "concurrent", "scalable", "verified", "atomic")
    verbs = ("maintains", "guarantees", "reduces", "isolates", "coordinates", "validates", "persists", "balances")
    passages: list[Passage] = []

    for idx in range(count):
        topic, keywords, numbers = _TOPICS[idx % len(_TOPICS)]
        adj1, adj2 = rng.sample(adjectives, 2)
        verb = rng.choice(verbs)
        doc_num = (idx // 10) + 1
        page_num = ((idx % 10) // 2) + 1
        chunk_idx = (idx % 2) + 1
        file_name = f"synthetic_corpus_{doc_num:03d}.pdf"
        if idx % 10 == 0:
            body = (
                f"{topic} is a {adj1} systems design pattern that {verb} {adj2} execution "
                f"across components ({keywords}). Configured baseline target uses {numbers} "
                f"under shard-{doc_num} workload id-{idx}."
            )
        else:
            body = (
                f"Operational section {idx} discusses {adj1} {keywords} behavior when {adj2} "
                f"workloads run concurrently. Telemetry baseline reports {numbers} during "
                f"checkpoint cycle {rng.randint(100, 999)} for shard-{doc_num}."
            )
        passages.append(
            Passage(
                passage_id=f"{file_name}:{page_num}:{chunk_idx}",
                file_name=file_name,
                page_number=page_num,
                text=body,
            )
        )
    return passages


def run_scalability_benchmark(
    model: Any,
    *,
    sizes: Sequence[int] = (100, 1000, 5000),
    k: int = 5,
    iterations: int = 5,
    seed: int = 42,
    k1: float = 1.5,
    b: float = 0.75,
    rrf_k: int = 60,
) -> dict[str, Any]:
    """Measure index construction time, memory footprint, and warm retrieval latency across sizes."""
    tiers: list[dict[str, Any]] = []
    for raw_size in sizes:
        size = int(raw_size)
        if size < 1:
            continue
        passages = generate_synthetic_passages(size, seed=seed)

        rss_before = _process_rss_mb()
        tracemalloc.start()
        try:
            t0 = time.perf_counter()
            sem_index = build_semantic_index(passages, model)
            sem_build_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            lex_index = build_lexical_index(passages)
            tfidf_build_ms = (time.perf_counter() - t1) * 1000.0

            t2 = time.perf_counter()
            bm25_index = build_bm25_index(passages, k1=k1, b=b)
            bm25_build_ms = (time.perf_counter() - t2) * 1000.0

            _curr, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        rss_after = _process_rss_mb()

        methods_latency: dict[str, dict[str, float | None]] = {}
        for method in ("semantic", "bm25", "tfidf", "hybrid"):
            # Warmup query before timed runs
            if method == "semantic":
                semantic_search(sem_index, _SCALABILITY_QUERIES[0], k, lexical_index=lex_index)
            elif method == "bm25":
                bm25_search(passages, _SCALABILITY_QUERIES[0], k, index=bm25_index, k1=k1, b=b)
            elif method == "tfidf":
                tfidf_search(passages, _SCALABILITY_QUERIES[0], k, index=lex_index)
            else:
                hybrid_search(
                    sem_index,
                    _SCALABILITY_QUERIES[0],
                    k,
                    lexical_index=lex_index,
                    bm25_index=bm25_index,
                    rrf_k=rrf_k,
                    k1=k1,
                    b=b,
                )

            durations: list[float] = []
            for _it in range(iterations):
                for q in _SCALABILITY_QUERIES:
                    q0 = time.perf_counter()
                    if method == "semantic":
                        semantic_search(sem_index, q, k, lexical_index=lex_index)
                    elif method == "bm25":
                        bm25_search(passages, q, k, index=bm25_index, k1=k1, b=b)
                    elif method == "tfidf":
                        tfidf_search(passages, q, k, index=lex_index)
                    else:
                        hybrid_search(
                            sem_index,
                            q,
                            k,
                            lexical_index=lex_index,
                            bm25_index=bm25_index,
                            rrf_k=rrf_k,
                            k1=k1,
                            b=b,
                        )
                    durations.append((time.perf_counter() - q0) * 1000.0)
            methods_latency[method] = latency_summary_ms(durations)

        tiers.append(
            {
                "passage_count": size,
                "k": k,
                "iterations": iterations,
                "queries_per_iteration": len(_SCALABILITY_QUERIES),
                "index_build_ms": {
                    "semantic": round(sem_build_ms, 3),
                    "tfidf": round(tfidf_build_ms, 3),
                    "bm25": round(bm25_build_ms, 3),
                    "total": round(sem_build_ms + tfidf_build_ms + bm25_build_ms, 3),
                },
                "memory": {
                    "traced_peak_mb": round(peak_bytes / (1024.0 * 1024.0), 3),
                    "rss_before_mb": rss_before,
                    "rss_after_mb": rss_after,
                },
                "retrieval_latency_ms": methods_latency,
            }
        )

    return {
        "seed": seed,
        "k": k,
        "iterations": iterations,
        "probe_query_count": len(_SCALABILITY_QUERIES),
        "sizes": [t["passage_count"] for t in tiers],
        "tiers": tiers,
    }
