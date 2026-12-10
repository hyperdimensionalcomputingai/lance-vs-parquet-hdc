"""Shared configuration, constants, and measurement helpers for Lance vs Parquet HDC benchmarks."""

from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path
from typing import Any, Self

import duckdb
import lance_csr
import psutil
import torch

# Project paths
ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = ROOT_DIR / "data" / "winemag"
STORAGE_DIR = ROOT_DIR / "data" / "storage"
LANCE_NS_DIR = STORAGE_DIR / "lance_ns"
PARQUET_DIR = STORAGE_DIR / "parquet"
RESULTS_DIR = ROOT_DIR / "results"
DUCKDB_EXT_DIR = ROOT_DIR / ".duckdb_extensions"

# Storage paths
LANCE_WINES_PATH = LANCE_NS_DIR / "Wine.lance"
PARQUET_DEFAULT_PATH = PARQUET_DIR / "wines_default.parquet"
PARQUET_TUNED_PATH = PARQUET_DIR / "wines_tuned.parquet"
USEARCH_INDEX_PATH = PARQUET_DIR / "wines_usearch.index"

# Experiment design parameters (documented choices for this benchmark run)
RANDOM_SEED = 42
EMBEDDING_DIM = 768
HV_DIM = 8192  # Production HDC dimensionality requested for this study
NUM_QUERIES = 50  # Held-out / sampled query vectors for latency & recall stats

# Lance storage & IVF_PQ index parameters (latest stable format + best-practice IVF_PQ)
LANCE_STORAGE_VERSION = "stable"  # Resolves to 2.2 in pylance 15.0.0
IVF_NUM_PARTITIONS = 256  # ~sqrt(120k) ~ 346; 256 keeps ~470 rows/partition
IVF_NUM_SUB_VECTORS = 512  # 8192 / 512 = 16 dims per PQ sub-vector (Lance default ratio)

# Parquet random-access-tuned parameters (Onehouse-style small pages + page index)
PARQUET_TUNED_PAGE_BYTES = 50 * 1024  # ~50 KiB data pages
PARQUET_TUNED_ROW_GROUP_SIZE = 4096

# USearch sidecar HNSW parameters (standard balanced defaults)
USEARCH_CONNECTIVITY = 16
USEARCH_EXPANSION_ADD = 128
USEARCH_EXPANSION_SEARCH = 64


def make_rademacher_projection(
    in_dim: int = EMBEDDING_DIM,
    out_dim: int = HV_DIM,
    seed: int = RANDOM_SEED,
) -> torch.Tensor:
    """Create a fixed, seeded Rademacher projection matrix (+1/-1) scaled by 1/sqrt(in_dim)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bits = torch.randint(0, 2, (in_dim, out_dim), generator=gen, dtype=torch.int8)
    proj = (bits.to(torch.float32) * 2.0 - 1.0) / (in_dim**0.5)
    return proj


def project_embeddings_to_hv_f16(
    embeddings_f32: torch.Tensor,
    batch_size: int = 8192,
) -> torch.Tensor:
    """Project (N, 768) float32 embeddings into L2-normalized (N, 8192) float16 hypervectors.

    Computation stays in float32; float16 cast happens only at the storage boundary.
    """
    proj = make_rademacher_projection(embeddings_f32.shape[1], HV_DIM, RANDOM_SEED)
    n_rows = embeddings_f32.shape[0]
    out = torch.empty((n_rows, HV_DIM), dtype=torch.float16)
    for start in range(0, n_rows, batch_size):
        end = min(start + batch_size, n_rows)
        hv_f32 = embeddings_f32[start:end] @ proj
        hv_f32 = torch.nn.functional.normalize(hv_f32, p=2, dim=-1)
        out[start:end] = hv_f32.to(torch.float16)
    return out


def connect_duckdb(load_lance: bool = True) -> duckdb.DuckDBPyConnection:
    """Create a DuckDB connection configured to load the workspace-local lance extension."""
    con = duckdb.connect(config={"extension_directory": str(DUCKDB_EXT_DIR)})
    if load_lance:
        con.execute("LOAD lance;")
    return con


def build_graph_config() -> lance_csr.GraphConfig:
    """Build the shared 4-node, 3-edge lance-csr GraphConfig over Wine.lance."""
    return (
        lance_csr.GraphConfig.builder()
        .node_table("Wine", "wine_id")
        .node_table("Winery", "winery_id")
        .node_table("Variety", "variety_id")
        .node_table("Taster", "taster_id")
        .rel_table("PRODUCED_BY", "Wine", "Winery", "wine_id", "winery_id")
        .rel_table("OF_VARIETY", "Wine", "Variety", "wine_id", "variety_id")
        .rel_table("TASTED_BY", "Wine", "Taster", "wine_id", "taster_id")
        .build()
    )


def summarize_ms(samples_ms: list[float], include_bounds: bool = False) -> dict[str, float]:
    """Summarize latency samples in milliseconds (p50, p95, mean, and optional min/max)."""
    s = sorted(samples_ms)
    p95_idx = min(len(s) - 1, int(0.95 * len(s)))
    stats = {
        "p50_ms": round(statistics.median(s), 3),
        "p95_ms": round(s[p95_idx], 3),
        "mean_ms": round(statistics.mean(s), 3),
    }
    if include_bounds:
        stats["min_ms"] = round(s[0], 3)
        stats["max_ms"] = round(s[-1], 3)
    return stats


def dir_size_bytes(path: Path) -> int:
    """Return total size in bytes of a file or directory tree."""
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            total += (Path(root) / fname).stat().st_size
    return total


def current_rss_mb() -> float:
    """Return current process resident set size (RSS) in MiB."""
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def save_json(path: Path, payload: dict[str, Any]) -> None:
    """Write formatted JSON results, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


class Timer:
    """Simple perf_counter wall-clock context manager."""

    def __init__(self) -> None:
        self.start = 0.0
        self.elapsed_s = 0.0

    def __enter__(self) -> Self:
        self.start = time.perf_counter()
        return self

    def __exit__(self, *_: object) -> None:
        self.elapsed_s = time.perf_counter() - self.start
