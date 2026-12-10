"""Benchmark A: Wide FSL (D=8,192 float16) random take + TorchHD compute.

Compares:
  - Lance v2.2 (Zstd, zero layout tuning): dataset.take()
  - Parquet Default (Zstd): PyArrow dataset.take() & DuckDB read_parquet()
  - Parquet Tuned (50 KiB pages, RG=4096, page index, Zstd): PyArrow dataset.take() & DuckDB read_parquet()
"""

from __future__ import annotations

import time
from typing import Any

import lance
import numpy as np
import pyarrow as pa
import pyarrow.dataset as pads
import torch
import torchhd

from lance_vs_parquet_hdc.config import (
    HV_DIM,
    LANCE_WINES_PATH,
    PARQUET_DEFAULT_PATH,
    PARQUET_TUNED_PATH,
    RANDOM_SEED,
    RESULTS_DIR,
    connect_duckdb,
    current_rss_mb,
    save_json,
    summarize_ms,
)

TAKE_SIZES = [10, 100, 1000]
NUM_TRIALS = 5
NUM_WARMUP = 1
TAKE_COLS = ["row_idx", "wine_id", "title", "country", "points", "price", "hv"]


def arrow_fsl_to_torch_f32(table: pa.Table) -> torch.Tensor:
    """Convert Arrow FixedSizeList(float16/float32, HV_DIM) column to contiguous float32 Tensor."""
    col = table["hv"].combine_chunks()
    flat = np.asarray(col.values.to_numpy(zero_copy_only=False))
    arr = flat.reshape(len(col), HV_DIM)
    return torch.from_numpy(arr.copy()).to(torch.float32)


def run_torchhd_rescore(
    hvs_f32: torch.Tensor, query_f32: torch.Tensor, role_f32: torch.Tensor
) -> torch.Tensor:
    """Realistic HDC step: unbind a role vector and compute cosine similarity against query."""
    unbound = torchhd.bind(hvs_f32, role_f32)
    return torchhd.cosine_similarity(unbound, query_f32)


def bench_lance_take(
    ds: lance.LanceDataset,
    index_batches: list[list[int]],
    query_f32: torch.Tensor,
    role_f32: torch.Tensor,
) -> dict[str, Any]:
    io_ms: list[float] = []
    e2e_ms: list[float] = []
    for i, idxs in enumerate(index_batches):
        t0 = time.perf_counter()
        tbl = ds.take(idxs, columns=TAKE_COLS)
        t1 = time.perf_counter()
        hvs_f32 = arrow_fsl_to_torch_f32(tbl)
        _ = run_torchhd_rescore(hvs_f32, query_f32, role_f32)
        t2 = time.perf_counter()
        if i >= NUM_WARMUP:
            io_ms.append((t1 - t0) * 1000.0)
            e2e_ms.append((t2 - t0) * 1000.0)
    return {
        "io_only": summarize_ms(io_ms, include_bounds=True),
        "e2e_with_torchhd": summarize_ms(e2e_ms, include_bounds=True),
    }


def bench_pyarrow_parquet_take(
    pq_path: str,
    index_batches: list[list[int]],
    query_f32: torch.Tensor,
    role_f32: torch.Tensor,
) -> dict[str, Any]:
    pq_ds = pads.dataset(pq_path, format="parquet")
    io_ms: list[float] = []
    e2e_ms: list[float] = []
    for i, idxs in enumerate(index_batches):
        t0 = time.perf_counter()
        tbl = pq_ds.take(idxs, columns=TAKE_COLS)
        t1 = time.perf_counter()
        hvs_f32 = arrow_fsl_to_torch_f32(tbl)
        _ = run_torchhd_rescore(hvs_f32, query_f32, role_f32)
        t2 = time.perf_counter()
        if i >= NUM_WARMUP:
            io_ms.append((t1 - t0) * 1000.0)
            e2e_ms.append((t2 - t0) * 1000.0)
    return {
        "io_only": summarize_ms(io_ms, include_bounds=True),
        "e2e_with_torchhd": summarize_ms(e2e_ms, include_bounds=True),
    }


def bench_duckdb_parquet_take(
    pq_path: str,
    index_batches: list[list[int]],
    query_f32: torch.Tensor,
    role_f32: torch.Tensor,
) -> dict[str, Any]:
    con = connect_duckdb(load_lance=False)
    cols_sql = ", ".join(TAKE_COLS)
    io_ms: list[float] = []
    e2e_ms: list[float] = []
    for i, idxs in enumerate(index_batches):
        idx_list = ", ".join(str(x) for x in idxs)
        sql = f"SELECT {cols_sql} FROM read_parquet('{pq_path}') WHERE row_idx IN ({idx_list})"
        t0 = time.perf_counter()
        tbl = con.execute(sql).to_arrow_table()
        t1 = time.perf_counter()
        hvs_f32 = arrow_fsl_to_torch_f32(tbl)
        _ = run_torchhd_rescore(hvs_f32, query_f32, role_f32)
        t2 = time.perf_counter()
        if i >= NUM_WARMUP:
            io_ms.append((t1 - t0) * 1000.0)
            e2e_ms.append((t2 - t0) * 1000.0)
    con.close()
    return {
        "io_only": summarize_ms(io_ms, include_bounds=True),
        "e2e_with_torchhd": summarize_ms(e2e_ms, include_bounds=True),
    }


def main() -> None:
    ds = lance.dataset(LANCE_WINES_PATH)
    n_rows = ds.count_rows()
    print(f"Benchmark A: FSL random take (N={n_rows:,}, D={HV_DIM}, float16)")

    rng = np.random.default_rng(RANDOM_SEED + 100)
    gen = torch.Generator(device="cpu").manual_seed(RANDOM_SEED + 101)
    query_f32 = torch.nn.functional.normalize(torch.randn((1, HV_DIM), generator=gen), dim=-1)
    role_f32 = torchhd.random(1, HV_DIM, dtype=torch.float32, generator=gen)

    results: dict[str, Any] = {
        "meta": {
            "num_rows": n_rows,
            "hv_dim": HV_DIM,
            "take_sizes": TAKE_SIZES,
            "num_trials": NUM_TRIALS,
            "num_warmup": NUM_WARMUP,
            "columns": TAKE_COLS,
        },
        "benchmarks": {},
    }

    for k in TAKE_SIZES:
        batches = [
            sorted(rng.choice(n_rows, size=k, replace=False).tolist())
            for _ in range(NUM_WARMUP + NUM_TRIALS)
        ]
        print(f"\n--- k = {k} random rows ---", flush=True)
        rss_before = current_rss_mb()
        res_lance = bench_lance_take(ds, batches, query_f32, role_f32)
        rss_after_lance = current_rss_mb()
        print(
            f"  Lance take             : p50={res_lance['io_only']['p50_ms']:8.2f} ms "
            f"(e2e={res_lance['e2e_with_torchhd']['p50_ms']:8.2f} ms)",
            flush=True,
        )

        res_pq_def_pa = bench_pyarrow_parquet_take(
            str(PARQUET_DEFAULT_PATH), batches, query_f32, role_f32
        )
        print(
            f"  Parquet default (PA)   : p50={res_pq_def_pa['io_only']['p50_ms']:8.2f} ms "
            f"(e2e={res_pq_def_pa['e2e_with_torchhd']['p50_ms']:8.2f} ms)",
            flush=True,
        )

        res_pq_tun_pa = bench_pyarrow_parquet_take(
            str(PARQUET_TUNED_PATH), batches, query_f32, role_f32
        )
        print(
            f"  Parquet tuned   (PA)   : p50={res_pq_tun_pa['io_only']['p50_ms']:8.2f} ms "
            f"(e2e={res_pq_tun_pa['e2e_with_torchhd']['p50_ms']:8.2f} ms)",
            flush=True,
        )

        res_pq_def_ddb = bench_duckdb_parquet_take(
            str(PARQUET_DEFAULT_PATH), batches, query_f32, role_f32
        )
        print(
            f"  Parquet default (DDB)  : p50={res_pq_def_ddb['io_only']['p50_ms']:8.2f} ms "
            f"(e2e={res_pq_def_ddb['e2e_with_torchhd']['p50_ms']:8.2f} ms)",
            flush=True,
        )

        res_pq_tun_ddb = bench_duckdb_parquet_take(
            str(PARQUET_TUNED_PATH), batches, query_f32, role_f32
        )
        print(
            f"  Parquet tuned   (DDB)  : p50={res_pq_tun_ddb['io_only']['p50_ms']:8.2f} ms "
            f"(e2e={res_pq_tun_ddb['e2e_with_torchhd']['p50_ms']:8.2f} ms)",
            flush=True,
        )
        rss_after_all = current_rss_mb()

        results["benchmarks"][f"k={k}"] = {
            "lance_take": res_lance,
            "parquet_default_pyarrow_take": res_pq_def_pa,
            "parquet_tuned_pyarrow_take": res_pq_tun_pa,
            "parquet_default_duckdb_filter": res_pq_def_ddb,
            "parquet_tuned_duckdb_filter": res_pq_tun_ddb,
            "rss_mb": {
                "before": round(rss_before, 1),
                "after_lance": round(rss_after_lance, 1),
                "after_all": round(rss_after_all, 1),
            },
        }

    out_path = RESULTS_DIR / "02_fsl_take.json"
    save_json(out_path, results)
    print(f"\nSaved Benchmark A results to {out_path}")


if __name__ == "__main__":
    main()
