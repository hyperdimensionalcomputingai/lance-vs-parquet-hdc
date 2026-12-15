"""Experiment 1 (Pushback Validation): Q7 Fetch Full 8,192-d FP16 Vectors — Index Fetch vs. Tuned Parquet vs. Lance.

Compares three paths on the exact same 8,192-d FP16 winemag dataset and published 25 query vectors:
  1. Published Lance path: DuckDB `lance_vector_search(..., k=20, nprobs=20, refine_factor=10)`
     (plus separate ANN-only vs. table-fetch breakdown via `lance_vector_search` IDs + `lance.take`).
  2. USearch HNSW (a) — Tuned Parquet vector fetch: `u_idx.search(q, 20)` -> fetch metadata + `hv`
     from `wines_tuned.parquet` via DuckDB -> align columns, types, and distance ordering.
  3. USearch HNSW (b) — Direct USearch FP16 index vector fetch: reuse the EXACT same candidate IDs
     from `u_idx.search(q, 20)` -> read `hv` directly via `u_idx.get(keys)` + fetch ONLY required
     metadata (`row_idx, wine_id, title`) from `wines_tuned.parquet` via DuckDB -> align schema & order.

Verifies:
  - Exact vector fidelity across all 25 x 20 = 500 candidate vectors (max abs diff == 0.0).
  - Aligned column names, Arrow types, and distance-sorted row ordering across all three paths.
  - Exact brute-force cosine Recall@20 over all 119,988 rows for BOTH Lance IVF_PQ and USearch HNSW.
  - Separate ANN-only, fetch/hydration-only, and total p50/p95 latencies (no HDC algebra in timing).
"""

from __future__ import annotations

import importlib.metadata as md
import json
import platform
import statistics
import subprocess
import time

import lance
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch
from usearch.index import Index

from lance_vs_parquet_hdc.config import (
    HV_DIM,
    LANCE_WINES_PATH,
    PARQUET_TUNED_PATH,
    RESULTS_DIR,
    USEARCH_EXPANSION_SEARCH,
    USEARCH_INDEX_PATH,
    connect_duckdb,
    save_json,
    summarize_ms,
)

K = 20
VECTOR_QUERIES_TO_RUN = 25
WARMUP_QUERIES = 2
LANCE_NPROBS = 20
LANCE_REFINE_FACTOR = 10

ALIGNED_SCHEMA = pa.schema(
    [
        pa.field("row_idx", pa.int64()),
        pa.field("wine_id", pa.int64()),
        pa.field("title", pa.string()),
        pa.field("hv", pa.list_(pa.float32(), HV_DIM)),
        pa.field("_distance", pa.float32()),
    ]
)


def get_host_info() -> dict[str, str]:
    cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
    macos = subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip()
    return {
        "cpu": cpu,
        "ram_gb": f"{mem_bytes / (1024**3):.0f} GB",
        "os": f"macOS {macos}",
        "python": platform.python_version(),
        "versions": {
            pkg: md.version(pkg)
            for pkg in ["pylance", "duckdb", "usearch", "lance-csr", "pyarrow", "torch"]
        },
    }


def compute_exact_top20(query_indices: list[int]) -> tuple[np.ndarray, list[set[int]]]:
    """Compute exact brute-force cosine top-20 ground truth over all 119,988 hypervectors."""
    ds = lance.dataset(LANCE_WINES_PATH)
    tbl = ds.to_table(columns=["hv"])
    col = tbl["hv"].combine_chunks()
    all_hvs = np.asarray(col.values.to_numpy(zero_copy_only=False), dtype=np.float16).reshape(
        len(col), HV_DIM
    )
    all_t = torch.from_numpy(all_hvs.copy()).to(torch.float32)
    q_vecs = all_hvs[query_indices].copy()
    q_t = torch.from_numpy(q_vecs).to(torch.float32)

    # Vectors are L2-normalized, so dot product == cosine similarity
    sims = q_t @ all_t.T
    top20 = torch.topk(sims, k=K, dim=1).indices.tolist()
    return q_vecs, [set(r) for r in top20]


def align_table_from_duckdb(tbl: pa.Table, keys: list[int], distances: np.ndarray) -> pa.Table:
    """Reorder DuckDB result rows to match `keys` order and cast to ALIGNED_SCHEMA."""
    row_idxs = tbl["row_idx"].to_pylist()
    pos_map = {r: i for i, r in enumerate(row_idxs)}
    order = pa.array([pos_map[k] for k in keys], type=pa.int32())
    ordered = tbl.take(order)

    # Convert DuckDB variable-list `list<l: float>` to FixedSizeList(float32, HV_DIM)
    hv_col = ordered["hv"].combine_chunks()
    flat_f32 = pa.array(
        np.asarray(hv_col.values.to_numpy(zero_copy_only=False), dtype=np.float32),
        type=pa.float32(),
    )
    hv_fsl = pa.FixedSizeListArray.from_arrays(flat_f32, HV_DIM)

    return pa.table(
        {
            "row_idx": ordered["row_idx"].cast(pa.int64()),
            "wine_id": ordered["wine_id"].cast(pa.int64()),
            "title": ordered["title"].cast(pa.string()),
            "hv": hv_fsl,
            "_distance": pa.array(distances.astype(np.float32), type=pa.float32()),
        },
        schema=ALIGNED_SCHEMA,
    )


def align_table_from_index_and_meta(
    meta_tbl: pa.Table,
    keys: list[int],
    distances: np.ndarray,
    vecs_f16: np.ndarray,
) -> pa.Table:
    """Assemble aligned Arrow table from USearch FP16 vectors + DuckDB metadata-only table."""
    row_idxs = meta_tbl["row_idx"].to_pylist()
    pos_map = {r: i for i, r in enumerate(row_idxs)}
    order = pa.array([pos_map[k] for k in keys], type=pa.int32())
    ordered = meta_tbl.take(order)

    flat_f32 = pa.array(vecs_f16.astype(np.float32).reshape(-1), type=pa.float32())
    hv_fsl = pa.FixedSizeListArray.from_arrays(flat_f32, HV_DIM)

    return pa.table(
        {
            "row_idx": ordered["row_idx"].cast(pa.int64()),
            "wine_id": ordered["wine_id"].cast(pa.int64()),
            "title": ordered["title"].cast(pa.string()),
            "hv": hv_fsl,
            "_distance": pa.array(distances.astype(np.float32), type=pa.float32()),
        },
        schema=ALIGNED_SCHEMA,
    )


def align_lance_duckdb_table(tbl: pa.Table) -> pa.Table:
    """Normalize DuckDB `lance_vector_search` output to ALIGNED_SCHEMA."""
    hv_col = tbl["hv"].combine_chunks()
    flat_f32 = pa.array(
        np.asarray(hv_col.values.to_numpy(zero_copy_only=False), dtype=np.float32),
        type=pa.float32(),
    )
    hv_fsl = pa.FixedSizeListArray.from_arrays(flat_f32, HV_DIM)
    return pa.table(
        {
            "row_idx": tbl["row_idx"].cast(pa.int64()),
            "wine_id": tbl["wine_id"].cast(pa.int64()),
            "title": tbl["title"].cast(pa.string()),
            "hv": hv_fsl,
            "_distance": tbl["_distance"].cast(pa.float32()),
        },
        schema=ALIGNED_SCHEMA,
    )


def extract_hv_f32(tbl: pa.Table) -> np.ndarray:
    col = tbl["hv"].combine_chunks()
    return np.asarray(col.values.to_numpy(zero_copy_only=False), dtype=np.float32).reshape(
        len(col), HV_DIM
    )


def main() -> None:
    prep = json.loads((RESULTS_DIR / "01_storage_prep.json").read_text())
    query_indices = prep["query_row_indices"][:VECTOR_QUERIES_TO_RUN]

    print(
        f"=== Experiment 1: Q7 (k={K}, D={HV_DIM} FP16) Index-Fetch vs. Tuned Parquet vs. Lance ==="
    )
    # Fetch only the 25 query vectors before timing so we do not evict mmap pages from OS cache
    ds = lance.dataset(LANCE_WINES_PATH)
    q_tbl = ds.take(query_indices, columns=["hv"])
    q_col = q_tbl["hv"].combine_chunks()
    q_vecs_f16 = (
        np.asarray(q_col.values.to_numpy(zero_copy_only=False), dtype=np.float16)
        .reshape(len(q_col), HV_DIM)
        .copy()
    )
    q_vecs_f32_lists = [q.astype(np.float32).tolist() for q in q_vecs_f16]

    con = connect_duckdb(load_lance=True)
    u_idx = Index.restore(str(USEARCH_INDEX_PATH), view=True)
    u_idx.expansion_search = USEARCH_EXPANSION_SEARCH

    # --- Path 1: Published Lance DuckDB path (+ ANN-only & take-only breakdown) ---
    lance_total_ms: list[float] = []
    lance_ann_ms: list[float] = []
    lance_fetch_ms: list[float] = []
    lance_got_sets: list[set[int]] = []
    lance_schema_ok = True

    for qi, qlist in enumerate(q_vecs_f32_lists):
        # 1a. Published single-query DuckDB lance_vector_search returning full hv + metadata
        t0 = time.perf_counter()
        raw_tbl = con.execute(
            f"""
            SELECT row_idx, wine_id, title, hv, _distance
            FROM lance_vector_search(
                '{LANCE_WINES_PATH}', 'hv', ?::FLOAT[{HV_DIM}],
                k = {K}, nprobs = {LANCE_NPROBS}, refine_factor = {LANCE_REFINE_FACTOR}
            )
            ORDER BY _distance ASC
            """,
            [qlist],
        ).to_arrow_table()
        aligned_lance = align_lance_duckdb_table(raw_tbl)
        t1 = time.perf_counter()

        # 1b. Diagnostic split: ANN-only (IDs + distances) and Lance native take-only
        t2 = time.perf_counter()
        ann_tbl = con.execute(
            f"""
            SELECT row_idx, _distance
            FROM lance_vector_search(
                '{LANCE_WINES_PATH}', 'hv', ?::FLOAT[{HV_DIM}],
                k = {K}, nprobs = {LANCE_NPROBS}, refine_factor = {LANCE_REFINE_FACTOR}
            )
            ORDER BY _distance ASC
            """,
            [qlist],
        ).to_arrow_table()
        t3 = time.perf_counter()
        lance_ids = ann_tbl["row_idx"].to_pylist()
        _ = ds.take(lance_ids, columns=["row_idx", "wine_id", "title", "hv"])
        t4 = time.perf_counter()

        if aligned_lance.schema != ALIGNED_SCHEMA or aligned_lance.num_rows != K:
            lance_schema_ok = False
        lance_got_sets.append(set(aligned_lance["row_idx"].to_pylist()))

        if qi >= WARMUP_QUERIES:
            lance_total_ms.append((t1 - t0) * 1000.0)
            lance_ann_ms.append((t3 - t2) * 1000.0)
            lance_fetch_ms.append((t4 - t3) * 1000.0)

    # --- Paths 2a & 2b: USearch HNSW (identical candidate IDs for Parquet fetch vs. Index fetch) ---
    usearch_ann_ms: list[float] = []
    pq_fetch_ms: list[float] = []
    pq_total_ms: list[float] = []
    idx_fetch_ms: list[float] = []
    idx_total_ms: list[float] = []
    usearch_got_sets: list[set[int]] = []

    max_abs_vec_diff = 0.0
    all_rows_exact_match = True
    all_schemas_aligned = True

    for qi, q_f16 in enumerate(q_vecs_f16):
        # Shared ANN-only search (identical candidate IDs & distances for both 2a and 2b)
        t0 = time.perf_counter()
        matches = u_idx.search(q_f16, K)
        keys_u64 = np.asarray(matches.keys, dtype=np.uint64)
        distances = np.asarray(matches.distances, dtype=np.float32)
        t1 = time.perf_counter()
        ann_ms = (t1 - t0) * 1000.0

        keys = [int(k) for k in keys_u64]
        key_str = ", ".join(str(k) for k in keys)
        usearch_got_sets.append(set(keys))

        # Path 2a: Fetch metadata + hv from Tuned Parquet via DuckDB
        t2 = time.perf_counter()
        pq_raw = con.sql(
            f"""
            SELECT row_idx, wine_id, title, hv
            FROM read_parquet('{PARQUET_TUNED_PATH}')
            WHERE row_idx IN ({key_str})
            """
        ).to_arrow_table()
        tbl_a = align_table_from_duckdb(pq_raw, keys, distances)
        t3 = time.perf_counter()
        fetch_a_ms = (t3 - t2) * 1000.0

        # Path 2b: Read hv directly from FP16 USearch index by key + metadata-only from Tuned Parquet
        t4 = time.perf_counter()
        vecs_f16 = np.asarray(u_idx.get(keys_u64), dtype=np.float16)
        meta_raw = con.sql(
            f"""
            SELECT row_idx, wine_id, title
            FROM read_parquet('{PARQUET_TUNED_PATH}')
            WHERE row_idx IN ({key_str})
            """
        ).to_arrow_table()
        tbl_b = align_table_from_index_and_meta(meta_raw, keys, distances, vecs_f16)
        t5 = time.perf_counter()
        fetch_b_ms = (t5 - t4) * 1000.0

        # Fidelity & alignment verification
        if tbl_a.schema != ALIGNED_SCHEMA or tbl_b.schema != ALIGNED_SCHEMA:
            all_schemas_aligned = False
        if (
            tbl_a["row_idx"].to_pylist() != tbl_b["row_idx"].to_pylist()
            or tbl_a["wine_id"].to_pylist() != tbl_b["wine_id"].to_pylist()
            or tbl_a["title"].to_pylist() != tbl_b["title"].to_pylist()
            or not bool(pc.all(pc.equal(tbl_a["_distance"], tbl_b["_distance"])).as_py())
        ):
            all_rows_exact_match = False

        diff = float(np.max(np.abs(extract_hv_f32(tbl_a) - extract_hv_f32(tbl_b))))
        max_abs_vec_diff = max(max_abs_vec_diff, diff)

        if qi >= WARMUP_QUERIES:
            usearch_ann_ms.append(ann_ms)
            pq_fetch_ms.append(fetch_a_ms)
            pq_total_ms.append(ann_ms + fetch_a_ms)
            idx_fetch_ms.append(fetch_b_ms)
            idx_total_ms.append(ann_ms + fetch_b_ms)

    con.close()

    # Compute exact brute-force cosine top-20 ground truth AFTER timing
    print("Computing exact brute-force cosine top-20 ground truth over 119,988 rows...")
    _, exact_top20 = compute_exact_top20(query_indices)
    lance_recalls_20 = [
        len(lance_got_sets[i] & exact_top20[i]) / float(K) for i in range(len(query_indices))
    ]
    usearch_recalls_20 = [
        len(usearch_got_sets[i] & exact_top20[i]) / float(K) for i in range(len(query_indices))
    ]

    results = {
        "host": get_host_info(),
        "meta": {
            "k": K,
            "hv_dim": HV_DIM,
            "hv_storage_dtype": "float16",
            "aligned_output_schema": str(ALIGNED_SCHEMA),
            "total_queries": len(query_indices),
            "warmup_queries": WARMUP_QUERIES,
            "measured_queries": len(query_indices) - WARMUP_QUERIES,
            "cache_state": "warm OS page cache (after 2 warmup queries)",
            "lance_nprobs": LANCE_NPROBS,
            "lance_refine_factor": LANCE_REFINE_FACTOR,
            "usearch_expansion_search": USEARCH_EXPANSION_SEARCH,
            "usearch_mode": "mmap_view",
            "hdc_algebra_included": False,
        },
        "verification": {
            "lance_schema_aligned": lance_schema_ok,
            "usearch_ab_schemas_aligned": all_schemas_aligned,
            "usearch_ab_metadata_and_order_exact_match": all_rows_exact_match,
            "usearch_ab_max_abs_vector_diff": max_abs_vec_diff,
            "lance_exact_cosine_recall_at_20": round(statistics.mean(lance_recalls_20), 4),
            "usearch_exact_cosine_recall_at_20": round(statistics.mean(usearch_recalls_20), 4),
        },
        "paths": {
            "lance_duckdb_published": {
                "ann_only": summarize_ms(lance_ann_ms),
                "fetch_only_lance_take": summarize_ms(lance_fetch_ms),
                "total_single_query": summarize_ms(lance_total_ms),
                "recall_at_20": round(statistics.mean(lance_recalls_20), 4),
            },
            "usearch_a_tuned_parquet_hv": {
                "ann_only": summarize_ms(usearch_ann_ms),
                "fetch_only": summarize_ms(pq_fetch_ms),
                "total": summarize_ms(pq_total_ms),
                "recall_at_20": round(statistics.mean(usearch_recalls_20), 4),
            },
            "usearch_b_index_hv_plus_parquet_meta": {
                "ann_only": summarize_ms(usearch_ann_ms),
                "fetch_only": summarize_ms(idx_fetch_ms),
                "total": summarize_ms(idx_total_ms),
                "recall_at_20": round(statistics.mean(usearch_recalls_20), 4),
            },
        },
    }

    out_path = RESULTS_DIR / "06_q7_index_fetch.json"
    save_json(out_path, results)

    print("\n--- Verification ---")
    for k_v, v_v in results["verification"].items():
        print(f"  {k_v}: {v_v}")

    print("\n--- Latency Summary (ms, p50 / p95) ---")
    p = results["paths"]
    print(
        f"  Lance published (single query)  : "
        f"ANN={p['lance_duckdb_published']['ann_only']['p50_ms']:.2f}/{p['lance_duckdb_published']['ann_only']['p95_ms']:.2f} | "
        f"take={p['lance_duckdb_published']['fetch_only_lance_take']['p50_ms']:.2f}/{p['lance_duckdb_published']['fetch_only_lance_take']['p95_ms']:.2f} | "
        f"total={p['lance_duckdb_published']['total_single_query']['p50_ms']:.2f}/{p['lance_duckdb_published']['total_single_query']['p95_ms']:.2f} | "
        f"R@20={p['lance_duckdb_published']['recall_at_20']:.4f}"
    )
    print(
        f"  USearch (a) Tuned Parquet HV    : "
        f"ANN={p['usearch_a_tuned_parquet_hv']['ann_only']['p50_ms']:.2f}/{p['usearch_a_tuned_parquet_hv']['ann_only']['p95_ms']:.2f} | "
        f"fetch={p['usearch_a_tuned_parquet_hv']['fetch_only']['p50_ms']:.2f}/{p['usearch_a_tuned_parquet_hv']['fetch_only']['p95_ms']:.2f} | "
        f"total={p['usearch_a_tuned_parquet_hv']['total']['p50_ms']:.2f}/{p['usearch_a_tuned_parquet_hv']['total']['p95_ms']:.2f} | "
        f"R@20={p['usearch_a_tuned_parquet_hv']['recall_at_20']:.4f}"
    )
    print(
        f"  USearch (b) Index HV + PQ meta  : "
        f"ANN={p['usearch_b_index_hv_plus_parquet_meta']['ann_only']['p50_ms']:.2f}/{p['usearch_b_index_hv_plus_parquet_meta']['ann_only']['p95_ms']:.2f} | "
        f"fetch={p['usearch_b_index_hv_plus_parquet_meta']['fetch_only']['p50_ms']:.2f}/{p['usearch_b_index_hv_plus_parquet_meta']['fetch_only']['p95_ms']:.2f} | "
        f"total={p['usearch_b_index_hv_plus_parquet_meta']['total']['p50_ms']:.2f}/{p['usearch_b_index_hv_plus_parquet_meta']['total']['p95_ms']:.2f} | "
        f"R@20={p['usearch_b_index_hv_plus_parquet_meta']['recall_at_20']:.4f}"
    )
    print(f"\nSaved Experiment 1 results to {out_path}")


if __name__ == "__main__":
    main()
