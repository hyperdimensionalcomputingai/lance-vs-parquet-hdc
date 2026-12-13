"""Benchmark B: 10-Query Mixed Analytical + Vector Suite in DuckDB.

Compares:
  - DuckDB + Lance extension (native SQL pushdown + lance_vector_search on IVF_PQ)
  - DuckDB + Parquet (default & tuned) for analytical queries
  - DuckDB + Parquet (default & tuned) + USearch sidecar index (mmap view=True) for vector & hybrid queries

Also computes exact ground-truth Recall@10 for both IVF_PQ and USearch so search quality is transparent.
"""

from __future__ import annotations

import json
import statistics
import time
from typing import Any

import lance
import numpy as np
import torch
from usearch.index import Index

from lance_vs_parquet_hdc.config import (
    HV_DIM,
    LANCE_WINES_PATH,
    PARQUET_DEFAULT_PATH,
    PARQUET_TUNED_PATH,
    RESULTS_DIR,
    USEARCH_EXPANSION_SEARCH,
    USEARCH_INDEX_PATH,
    connect_duckdb,
    save_json,
    summarize_ms,
)

ANALYTICAL_RUNS = 10
ANALYTICAL_WARMUP = 2
VECTOR_QUERIES_TO_RUN = 25
LANCE_NPROBS = 20
LANCE_REFINE_FACTOR = 10


def run_analytical_suite() -> dict[str, Any]:
    """Run 4 analytical SQL queries across Lance, Parquet Default, and Parquet Tuned in DuckDB."""
    con = connect_duckdb(load_lance=True)
    sources = {
        "lance": f"'{LANCE_WINES_PATH}'",
        "parquet_default": f"read_parquet('{PARQUET_DEFAULT_PATH}')",
        "parquet_tuned": f"read_parquet('{PARQUET_TUNED_PATH}')",
    }

    queries = {
        "Q1_agg_country": """
            SELECT country, COUNT(*) AS n, AVG(points) AS avg_pts, AVG(price) AS avg_price
            FROM {src}
            WHERE country IS NOT NULL
            GROUP BY country
            ORDER BY n DESC
            LIMIT 15
        """,
        "Q2_selective_filter": """
            SELECT wine_id, title, variety, points, price
            FROM {src}
            WHERE country = 'France' AND points >= 93 AND price <= 60
            ORDER BY points DESC, price ASC
            LIMIT 50
        """,
        "Q3_variety_stats": """
            SELECT variety, COUNT(*) AS n, AVG(points) AS avg_pts, MEDIAN(price) AS med_price
            FROM {src}
            WHERE variety IS NOT NULL AND price IS NOT NULL
            GROUP BY variety
            HAVING COUNT(*) >= 200
            ORDER BY avg_pts DESC
            LIMIT 20
        """,
        "Q4_old_world_vintage": """
            SELECT is_old_world, vintage, COUNT(*) AS n, AVG(price) AS avg_price, AVG(points) AS avg_pts
            FROM {src}
            WHERE vintage >= 2005 AND vintage <= 2017 AND price IS NOT NULL
            GROUP BY is_old_world, vintage
            ORDER BY vintage DESC, is_old_world
        """,
    }

    out: dict[str, Any] = {}
    for qname, sql_tmpl in queries.items():
        out[qname] = {}
        row_counts: dict[str, int] = {}
        for sname, src_expr in sources.items():
            sql = sql_tmpl.format(src=src_expr)
            times: list[float] = []
            n_res = 0
            for i in range(ANALYTICAL_WARMUP + ANALYTICAL_RUNS):
                t0 = time.perf_counter()
                rows = con.execute(sql).fetchall()
                t1 = time.perf_counter()
                n_res = len(rows)
                if i >= ANALYTICAL_WARMUP:
                    times.append((t1 - t0) * 1000.0)
            out[qname][sname] = summarize_ms(times)
            row_counts[sname] = n_res
        # Verify identical result cardinality across all 3 formats
        assert len(set(row_counts.values())) == 1, f"Row count mismatch for {qname}: {row_counts}"
        out[qname]["result_rows"] = next(iter(row_counts.values()))
        print(
            f"  {qname:22s} | Lance={out[qname]['lance']['p50_ms']:6.2f} ms | "
            f"Default Parquet={out[qname]['parquet_default']['p50_ms']:6.2f} ms | "
            f"Tuned Parquet={out[qname]['parquet_tuned']['p50_ms']:6.2f} ms"
        )

    con.close()
    return out


def compute_exact_top10(query_indices: list[int]) -> tuple[np.ndarray, list[set[int]]]:
    """Load all hypervectors once via Lance to compute exact cosine top-10 ground truth for Recall@10."""
    ds = lance.dataset(LANCE_WINES_PATH)
    tbl = ds.to_table(columns=["hv"])
    col = tbl["hv"].combine_chunks()
    all_hvs = np.asarray(col.values.to_numpy(zero_copy_only=False), dtype=np.float16).reshape(
        len(col), HV_DIM
    )
    all_t = torch.from_numpy(all_hvs.copy()).to(torch.float32)
    q_vecs = all_hvs[query_indices].copy()
    q_t = torch.from_numpy(q_vecs).to(torch.float32)

    # Vectors are already L2-normalized, so dot product == cosine similarity
    sims = q_t @ all_t.T
    top10 = torch.topk(sims, k=10, dim=1).indices.tolist()
    return q_vecs, [set(r) for r in top10]


def run_vector_and_hybrid_suite(query_indices: list[int]) -> dict[str, Any]:
    """Run 6 vector & hybrid SQL+vector queries: DuckDB+Lance vs DuckDB+Parquet+USearch sidecar."""
    print("\nComputing exact cosine ground truth for Recall@10...")
    q_vecs_f16, exact_top10 = compute_exact_top10(query_indices)
    q_vecs_f32_lists = [q.astype(np.float32).tolist() for q in q_vecs_f16]

    con = connect_duckdb(load_lance=True)
    # Restore USearch external index in memory-mapped view mode (disk-backed)
    u_idx = Index.restore(str(USEARCH_INDEX_PATH), view=True)
    u_idx.expansion_search = USEARCH_EXPANSION_SEARCH

    pq_sources = {
        "parquet_default_usearch": str(PARQUET_DEFAULT_PATH),
        "parquet_tuned_usearch": str(PARQUET_TUNED_PATH),
    }

    results: dict[str, Any] = {
        "queries": {},
    }

    # --- Q5: Pure Vector Search top-10 (with metadata) + Recall@10 ---
    lance_q5_ms: list[float] = []
    lance_recalls: list[float] = []
    for qi, qlist in enumerate(q_vecs_f32_lists):
        t0 = time.perf_counter()
        rows = con.execute(
            f"""
            SELECT row_idx, wine_id, title, country, points, price, _distance
            FROM lance_vector_search(
                '{LANCE_WINES_PATH}', 'hv', ?::FLOAT[{HV_DIM}],
                k = 10, nprobs = {LANCE_NPROBS}, refine_factor = {LANCE_REFINE_FACTOR}
            )
            ORDER BY _distance ASC
            """,
            [qlist],
        ).fetchall()
        t1 = time.perf_counter()
        if qi >= 2:
            lance_q5_ms.append((t1 - t0) * 1000.0)
        got = {r[0] for r in rows}
        lance_recalls.append(len(got & exact_top10[qi]) / 10.0)

    q5_entry: dict[str, Any] = {
        "lance": {
            **summarize_ms(lance_q5_ms),
            "recall_at_10": round(statistics.mean(lance_recalls), 4),
        }
    }
    for label, pq_path in pq_sources.items():
        ms_list: list[float] = []
        recalls: list[float] = []
        for qi, q_f16 in enumerate(q_vecs_f16):
            t0 = time.perf_counter()
            matches = u_idx.search(q_f16, 10)
            keys = [int(k) for k in matches.keys]
            key_str = ", ".join(str(k) for k in keys)
            rows = con.execute(
                f"""
                SELECT row_idx, wine_id, title, country, points, price
                FROM read_parquet('{pq_path}')
                WHERE row_idx IN ({key_str})
                """
            ).fetchall()
            t1 = time.perf_counter()
            if qi >= 2:
                ms_list.append((t1 - t0) * 1000.0)
            recalls.append(len(set(keys) & exact_top10[qi]) / 10.0)
        q5_entry[label] = {
            **summarize_ms(ms_list),
            "recall_at_10": round(statistics.mean(recalls), 4),
        }
    results["queries"]["Q5_vec_top10_meta"] = q5_entry

    # --- Q6: Pure Vector Search top-100 (with metadata) ---
    lance_q6_ms: list[float] = []
    for qi, qlist in enumerate(q_vecs_f32_lists):
        t0 = time.perf_counter()
        _ = con.execute(
            f"""
            SELECT row_idx, wine_id, title, country, points, price, _distance
            FROM lance_vector_search(
                '{LANCE_WINES_PATH}', 'hv', ?::FLOAT[{HV_DIM}],
                k = 100, nprobs = {LANCE_NPROBS}, refine_factor = {LANCE_REFINE_FACTOR}
            )
            ORDER BY _distance ASC
            """,
            [qlist],
        ).fetchall()
        t1 = time.perf_counter()
        if qi >= 2:
            lance_q6_ms.append((t1 - t0) * 1000.0)

    q6_entry: dict[str, Any] = {"lance": summarize_ms(lance_q6_ms)}
    for label, pq_path in pq_sources.items():
        ms_list = []
        for qi, q_f16 in enumerate(q_vecs_f16):
            t0 = time.perf_counter()
            matches = u_idx.search(q_f16, 100)
            key_str = ", ".join(str(int(k)) for k in matches.keys)
            _ = con.execute(
                f"""
                SELECT row_idx, wine_id, title, country, points, price
                FROM read_parquet('{pq_path}')
                WHERE row_idx IN ({key_str})
                """
            ).fetchall()
            t1 = time.perf_counter()
            if qi >= 2:
                ms_list.append((t1 - t0) * 1000.0)
        q6_entry[label] = summarize_ms(ms_list)
    results["queries"]["Q6_vec_top100_meta"] = q6_entry

    # --- Q7: Vector Search top-20 + Full 8192-dim Hypervector Hydration (for HDC rescoring) ---
    lance_q7_ms: list[float] = []
    for qi, qlist in enumerate(q_vecs_f32_lists):
        t0 = time.perf_counter()
        _ = con.execute(
            f"""
            SELECT row_idx, wine_id, title, hv, _distance
            FROM lance_vector_search(
                '{LANCE_WINES_PATH}', 'hv', ?::FLOAT[{HV_DIM}],
                k = 20, nprobs = {LANCE_NPROBS}, refine_factor = {LANCE_REFINE_FACTOR}
            )
            ORDER BY _distance ASC
            """,
            [qlist],
        ).to_arrow_table()
        t1 = time.perf_counter()
        if qi >= 2:
            lance_q7_ms.append((t1 - t0) * 1000.0)

    q7_entry: dict[str, Any] = {"lance": summarize_ms(lance_q7_ms)}
    for label, pq_path in pq_sources.items():
        ms_list = []
        for qi, q_f16 in enumerate(q_vecs_f16):
            t0 = time.perf_counter()
            matches = u_idx.search(q_f16, 20)
            key_str = ", ".join(str(int(k)) for k in matches.keys)
            _ = con.execute(
                f"""
                SELECT row_idx, wine_id, title, hv
                FROM read_parquet('{pq_path}')
                WHERE row_idx IN ({key_str})
                """
            ).to_arrow_table()
            t1 = time.perf_counter()
            if qi >= 2:
                ms_list.append((t1 - t0) * 1000.0)
        q7_entry[label] = summarize_ms(ms_list)
    results["queries"]["Q7_vec_top20_hydrate_hv"] = q7_entry

    # --- Q8: Filtered Hybrid Search (country = 'France' AND price <= 50, top-10) ---
    # Lance: single prefiltered vector search in SQL.
    # Parquet+USearch: over-fetch candidates from USearch (k=200) -> filter in DuckDB -> top-10.
    lance_q8_ms: list[float] = []
    lance_q8_counts: list[int] = []
    for qi, qlist in enumerate(q_vecs_f32_lists):
        t0 = time.perf_counter()
        rows = con.execute(
            f"""
            SELECT row_idx, wine_id, title, country, price, points, _distance
            FROM lance_vector_search(
                '{LANCE_WINES_PATH}', 'hv', ?::FLOAT[{HV_DIM}],
                k = 10, nprobs = {LANCE_NPROBS}, refine_factor = {LANCE_REFINE_FACTOR},
                prefilter = true
            )
            WHERE country = 'France' AND price <= 50
            ORDER BY _distance ASC
            """,
            [qlist],
        ).fetchall()
        t1 = time.perf_counter()
        if qi >= 2:
            lance_q8_ms.append((t1 - t0) * 1000.0)
        lance_q8_counts.append(len(rows))

    q8_entry: dict[str, Any] = {
        "lance": {
            **summarize_ms(lance_q8_ms),
            "avg_returned_rows": round(statistics.mean(lance_q8_counts), 2),
        }
    }
    for label, pq_path in pq_sources.items():
        ms_list = []
        counts = []
        for qi, q_f16 in enumerate(q_vecs_f16):
            t0 = time.perf_counter()
            matches = u_idx.search(q_f16, 200)
            dist_map = {int(k): float(d) for k, d in zip(matches.keys, matches.distances)}
            key_str = ", ".join(str(k) for k in dist_map)
            rows = con.execute(
                f"""
                SELECT row_idx, wine_id, title, country, price, points
                FROM read_parquet('{pq_path}')
                WHERE row_idx IN ({key_str}) AND country = 'France' AND price <= 50
                """
            ).fetchall()
            rows.sort(key=lambda r: dist_map[r[0]])
            rows = rows[:10]
            t1 = time.perf_counter()
            if qi >= 2:
                ms_list.append((t1 - t0) * 1000.0)
            counts.append(len(rows))
        q8_entry[label] = {
            **summarize_ms(ms_list),
            "avg_returned_rows": round(statistics.mean(counts), 2),
        }
    results["queries"]["Q8_hybrid_france_price_le_50"] = q8_entry

    # --- Q9: Filtered Hybrid Search (is_90_plus = true AND vintage >= 2012, top-10) ---
    lance_q9_ms: list[float] = []
    lance_q9_counts: list[int] = []
    for qi, qlist in enumerate(q_vecs_f32_lists):
        t0 = time.perf_counter()
        rows = con.execute(
            f"""
            SELECT row_idx, wine_id, title, vintage, points, price, _distance
            FROM lance_vector_search(
                '{LANCE_WINES_PATH}', 'hv', ?::FLOAT[{HV_DIM}],
                k = 10, nprobs = {LANCE_NPROBS}, refine_factor = {LANCE_REFINE_FACTOR},
                prefilter = true
            )
            WHERE is_90_plus = true AND vintage >= 2012
            ORDER BY _distance ASC
            """,
            [qlist],
        ).fetchall()
        t1 = time.perf_counter()
        if qi >= 2:
            lance_q9_ms.append((t1 - t0) * 1000.0)
        lance_q9_counts.append(len(rows))

    q9_entry: dict[str, Any] = {
        "lance": {
            **summarize_ms(lance_q9_ms),
            "avg_returned_rows": round(statistics.mean(lance_q9_counts), 2),
        }
    }
    for label, pq_path in pq_sources.items():
        ms_list = []
        counts = []
        for qi, q_f16 in enumerate(q_vecs_f16):
            t0 = time.perf_counter()
            matches = u_idx.search(q_f16, 200)
            dist_map = {int(k): float(d) for k, d in zip(matches.keys, matches.distances)}
            key_str = ", ".join(str(k) for k in dist_map)
            rows = con.execute(
                f"""
                SELECT row_idx, wine_id, title, vintage, points, price
                FROM read_parquet('{pq_path}')
                WHERE row_idx IN ({key_str}) AND is_90_plus = true AND vintage >= 2012
                """
            ).fetchall()
            rows.sort(key=lambda r: dist_map[r[0]])
            rows = rows[:10]
            t1 = time.perf_counter()
            if qi >= 2:
                ms_list.append((t1 - t0) * 1000.0)
            counts.append(len(rows))
        q9_entry[label] = {
            **summarize_ms(ms_list),
            "avg_returned_rows": round(statistics.mean(counts), 2),
        }
    results["queries"]["Q9_hybrid_90plus_vintage2012"] = q9_entry

    # --- Q10: Vector Search top-50 feeding SQL GROUP BY country aggregation ---
    lance_q10_ms: list[float] = []
    for qi, qlist in enumerate(q_vecs_f32_lists):
        t0 = time.perf_counter()
        _ = con.execute(
            f"""
            SELECT country, COUNT(*) AS n, AVG(points) AS avg_pts, AVG(price) AS avg_price
            FROM lance_vector_search(
                '{LANCE_WINES_PATH}', 'hv', ?::FLOAT[{HV_DIM}],
                k = 50, nprobs = {LANCE_NPROBS}, refine_factor = {LANCE_REFINE_FACTOR}
            )
            GROUP BY country
            ORDER BY n DESC
            """,
            [qlist],
        ).fetchall()
        t1 = time.perf_counter()
        if qi >= 2:
            lance_q10_ms.append((t1 - t0) * 1000.0)

    q10_entry: dict[str, Any] = {"lance": summarize_ms(lance_q10_ms)}
    for label, pq_path in pq_sources.items():
        ms_list = []
        for qi, q_f16 in enumerate(q_vecs_f16):
            t0 = time.perf_counter()
            matches = u_idx.search(q_f16, 50)
            key_str = ", ".join(str(int(k)) for k in matches.keys)
            _ = con.execute(
                f"""
                SELECT country, COUNT(*) AS n, AVG(points) AS avg_pts, AVG(price) AS avg_price
                FROM read_parquet('{pq_path}')
                WHERE row_idx IN ({key_str})
                GROUP BY country
                ORDER BY n DESC
                """
            ).fetchall()
            t1 = time.perf_counter()
            if qi >= 2:
                ms_list.append((t1 - t0) * 1000.0)
        q10_entry[label] = summarize_ms(ms_list)
    results["queries"]["Q10_vec_top50_agg_country"] = q10_entry

    con.close()

    for qname, entry in results["queries"].items():
        l_p50 = entry["lance"]["p50_ms"]
        d_p50 = entry["parquet_default_usearch"]["p50_ms"]
        t_p50 = entry["parquet_tuned_usearch"]["p50_ms"]
        extra = ""
        if "recall_at_10" in entry["lance"]:
            extra = (
                f" | Recall@10: Lance={entry['lance']['recall_at_10']:.3f}, "
                f"USearch={entry['parquet_default_usearch']['recall_at_10']:.3f}"
            )
        print(
            f"  {qname:28s} | Lance={l_p50:6.2f} ms | "
            f"Default Parquet+US={d_p50:6.2f} ms | Tuned Parquet+US={t_p50:6.2f} ms{extra}"
        )

    return results


def main() -> None:
    prep = json.loads((RESULTS_DIR / "01_storage_prep.json").read_text())
    query_indices = prep["query_row_indices"][:VECTOR_QUERIES_TO_RUN]

    print("=== Benchmark B (Part 1): 4 Analytical SQL Queries in DuckDB ===")
    analytical = run_analytical_suite()

    print("\n=== Benchmark B (Part 2): 6 Vector & Hybrid Queries in DuckDB ===")
    vector_hybrid = run_vector_and_hybrid_suite(query_indices)

    payload = {
        "meta": {
            "analytical_runs": ANALYTICAL_RUNS,
            "vector_queries": len(query_indices),
            "lance_nprobs": LANCE_NPROBS,
            "lance_refine_factor": LANCE_REFINE_FACTOR,
            "usearch_expansion_search": USEARCH_EXPANSION_SEARCH,
            "usearch_mode": "mmap_view",
        },
        "analytical": analytical,
        "vector_hybrid": vector_hybrid,
    }
    out_path = RESULTS_DIR / "03_duckdb_suite.json"
    save_json(out_path, payload)
    print(f"\nSaved Benchmark B results to {out_path}")


if __name__ == "__main__":
    main()
