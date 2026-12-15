"""Experiment 2 (Pushback Validation): G1-G3 Graph Traversal — Materialized DuckDB vs. Parquet Views vs. lance-csr v0.19.2.

Replays G1-G3 on the exact published seeds across three engines, each isolated in its own
clean subprocess so peak process RSS (`ru_maxrss`), load/init time, and warm query latency are
uncontaminated:
  1. DuckDB over Parquet views (required columns only).
  2. DuckDB over in-memory tables (required columns only — Wine(wine_id, title), Winery, Variety,
     PRODUCED_BY, OF_VARIETY; excludes the 2 GB `hv` column).
  3. `lance-csr` v0.19.2 with persisted CSR (`persist_csr="load"` after building v0.19.2 CSR).

Verifies:
  - Equivalent output materialization (`pyarrow.Table` for all three engines).
  - Exact row-by-row content parity (actual tuples & counts, not just lengths) for G1, G2, and G3.
  - Deterministic G3 tie-breaking (`ORDER BY shared_wines DESC, wy2.winery_name ASC LIMIT 20`)
    PLUS full untruncated G3 row-by-row parity check before timing the limited query.
"""

from __future__ import annotations

import importlib.metadata as md
import json
import platform
import resource
import subprocess
import sys
import time
from typing import Any

import lance_csr
import polars as pl
import pyarrow as pa

from lance_vs_parquet_hdc.config import (
    LANCE_NS_DIR,
    PARQUET_DEFAULT_PATH,
    PARQUET_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
    build_graph_config,
    connect_duckdb,
    save_json,
    summarize_ms,
)

NUM_SEEDS = 25
NUM_WARMUP = 3
G3_SEEDS = 15


def peak_rss_mb() -> float:
    """Return process peak resident set size in MiB (macOS ru_maxrss is in bytes)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return ru / (1024 * 1024)
    return ru / 1024.0


def get_host_info() -> dict[str, Any]:
    cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    mem_bytes = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
    macos = subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip()
    return {
        "cpu": cpu,
        "ram_gb": f"{mem_bytes / (1024**3):.0f} GB",
        "os": f"macOS {macos}",
        "python": platform.python_version(),
        "versions": {
            pkg: md.version(pkg) for pkg in ["pylance", "duckdb", "lance-csr", "pyarrow", "polars"]
        },
    }


def get_published_seeds() -> tuple[list[int], list[int]]:
    """Reproduce the exact deterministic seed_wines and seed_wineries from 04_bench_graph.py."""
    produced_by = pl.read_parquet(PARQUET_DIR / "PRODUCED_BY.parquet")
    winery_counts = (
        produced_by.group_by("winery_id").len().filter(pl.col("len") >= 10).sort("winery_id")
    )
    seed_wineries = (
        winery_counts["winery_id"].sample(n=NUM_WARMUP + NUM_SEEDS, seed=RANDOM_SEED).to_list()
    )
    seed_wines_df = (
        produced_by.join(winery_counts.select("winery_id"), on="winery_id", how="inner")
        .sort("wine_id")
        .sample(n=NUM_WARMUP + NUM_SEEDS, seed=RANDOM_SEED + 1)
    )
    seed_wines = seed_wines_df["wine_id"].to_list()
    return seed_wines, seed_wineries


def table_to_canonical_rows(tbl: pa.Table, sort_rows: bool = True) -> list[list[Any]]:
    """Convert Arrow Table to canonical list of plain Python row lists for exact equality checks."""
    cols = [tbl.column(i).to_pylist() for i in range(tbl.num_columns)]
    rows = [list(r) for r in zip(*cols, strict=True)]
    if sort_rows:
        rows.sort()
    return rows


def setup_duckdb_relations(con: Any, materialize: bool) -> float:
    """Create either VIEWs or in-memory TABLEs projecting ONLY required graph columns."""
    kind = "TABLE" if materialize else "VIEW"
    t0 = time.perf_counter()
    con.execute(
        f"CREATE {kind} Wine AS SELECT wine_id, title FROM read_parquet('{PARQUET_DEFAULT_PATH}')"
    )
    con.execute(
        f"CREATE {kind} Winery AS SELECT winery_id, winery_name FROM read_parquet('{PARQUET_DIR / 'Winery.parquet'}')"
    )
    con.execute(
        f"CREATE {kind} Variety AS SELECT variety_id, variety_name FROM read_parquet('{PARQUET_DIR / 'Variety.parquet'}')"
    )
    con.execute(
        f"CREATE {kind} PRODUCED_BY AS SELECT wine_id, winery_id FROM read_parquet('{PARQUET_DIR / 'PRODUCED_BY.parquet'}')"
    )
    con.execute(
        f"CREATE {kind} OF_VARIETY AS SELECT wine_id, variety_id FROM read_parquet('{PARQUET_DIR / 'OF_VARIETY.parquet'}')"
    )
    return (time.perf_counter() - t0) * 1000.0


def run_worker(mode: str, seeds_path: str, out_path: str) -> None:
    """Run one engine in a clean isolated process and write timings, RSS, and canonical rows."""
    with open(seeds_path) as f:
        seeds = json.load(f)
    seed_wines: list[int] = seeds["seed_wines"]
    seed_wineries: list[int] = seeds["seed_wineries"]
    g3_wineries = seed_wineries[: NUM_WARMUP + G3_SEEDS]

    init_ms = 0.0
    csr_stats: dict[str, Any] | None = None
    con = None
    csr_eng = None

    if mode in ("duckdb_views", "duckdb_mem"):
        con = connect_duckdb(load_lance=False)
        init_ms = setup_duckdb_relations(con, materialize=(mode == "duckdb_mem"))
    elif mode == "lance_csr":
        cfg = build_graph_config()
        ns = lance_csr.DirNamespace(str(LANCE_NS_DIR))
        t0 = time.perf_counter()
        csr_eng = lance_csr.CypherEngine(cfg, ns, use_csr=True, persist_csr="load")
        init_ms = (time.perf_counter() - t0) * 1000.0
        csr_stats = csr_eng.csr_stats()
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # --- G1: 2-Hop Sibling Wines from Same Winery ---
    g1_ms: list[float] = []
    g1_rows: list[list[list[Any]]] = []
    for i, wid in enumerate(seed_wines):
        if mode == "lance_csr":
            q = (
                f"MATCH (w1:Wine)-[:PRODUCED_BY]->(wy:Winery)<-[:PRODUCED_BY]-(w2:Wine) "
                f"WHERE w1.wine_id = {wid} "
                f"RETURN w2.wine_id, w2.title, wy.winery_name"
            )
            t0 = time.perf_counter()
            tbl = csr_eng.execute(q)
            t1 = time.perf_counter()
        else:
            q = f"""
                SELECT w2.wine_id, w2.title, wy.winery_name
                FROM Wine w1
                JOIN PRODUCED_BY e1 ON w1.wine_id = e1.wine_id
                JOIN Winery wy ON e1.winery_id = wy.winery_id
                JOIN PRODUCED_BY e2 ON wy.winery_id = e2.winery_id
                JOIN Wine w2 ON e2.wine_id = w2.wine_id
                WHERE w1.wine_id = {wid} AND w2.wine_id <> w1.wine_id
            """
            t0 = time.perf_counter()
            tbl = con.sql(q).to_arrow_table()
            t1 = time.perf_counter()
        if i >= NUM_WARMUP:
            g1_ms.append((t1 - t0) * 1000.0)
        g1_rows.append(table_to_canonical_rows(tbl, sort_rows=True))

    # --- G2: 2-Hop Winery -> Wine -> Variety ---
    g2_ms: list[float] = []
    g2_rows: list[list[list[Any]]] = []
    for i, wyid in enumerate(seed_wineries):
        if mode == "lance_csr":
            q = (
                f"MATCH (wy:Winery)<-[:PRODUCED_BY]-(w:Wine)-[:OF_VARIETY]->(v:Variety) "
                f"WHERE wy.winery_id = {wyid} "
                f"RETURN DISTINCT v.variety_id, v.variety_name"
            )
            t0 = time.perf_counter()
            tbl = csr_eng.execute(q)
            t1 = time.perf_counter()
        else:
            q = f"""
                SELECT DISTINCT v.variety_id, v.variety_name
                FROM Winery wy
                JOIN PRODUCED_BY e1 ON wy.winery_id = e1.winery_id
                JOIN Wine w ON e1.wine_id = w.wine_id
                JOIN OF_VARIETY e2 ON w.wine_id = e2.wine_id
                JOIN Variety v ON e2.variety_id = v.variety_id
                WHERE wy.winery_id = {wyid}
            """
            t0 = time.perf_counter()
            tbl = con.sql(q).to_arrow_table()
            t1 = time.perf_counter()
        if i >= NUM_WARMUP:
            g2_ms.append((t1 - t0) * 1000.0)
        g2_rows.append(table_to_canonical_rows(tbl, sort_rows=True))

    # --- G3 Step A: Untruncated parity check BEFORE timing limited G3 ---
    g3_untruncated_rows: list[list[list[Any]]] = []
    for wyid in g3_wineries:
        if mode == "lance_csr":
            q_full = (
                f"MATCH (wy1:Winery)<-[:PRODUCED_BY]-(w1:Wine)-[:OF_VARIETY]->(v:Variety)"
                f"<-[:OF_VARIETY]-(w2:Wine)-[:PRODUCED_BY]->(wy2:Winery) "
                f"WHERE wy1.winery_id = {wyid} AND wy2.winery_id <> wy1.winery_id "
                f"RETURN wy2.winery_name, COUNT(DISTINCT w2.wine_id) AS shared_wines "
                f"ORDER BY shared_wines DESC, wy2.winery_name ASC"
            )
            tbl_full = csr_eng.execute(q_full)
        else:
            q_full = f"""
                SELECT wy2.winery_name, COUNT(DISTINCT w2.wine_id) AS shared_wines
                FROM Winery wy1
                JOIN PRODUCED_BY e1 ON wy1.winery_id = e1.winery_id
                JOIN Wine w1 ON e1.wine_id = w1.wine_id
                JOIN OF_VARIETY e2 ON w1.wine_id = e2.wine_id
                JOIN Variety v ON e2.variety_id = v.variety_id
                JOIN OF_VARIETY e3 ON v.variety_id = e3.variety_id
                JOIN Wine w2 ON e3.wine_id = w2.wine_id
                JOIN PRODUCED_BY e4 ON w2.wine_id = e4.wine_id
                JOIN Winery wy2 ON e4.winery_id = wy2.winery_id
                WHERE wy1.winery_id = {wyid} AND wy2.winery_id <> wy1.winery_id
                GROUP BY wy2.winery_name
                ORDER BY shared_wines DESC, wy2.winery_name ASC
            """
            tbl_full = con.sql(q_full).to_arrow_table()
        g3_untruncated_rows.append(table_to_canonical_rows(tbl_full, sort_rows=False))

    # --- G3 Step B: Timed deterministic LIMIT 20 query ---
    g3_ms: list[float] = []
    g3_limited_rows: list[list[list[Any]]] = []
    for i, wyid in enumerate(g3_wineries):
        if mode == "lance_csr":
            q = (
                f"MATCH (wy1:Winery)<-[:PRODUCED_BY]-(w1:Wine)-[:OF_VARIETY]->(v:Variety)"
                f"<-[:OF_VARIETY]-(w2:Wine)-[:PRODUCED_BY]->(wy2:Winery) "
                f"WHERE wy1.winery_id = {wyid} AND wy2.winery_id <> wy1.winery_id "
                f"RETURN wy2.winery_name, COUNT(DISTINCT w2.wine_id) AS shared_wines "
                f"ORDER BY shared_wines DESC, wy2.winery_name ASC LIMIT 20"
            )
            t0 = time.perf_counter()
            tbl = csr_eng.execute(q)
            t1 = time.perf_counter()
        else:
            q = f"""
                SELECT wy2.winery_name, COUNT(DISTINCT w2.wine_id) AS shared_wines
                FROM Winery wy1
                JOIN PRODUCED_BY e1 ON wy1.winery_id = e1.winery_id
                JOIN Wine w1 ON e1.wine_id = w1.wine_id
                JOIN OF_VARIETY e2 ON w1.wine_id = e2.wine_id
                JOIN Variety v ON e2.variety_id = v.variety_id
                JOIN OF_VARIETY e3 ON v.variety_id = e3.variety_id
                JOIN Wine w2 ON e3.wine_id = w2.wine_id
                JOIN PRODUCED_BY e4 ON w2.wine_id = e4.wine_id
                JOIN Winery wy2 ON e4.winery_id = wy2.winery_id
                WHERE wy1.winery_id = {wyid} AND wy2.winery_id <> wy1.winery_id
                GROUP BY wy2.winery_name
                ORDER BY shared_wines DESC, wy2.winery_name ASC
                LIMIT 20
            """
            t0 = time.perf_counter()
            tbl = con.sql(q).to_arrow_table()
            t1 = time.perf_counter()
        if i >= NUM_WARMUP:
            g3_ms.append((t1 - t0) * 1000.0)
        g3_limited_rows.append(table_to_canonical_rows(tbl, sort_rows=False))

    if con is not None:
        con.close()

    payload = {
        "mode": mode,
        "init_or_load_ms": round(init_ms, 3),
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "csr_stats": csr_stats,
        "timings": {
            "G1_2hop_sibling_wines": summarize_ms(g1_ms),
            "G2_2hop_winery_varieties": summarize_ms(g2_ms),
            "G3_4hop_covarietal_wineries": summarize_ms(g3_ms),
        },
        "raw_ms": {
            "G1_2hop_sibling_wines": [round(x, 3) for x in g1_ms],
            "G2_2hop_winery_varieties": [round(x, 3) for x in g2_ms],
            "G3_4hop_covarietal_wineries": [round(x, 3) for x in g3_ms],
        },
        "rows": {
            "G1": g1_rows,
            "G2": g2_rows,
            "G3_untruncated": g3_untruncated_rows,
            "G3_limited": g3_limited_rows,
        },
    }
    with open(out_path, "w") as f:
        json.dump(payload, f)


def main() -> None:
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        run_worker(sys.argv[2], sys.argv[3], sys.argv[4])
        return

    print("=== Experiment 2: G1-G3 Materialized DuckDB vs. Parquet Views vs. lance-csr v0.19.2 ===")

    # 1. Persist v0.19.2 CSR once so the isolated lance_csr worker measures clean persisted load
    cfg = build_graph_config()
    ns = lance_csr.DirNamespace(str(LANCE_NS_DIR))
    t0 = time.perf_counter()
    eng_build = lance_csr.CypherEngine(cfg, ns, use_csr=True, persist_csr=True)
    csr_build_persist_ms = (time.perf_counter() - t0) * 1000.0
    csr_build_stats = eng_build.csr_stats()
    del eng_build
    print(
        f"Persisted lance-csr v0.19.2 CSR in {csr_build_persist_ms:.2f} ms | stats={csr_build_stats}"
    )

    seed_wines, seed_wineries = get_published_seeds()
    tmp_dir = RESULTS_DIR / "_graph_worker_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    seeds_file = tmp_dir / "seeds.json"
    seeds_file.write_text(json.dumps({"seed_wines": seed_wines, "seed_wineries": seed_wineries}))

    worker_outputs: dict[str, dict[str, Any]] = {}
    for mode in ["duckdb_views", "duckdb_mem", "lance_csr"]:
        out_file = tmp_dir / f"{mode}.json"
        subprocess.run(
            [sys.executable, __file__, "--worker", mode, str(seeds_file), str(out_file)],
            check=True,
        )
        worker_outputs[mode] = json.loads(out_file.read_text())

    # 2. Verify exact row-by-row content parity across all three engines
    parity: dict[str, dict[str, Any]] = {}
    ref = worker_outputs["duckdb_views"]["rows"]
    for qkey in ["G1", "G2", "G3_untruncated", "G3_limited"]:
        mem_eq = worker_outputs["duckdb_mem"]["rows"][qkey] == ref[qkey]
        csr_eq = worker_outputs["lance_csr"]["rows"][qkey] == ref[qkey]
        total_rows_checked = sum(len(r) for r in ref[qkey])
        parity[qkey] = {
            "duckdb_mem_exact_row_match": mem_eq,
            "lance_csr_exact_row_match": csr_eq,
            "seeds_checked": len(ref[qkey]),
            "total_rows_compared": total_rows_checked,
        }

    # Clean up temporary worker payloads
    for p in tmp_dir.iterdir():
        p.unlink()
    tmp_dir.rmdir()

    summary = {
        "host": get_host_info(),
        "meta": {
            "g1_g2_measured_seeds": NUM_SEEDS,
            "g3_measured_seeds": G3_SEEDS,
            "warmup_seeds": NUM_WARMUP,
            "output_materialization": "pyarrow.Table (identical across all 3 engines)",
            "duckdb_materialized_columns": {
                "Wine": ["wine_id", "title"],
                "Winery": ["winery_id", "winery_name"],
                "Variety": ["variety_id", "variety_name"],
                "PRODUCED_BY": ["wine_id", "winery_id"],
                "OF_VARIETY": ["wine_id", "variety_id"],
            },
            "g3_tie_breaker": "ORDER BY shared_wines DESC, wy2.winery_name ASC LIMIT 20",
            "cache_state": "warm OS page cache; isolated subprocess per engine for clean RSS & load time",
        },
        "setup_and_memory": {
            "duckdb_views": {
                "view_setup_ms": worker_outputs["duckdb_views"]["init_or_load_ms"],
                "peak_rss_mb": worker_outputs["duckdb_views"]["peak_rss_mb"],
            },
            "duckdb_in_memory_tables": {
                "load_tables_ms": worker_outputs["duckdb_mem"]["init_or_load_ms"],
                "peak_rss_mb": worker_outputs["duckdb_mem"]["peak_rss_mb"],
            },
            "lance_csr": {
                "csr_build_and_persist_ms": round(csr_build_persist_ms, 3),
                "csr_load_init_ms": worker_outputs["lance_csr"]["init_or_load_ms"],
                "peak_rss_mb": worker_outputs["lance_csr"]["peak_rss_mb"],
                "csr_load_stats": worker_outputs["lance_csr"]["csr_stats"],
            },
        },
        "row_parity": parity,
        "queries": {},
    }

    for qname in [
        "G1_2hop_sibling_wines",
        "G2_2hop_winery_varieties",
        "G3_4hop_covarietal_wineries",
    ]:
        v_t = worker_outputs["duckdb_views"]["timings"][qname]
        m_t = worker_outputs["duckdb_mem"]["timings"][qname]
        c_t = worker_outputs["lance_csr"]["timings"][qname]
        summary["queries"][qname] = {
            "duckdb_parquet_views": v_t,
            "duckdb_in_memory": m_t,
            "lance_csr": c_t,
            "lance_csr_vs_views_p50": round(v_t["p50_ms"] / max(c_t["p50_ms"], 1e-6), 2),
            "lance_csr_vs_in_memory_p50": round(m_t["p50_ms"] / max(c_t["p50_ms"], 1e-6), 2),
        }

    out_path = RESULTS_DIR / "07_graph_materialized.json"
    save_json(out_path, summary)

    print("\n--- Setup / Load Time & Peak RSS (Isolated Subprocesses) ---")
    sm = summary["setup_and_memory"]
    print(
        f"  DuckDB Parquet views  : setup={sm['duckdb_views']['view_setup_ms']:7.2f} ms | peak RSS={sm['duckdb_views']['peak_rss_mb']:6.1f} MiB"
    )
    print(
        f"  DuckDB in-mem tables  : load ={sm['duckdb_in_memory_tables']['load_tables_ms']:7.2f} ms | peak RSS={sm['duckdb_in_memory_tables']['peak_rss_mb']:6.1f} MiB"
    )
    print(
        f"  lance-csr v0.19.2     : build={sm['lance_csr']['csr_build_and_persist_ms']:7.2f} ms | "
        f"load={sm['lance_csr']['csr_load_init_ms']:6.2f} ms | peak RSS={sm['lance_csr']['peak_rss_mb']:6.1f} MiB"
    )

    print("\n--- Exact Row-by-Row Parity ---")
    for qk, pv in parity.items():
        print(
            f"  {qk:15s} ({pv['seeds_checked']} seeds, {pv['total_rows_compared']:,} rows): "
            f"mem==views: {pv['duckdb_mem_exact_row_match']} | csr==views: {pv['lance_csr_exact_row_match']}"
        )

    print("\n--- Warm Query Latency (p50 / p95 ms, Arrow Table output) ---")
    for qname, entry in summary["queries"].items():
        print(
            f"  {qname:28s} | views={entry['duckdb_parquet_views']['p50_ms']:6.2f}/{entry['duckdb_parquet_views']['p95_ms']:6.2f} | "
            f"in-mem={entry['duckdb_in_memory']['p50_ms']:6.2f}/{entry['duckdb_in_memory']['p95_ms']:6.2f} | "
            f"lance-csr={entry['lance_csr']['p50_ms']:6.2f}/{entry['lance_csr']['p95_ms']:6.2f} | "
            f"vs views={entry['lance_csr_vs_views_p50']:.2f}x | vs in-mem={entry['lance_csr_vs_in_memory_p50']:.2f}x"
        )
    print(f"\nSaved Experiment 2 results to {out_path}")


if __name__ == "__main__":
    main()
