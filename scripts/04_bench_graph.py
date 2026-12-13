"""Benchmark C: Multi-Hop Graph Traversal — lance-csr vs. DuckDB + Parquet SQL Joins.

Uses the exact same Wine.lance table (plus normalized Winery/Variety/Taster & edge tables)
for lance-csr, compared against equivalent multi-hop SQL joins in DuckDB over Parquet.
"""

from __future__ import annotations

import statistics
import time
from typing import Any

import lance_csr
import polars as pl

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


def main() -> None:
    print("=== Benchmark C: Multi-Hop Graph Traversal (lance-csr vs DuckDB + Parquet Joins) ===")

    # Load graph config and persisted CSR engine over the shared Lance namespace
    graph_cfg = build_graph_config()
    ns = lance_csr.DirNamespace(str(LANCE_NS_DIR))
    t0 = time.perf_counter()
    csr_eng = lance_csr.CypherEngine(graph_cfg, ns, use_csr=True, persist_csr="load")
    csr_load_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"Loaded persisted lance-csr engine in {csr_load_ms:.2f} ms | stats={csr_eng.csr_stats()}"
    )

    # DuckDB connection over Parquet tables (registering views over read_parquet for clean SQL)
    con = connect_duckdb(load_lance=False)
    con.execute(f"CREATE VIEW Wine AS SELECT * FROM read_parquet('{PARQUET_DEFAULT_PATH}')")
    for tbl_name in ["Winery", "Variety", "Taster", "PRODUCED_BY", "OF_VARIETY", "TASTED_BY"]:
        pq_file = PARQUET_DIR / f"{tbl_name}.parquet"
        con.execute(f"CREATE VIEW {tbl_name} AS SELECT * FROM read_parquet('{pq_file}')")

    # Select deterministic seed IDs with guaranteed non-trivial neighborhoods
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

    results: dict[str, Any] = {
        "meta": {
            "num_seeds": NUM_SEEDS,
            "num_warmup": NUM_WARMUP,
            "csr_load_ms": round(csr_load_ms, 3),
        },
        "queries": {},
    }

    # --- G1: 2-Hop Sibling Wines from Same Winery ---
    # (w1:Wine)-[:PRODUCED_BY]->(wy:Winery)<-[:PRODUCED_BY]-(w2:Wine)
    g1_csr_ms: list[float] = []
    g1_ddb_ms: list[float] = []
    g1_counts_match = True
    for i, wid in enumerate(seed_wines):
        cypher = (
            f"MATCH (w1:Wine)-[:PRODUCED_BY]->(wy:Winery)<-[:PRODUCED_BY]-(w2:Wine) "
            f"WHERE w1.wine_id = {wid} "
            f"RETURN w2.wine_id, w2.title, wy.winery_name"
        )
        sql = f"""
            SELECT w2.wine_id, w2.title, wy.winery_name
            FROM Wine w1
            JOIN PRODUCED_BY e1 ON w1.wine_id = e1.wine_id
            JOIN Winery wy ON e1.winery_id = wy.winery_id
            JOIN PRODUCED_BY e2 ON wy.winery_id = e2.winery_id
            JOIN Wine w2 ON e2.wine_id = w2.wine_id
            WHERE w1.wine_id = {wid} AND w2.wine_id <> w1.wine_id
        """
        t0 = time.perf_counter()
        r_csr = csr_eng.execute(cypher)
        t1 = time.perf_counter()
        r_ddb = con.execute(sql).fetchall()
        t2 = time.perf_counter()
        if i >= NUM_WARMUP:
            g1_csr_ms.append((t1 - t0) * 1000.0)
            g1_ddb_ms.append((t2 - t1) * 1000.0)
        if r_csr.num_rows != len(r_ddb):
            g1_counts_match = False

    results["queries"]["G1_2hop_sibling_wines"] = {
        "lance_csr": summarize_ms(g1_csr_ms),
        "duckdb_parquet_join": summarize_ms(g1_ddb_ms),
        "speedup_p50": round(
            statistics.median(g1_ddb_ms) / max(statistics.median(g1_csr_ms), 1e-6), 2
        ),
        "row_counts_exact_match": g1_counts_match,
    }

    # --- G2: 2-Hop Winery -> Wine -> Variety (what varieties does a winery produce?) ---
    g2_csr_ms: list[float] = []
    g2_ddb_ms: list[float] = []
    g2_counts_match = True
    for i, wyid in enumerate(seed_wineries):
        cypher = (
            f"MATCH (wy:Winery)<-[:PRODUCED_BY]-(w:Wine)-[:OF_VARIETY]->(v:Variety) "
            f"WHERE wy.winery_id = {wyid} "
            f"RETURN DISTINCT v.variety_id, v.variety_name"
        )
        sql = f"""
            SELECT DISTINCT v.variety_id, v.variety_name
            FROM Winery wy
            JOIN PRODUCED_BY e1 ON wy.winery_id = e1.winery_id
            JOIN Wine w ON e1.wine_id = w.wine_id
            JOIN OF_VARIETY e2 ON w.wine_id = e2.wine_id
            JOIN Variety v ON e2.variety_id = v.variety_id
            WHERE wy.winery_id = {wyid}
        """
        t0 = time.perf_counter()
        r_csr = csr_eng.execute(cypher)
        t1 = time.perf_counter()
        r_ddb = con.execute(sql).fetchall()
        t2 = time.perf_counter()
        if i >= NUM_WARMUP:
            g2_csr_ms.append((t1 - t0) * 1000.0)
            g2_ddb_ms.append((t2 - t1) * 1000.0)
        if r_csr.num_rows != len(r_ddb):
            g2_counts_match = False

    results["queries"]["G2_2hop_winery_varieties"] = {
        "lance_csr": summarize_ms(g2_csr_ms),
        "duckdb_parquet_join": summarize_ms(g2_ddb_ms),
        "speedup_p50": round(
            statistics.median(g2_ddb_ms) / max(statistics.median(g2_csr_ms), 1e-6), 2
        ),
        "row_counts_exact_match": g2_counts_match,
    }

    # --- G3: 4-Hop Co-Varietal Wineries (Winery -> Wine -> Variety <- Wine -> Peer Winery, limited) ---
    g3_csr_ms: list[float] = []
    g3_ddb_ms: list[float] = []
    g3_counts_match = True
    for i, wyid in enumerate(seed_wineries[: NUM_WARMUP + 15]):
        cypher = (
            f"MATCH (wy1:Winery)<-[:PRODUCED_BY]-(w1:Wine)-[:OF_VARIETY]->(v:Variety)"
            f"<-[:OF_VARIETY]-(w2:Wine)-[:PRODUCED_BY]->(wy2:Winery) "
            f"WHERE wy1.winery_id = {wyid} AND wy2.winery_id <> wy1.winery_id "
            f"RETURN wy2.winery_name, COUNT(DISTINCT w2.wine_id) AS shared_wines "
            f"ORDER BY shared_wines DESC LIMIT 20"
        )
        sql = f"""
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
            ORDER BY shared_wines DESC
            LIMIT 20
        """
        t0 = time.perf_counter()
        r_csr = csr_eng.execute(cypher)
        t1 = time.perf_counter()
        r_ddb = con.execute(sql).fetchall()
        t2 = time.perf_counter()
        if i >= NUM_WARMUP:
            g3_csr_ms.append((t1 - t0) * 1000.0)
            g3_ddb_ms.append((t2 - t1) * 1000.0)
        if r_csr.num_rows != len(r_ddb):
            g3_counts_match = False

    results["queries"]["G3_4hop_covarietal_wineries"] = {
        "lance_csr": summarize_ms(g3_csr_ms),
        "duckdb_parquet_join": summarize_ms(g3_ddb_ms),
        "speedup_p50": round(
            statistics.median(g3_ddb_ms) / max(statistics.median(g3_csr_ms), 1e-6), 2
        ),
        "row_counts_exact_match": g3_counts_match,
    }

    con.close()

    for qname, entry in results["queries"].items():
        print(
            f"  {qname:28s} | lance-csr={entry['lance_csr']['p50_ms']:7.2f} ms | "
            f"DuckDB+Parquet={entry['duckdb_parquet_join']['p50_ms']:7.2f} ms | "
            f"speedup={entry['speedup_p50']:.2f}x"
        )

    out_path = RESULTS_DIR / "04_graph_traversal.json"
    save_json(out_path, results)
    print(f"\nSaved Benchmark C results to {out_path}")


if __name__ == "__main__":
    main()
