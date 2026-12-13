"""Analytical SQL footnote check: Native Lance DataFusion (`ds.sql`) vs. DuckDB + Lance vs. DuckDB + Parquet.

Runs the exact same Q1-Q4 analytical SQL queries from `03_bench_duckdb_suite.py` using matched
Arrow materialization (`pa.Table.from_batches(ds.sql(...).build().to_batch_records())` vs.
`con.sql(...).to_arrow_table()`), isolating the overhead of DuckDB's external Lance extension bridge
from Lance's own embedded Rust DataFusion engine.
"""

from __future__ import annotations

import time
from typing import Any

import lance
import pyarrow as pa

from lance_vs_parquet_hdc.config import (
    LANCE_WINES_PATH,
    PARQUET_DEFAULT_PATH,
    PARQUET_TUNED_PATH,
    RESULTS_DIR,
    connect_duckdb,
    save_json,
    summarize_ms,
)

NUM_RUNS = 15
NUM_WARMUP = 3

QUERIES = {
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


def main() -> None:
    ds = lance.dataset(LANCE_WINES_PATH)
    con = connect_duckdb(load_lance=True)

    duckdb_sources = {
        "duckdb_lance": f"'{LANCE_WINES_PATH}'",
        "duckdb_parquet_default": f"read_parquet('{PARQUET_DEFAULT_PATH}')",
        "duckdb_parquet_tuned": f"read_parquet('{PARQUET_TUNED_PATH}')",
    }

    results: dict[str, Any] = {
        "meta": {
            "num_runs": NUM_RUNS,
            "num_warmup": NUM_WARMUP,
            "materialization": "pyarrow.Table",
            "lance_version": lance.__version__,
        },
        "queries": {},
    }

    print("=== Analytical SQL (Q1-Q4): Native Lance DataFusion vs. DuckDB (Arrow output) ===")
    for qname, sql_tmpl in QUERIES.items():
        entry: dict[str, Any] = {}
        row_counts: dict[str, int] = {}

        # 1. Native Lance DataFusion SQL (ds.sql)
        sql_df = sql_tmpl.format(src="dataset")
        df_times: list[float] = []
        n_df = 0
        for i in range(NUM_WARMUP + NUM_RUNS):
            t0 = time.perf_counter()
            tbl = pa.Table.from_batches(ds.sql(sql_df).build().to_batch_records())
            t1 = time.perf_counter()
            n_df = tbl.num_rows
            if i >= NUM_WARMUP:
                df_times.append((t1 - t0) * 1000.0)
        entry["lance_datafusion"] = summarize_ms(df_times)
        row_counts["lance_datafusion"] = n_df

        # 2. DuckDB over Lance, Parquet Default, Parquet Tuned (matched Arrow output)
        for sname, src_expr in duckdb_sources.items():
            sql = sql_tmpl.format(src=src_expr)
            times: list[float] = []
            n_res = 0
            for i in range(NUM_WARMUP + NUM_RUNS):
                t0 = time.perf_counter()
                tbl = con.sql(sql).to_arrow_table()
                t1 = time.perf_counter()
                n_res = tbl.num_rows
                if i >= NUM_WARMUP:
                    times.append((t1 - t0) * 1000.0)
            entry[sname] = summarize_ms(times)
            row_counts[sname] = n_res

        assert len(set(row_counts.values())) == 1, f"Row count mismatch for {qname}: {row_counts}"
        entry["result_rows"] = n_df
        results["queries"][qname] = entry

        print(
            f"  {qname:22s} | Lance DF={entry['lance_datafusion']['p50_ms']:5.2f} ms | "
            f"DDB+Lance={entry['duckdb_lance']['p50_ms']:5.2f} ms | "
            f"DDB+Default Parquet={entry['duckdb_parquet_default']['p50_ms']:5.2f} ms | "
            f"DDB+Tuned Parquet={entry['duckdb_parquet_tuned']['p50_ms']:5.2f} ms"
        )

    con.close()
    out_path = RESULTS_DIR / "03b_lance_datafusion_sql.json"
    save_json(out_path, results)
    print(f"\nSaved DataFusion SQL comparison to {out_path}")


if __name__ == "__main__":
    main()
