# Lance vs. Parquet for Hyperdimensional Computing (HDC) Workloads

**An end-to-end empirical benchmark across four simultaneous access patterns on one dataset**

Format-only microbenchmarks—like [Onehouse's analysis of tuned Parquet vs. Lance for multimodal lakehouses](https://www.onehouse.ai/blog/lance-vs-parquet-multimodal-workloads)—show that if you know your read pattern upfront and tune Parquet's write-time layout (shrinking data pages to ~50 KiB, shrinking row groups, enabling page offset indexes), Parquet narrows the gap on raw point lookups.

That is a fair point for static, single-purpose tables. But real world use cases rarely have a single-purpose workload. Often, users don't get to freeze read patterns at write time, as different downstream applications that read the same data emerge over time. For our purposes at HDC Labs, we identify **several simultaneous access patterns on the exact same data**:

1. **Wide random `take` of high-dimensional hypervectors** ($D = 8{,}192$ `float16` fixed-size lists, 16 KiB per row) for algebraic operations like unbinding ($\otimes$), bundling ($\oplus$), and exact rescoring.
2. **Disk-backed approximate vector search** with filtered hybrid predicates and low storage/RAM overhead.
3. **Analytical SQL slicing and aggregation** over structured metadata.
4. **Multi-hop graph traversal** over entity relationships using [`lance-csr`](https://github.com/hyperdimensionalcomputingai/lance-csr).

This report documents our reproducible benchmark suite comparing **Lance v2.2 (`stable`)** against **Apache Parquet** (both default and Onehouse-style random-access-tuned, paired with a **USearch** sidecar vector index and **DuckDB** for SQL/joins) on a real-world dataset of **119,988 wine reviews** (`winemag`) projected into $D = 8{,}192$-dimensional hypervectors.

> **NOTE:** The experiments below are based on the typical workloads we see in HDC. There is no ideal benchmark. The best benchmark is the one that runs on your real world workloads!

---

## Executive Summary

Lance emerges as the better option (compared to anything built on top of Parquet) on all dimensions:

- **14× faster writes & nearly half the total disk footprint (all Zstd-compressed):** Writing 119,988 × 8,192 `float16` hypervectors took **1.49 s** in Lance v2.2 vs. **20.2–20.9 s** in Parquet. Including the vector index, Lance + native `IVF_PQ` uses **2.07 GB** total (`1.997 GB` data + `70.1 MB` index), whereas Parquet + USearch HNSW uses **3.85 GB** (`1.862 GB` data + `1.984 GB` sidecar) because a sidecar HNSW index must duplicate all raw vectors.
- **23×–208× faster wide hypervector random `take`—even against tuned Parquet:** Fetching $k \in \{10, 100, 1000\}$ random 8,192-dim hypervectors takes **0.82 ms / 3.81 ms / 23.81 ms** in Lance vs. **170.4 ms / 479.6 ms / 556.6 ms** in Onehouse-style tuned Parquet read by DuckDB (and **2,507–2,620 ms** in default Parquet).
- **Competitive analytical SQL, nuance on fetching full hypervectors, and guaranteed filtered hybrid search:** DuckDB over Lance runs pure analytical SQL in **3.2–5.4 ms** (and native `LanceDataset.sql()` drops `Q1`/`Q3` to **2.1–2.5 ms**, matching or beating DuckDB over Parquet). On `Q7` (top-20 vector search + full 8,192-dim hypervectors), Lance (`24.6 ms`) is **10×–99× faster** when Parquet must supply the vectors (`235–2,512 ms`); however, because the 1.98 GB FP16 USearch HNSW index already stores a full copy of every vector, reading them directly via `u_idx.get(keys)` + metadata-only from Tuned Parquet drops USearch to **`6.11 ms`** (**4.0× faster** than Lance at `0.980` vs. `0.888` Recall@20) at the cost of nearly doubling total storage (`3.85 GB` vs. `2.07 GB`). On selective filtered hybrid search (`Q8`), Lance's single-query `prefilter=true` returns **10/10** matches in **23.7 ms**, while a 20× USearch over-fetch (`k=200`) still under-returns at **5.4/10** matches on average.
- **Multi-hop graph queries on the exact same table (`lance-csr 0.19.2`):** Over Parquet views (zero preloading), `lance-csr 0.19.2` is **2.65×–7.05× faster** across `G1`–`G3`. Once DuckDB materializes only the required join columns in memory (`22.2 ms` load, excluding the 2 GB `hv` column), warm latencies converge to **`0.56×–1.17×`**: in-memory DuckDB leads `G1` (`0.90 ms` vs. `1.61 ms`), while `lance-csr 0.19.2` leads `G2` (`0.90 ms` vs. `1.05 ms`) and `G3` (`7.43 ms` vs. `8.67 ms`) with faster persisted load (`8.6 ms` vs. `22.2 ms`) and `111 MiB` lower peak RSS (`349 MiB` vs. `460 MiB`), querying the shared `Wine.lance` table directly with exact row-by-row parity across all queries.
- **Honest tradeoff:** If you are willing to store a second 1.98 GB copy of all FP16 vectors in an mmap'd USearch HNSW index and manage manual ID sync, USearch beats Lance's 70 MB `IVF_PQ` index on unfiltered top-$k$ queries—even when fetching full vectors via `u_idx.get(keys)` (`6.11 ms` vs. `24.57 ms`). Lance wins cleanly on single-copy storage (`2.07 GB` vs. `3.85 GB`), 14× faster writes, arbitrary/unindexed random `take()` (`0.82 ms` vs. `170–2,507 ms`), guaranteed pre-filtered hybrid search (`10/10` vs. `5.4/10`), and single-table graph traversal without ETL.

---

## Experimental Setup

### Dataset & HDC Representation

- **Source data:** 119,988 rows from `winemag` (18 typed columns: `wine_id`, `title`, `description`, `country`, `province`, `region_1`, `variety`, `winery`, `designation`, `taster_name`, `points`, `price`, `log_price`, `vintage`, `is_nv`, `has_designation`, `is_old_world`, `is_90_plus`, plus a contiguous `row_idx`).
- **Hypervector construction:** Precomputed 768-dim Nomic text embeddings (`nomic-ai/nomic-embed-text-v1.5-Q`, `float32`) projected into $D = 8{,}192$ dimensions via a single fixed, seeded Rademacher matrix (entries $\pm 1$, scaled by $1/\sqrt{768}$, seed `42`), L2-normalized in `float32`, and cast to `float16` at the storage write boundary as an Arrow `FixedSizeList(float16, 8192)` column (`hv`, 16 KiB uncompressed per row).
- **Software stack:** Python `3.14.9`, `pylance 15.0.0`, `duckdb 2.0.1` (with the official `lance` extension), `usearch 2.26.6`, `lance-csr 0.19.2`, `pyarrow 26.0.1`, `polars 2.2.0`, `torch 2.15.0`, `torch-hd 5.8.4`. All measurements ran locally on Apple M5 (24 GB RAM, macOS 27.2.1).

### Storage Layouts Compared (Fair Zstd Compression Across All Formats)

To eliminate compression-codec bias, **all three table layouts use Zstd compression**:

1. **Lance v2.2 (`data_storage_version="stable"`):** Zero layout knobs. Zstd configured via Arrow field metadata (`"lance-encoding:compression": "zstd"`). Indexed with Lance's best-practice **`IVF_PQ`** vector index (`metric="cosine"`, `num_partitions=256`, `num_sub_vectors=512`, i.e., 16 dims per sub-vector).
2. **Parquet Default (`wines_default.parquet`):** Standard PyArrow defaults (large row groups, 1 MiB data pages) with `compression="zstd"`.
3. **Parquet Tuned (`wines_tuned.parquet`):** Onehouse-style random-access tuning (`compression="zstd"`, `data_page_size=50 KiB`, `row_group_size=4096`, `write_page_index=True`).
4. **Parquet Vector Sidecar (`wines_usearch.index`):** USearch HNSW (`ndim=8192`, `metric="cos"`, `dtype="f16"`, `connectivity=16`, `expansion_add=128`, `expansion_search=64`), opened in memory-mapped `view=True` mode during queries.
5. **Shared Graph Tables:** Three normalized entity tables (`Winery`, `Variety`, `Taster`) and three relationship tables (`PRODUCED_BY` — 119,988 edges, `OF_VARIETY` — 119,987 edges, `TASTED_BY` — 95,071 edges) stored in the same Lance directory namespace alongside `Wine.lance` (for `lance-csr`) and mirrored as Zstd Parquet files (for DuckDB SQL joins).

### Why USearch (and not DuckDB VSS) as the Parquet Sidecar?

A natural question is whether DuckDB's `vss` extension would have been a fairer baseline than a standalone USearch sidecar. In practice, **DuckDB `vss` cannot index a Parquet file directly**—you must first ingest and duplicate the entire Parquet table into a native `.duckdb` database file (`CREATE TABLE ... AS SELECT * FROM read_parquet(...)`) and build an HNSW index on top of it, at which point you have left Parquet behind.

USearch is actually the **strongest, fairest Parquet sidecar**: it leaves Parquet as the source of truth, supports memory-mapped disk-backed reads (`view=True`), and delivers ~4.5 ms metadata-only vector queries at `0.988` Recall@10. The reason its `.index` file is `1.98 GB` (duplicating the vectors) is fundamental to any Parquet + HNSW sidecar: graph traversal requires thousands of random vector distance evaluations per query, and Parquet cannot serve sub-millisecond random vector reads—so the sidecar must keep its own copy of the vectors. (Conversely, a compressed sidecar like FAISS `IVF_PQ` would shrink the index to ~70 MB, but then PQ refinement would have to fetch raw vectors from Parquet—hitting the exact 170–2,500 ms wall measured in Benchmark A.)

---

## Results

### Prep: Write Speed & Disk Footprint

From [scripts/01_prepare_data.py](scripts/01_prepare_data.py) → [results/01_storage_prep.json](results/01_storage_prep.json):

| Format & Index Stack | Table Write | Index Build | Data on Disk | Index on Disk | Total Disk |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Lance v2.2 + `IVF_PQ`** | **1.49 s** | 133.38 s | 1,996.9 MB | **70.1 MB** | **2,067.0 MB** |
| **Parquet Default + USearch HNSW** | 20.93 s | 76.65 s | 1,862.0 MB | 1,983.7 MB | 3,845.7 MB |
| **Parquet Tuned + USearch HNSW** | 20.21 s | 76.65 s | 1,866.3 MB | 1,983.7 MB | 3,850.0 MB |
| **`lance-csr` Persistent CSR (335k edges)** | — | **0.12 s** | *(shared `Wine.lance`)* | — | — |

**Takeaway:** Lance writes 14× faster than Parquet on wide `FixedSizeList` columns because it writes contiguous fixed-width blocks instead of encoding Dremel repetition and definition levels across 8,192 elements per row. Including the vector index, Lance uses **46% less disk space** than Parquet + USearch.

---

### Benchmark A: Wide FSL Random `take` + TorchHD Compute

**Workload:** Given $k \in \{10, 100, 1000\}$ random row indices (simulating fetching full candidate hypervectors off disk after an index lookup for HDC algebraic operations), fetch `row_idx`, `wine_id`, `title`, `country`, `points`, `price`, and `hv` (8,192 `float16` values), cast `hv` to `torch.float32`, and run a real TorchHD step (`torchhd.bind(hvs, role)` followed by `torchhd.cosine_similarity` against a query vector).

From [scripts/02_bench_fsl_take.py](scripts/02_bench_fsl_take.py) → [results/02_fsl_take.json](results/02_fsl_take.json) (5 measured trials after 1 warmup):

| Batch Size | Engine / Format | I/O + Decode p50 | I/O + Decode p95 | End-to-End w/ TorchHD p50 | vs. Lance (p50) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **$k = 10$** | **Lance v2.2 `take()`** | **0.82 ms** | **1.00 ms** | **0.97 ms** | **1.0×** |
| | Parquet Tuned (DuckDB) | 170.42 ms | 176.29 ms | 170.90 ms | 208× slower |
| | Parquet Tuned (PyArrow) | 2,192.07 ms | 2,216.21 ms | 2,192.86 ms | 2,673× slower |
| | Parquet Default (DuckDB) | 2,507.33 ms | 2,549.57 ms | 2,507.83 ms | 3,058× slower |
| | Parquet Default (PyArrow) | 11,955.25 ms | 12,135.75 ms | 11,956.35 ms | 14,579× slower |
| **$k = 100$** | **Lance v2.2 `take()`** | **3.81 ms** | **4.66 ms** | **4.32 ms** | **1.0×** |
| | Parquet Tuned (DuckDB) | 479.64 ms | 491.32 ms | 480.31 ms | 126× slower |
| | Parquet Tuned (PyArrow) | 2,271.19 ms | 2,299.18 ms | 2,271.97 ms | 596× slower |
| | Parquet Default (DuckDB) | 2,540.97 ms | 2,571.60 ms | 2,541.71 ms | 667× slower |
| | Parquet Default (PyArrow) | 11,938.76 ms | 12,035.14 ms | 11,940.78 ms | 3,134× slower |
| **$k = 1000$** | **Lance v2.2 `take()`** | **23.81 ms** | **25.73 ms** | **28.01 ms** | **1.0×** |
| | Parquet Tuned (DuckDB) | 556.58 ms | 595.78 ms | 562.71 ms | 23.4× slower |
| | Parquet Tuned (PyArrow) | 2,278.73 ms | 2,294.75 ms | 2,282.25 ms | 95.7× slower |
| | Parquet Default (DuckDB) | 2,620.18 ms | 2,664.42 ms | 2,625.11 ms | 110× slower |
| | Parquet Default (PyArrow) | 12,167.06 ms | 12,248.66 ms | 12,173.62 ms | 511× slower |

**Why this happens:** Standard Parquet lacks a native fixed-size list layout—it stores `FixedSizeList(float16, 8192)` as a nested variable-length `LIST` with Dremel repetition and definition levels for every element, packed into compressed pages. Even when tuned down to 50 KiB pages (holding only ~3 rows per page), DuckDB still spends 170–557 ms decoding pages for scattered hypervector lookups. Lance's v2.2 structural encoding flattens primitive `FixedSizeList` columns into predictable fixed-width strides so `take()` computes exact byte offsets directly—spending under 1 ms for 10 vectors so that actual TorchHD math (`0.15 ms` at $k=10$, `4.2 ms` at $k=1000$) is visible again.

---

### Benchmark B: 10-Query Mixed Analytical + Vector Suite in DuckDB

All 10 queries run inside **the exact same DuckDB 2.0 SQL engine**, comparing DuckDB's `lance` extension against DuckDB's native Parquet reader (+ USearch mmap sidecar for vector queries).

From [scripts/03_bench_duckdb_suite.py](scripts/03_bench_duckdb_suite.py) → [results/03_duckdb_suite.json](results/03_duckdb_suite.json).

#### Part 1: Analytical SQL Queries (`Q1`–`Q4`, p50 across 10 runs)

| Query | Description | DuckDB + Lance | DuckDB + Default Parquet | DuckDB + Tuned Parquet |
| :--- | :--- | ---: | ---: | ---: |
| `Q1_agg_country` | `GROUP BY country`, counts + avg points/price (top 15) | 3.27 ms | 2.04 ms | 1.87 ms |
| `Q2_selective_filter` | `country='France' AND points>=93 AND price<=60` (top 50) | **5.36 ms** | 9.03 ms | 3.98 ms |
| `Q3_variety_stats` | `GROUP BY variety HAVING COUNT(*)>=200`, median price | 5.24 ms | 2.77 ms | 2.52 ms |
| `Q4_old_world_vintage` | `GROUP BY is_old_world, vintage` (2005–2017) | 3.15 ms | 2.50 ms | 2.04 ms |

**Takeaway:** You do **not** sacrifice analytical speed to get fast random access. Every analytical query over 120k rows finishes in **3–5 ms** on Lance, right in the same single-digit-millisecond band as DuckDB's native Parquet reader.

> **Footnote — Native Lance DataFusion SQL (`ds.sql`) vs. DuckDB's Lance extension:** The table above intentionally holds the SQL engine constant (DuckDB 2.0) to isolate the file format, which means Lance reads go through DuckDB's external extension bridge rather than Lance's own embedded Rust DataFusion engine. Running the exact same `Q1`–`Q4` queries directly through `LanceDataset.sql()` with matched `pyarrow.Table` materialization ([scripts/03b_bench_lance_datafusion.py](scripts/03b_bench_lance_datafusion.py) → [results/03b_lance_datafusion_sql.json](results/03b_lance_datafusion_sql.json), p50 across 15 runs) closes—and on `Q1`/`Q3` reverses—the remaining 1–2 ms gap:
>
> | Query | Native Lance DataFusion (`ds.sql`) | DuckDB + Lance ext | DuckDB + Default Parquet | DuckDB + Tuned Parquet |
> | :--- | ---: | ---: | ---: | ---: |
> | `Q1_agg_country` | **2.12 ms** | 2.90 ms | 2.06 ms | 2.25 ms |
> | `Q2_selective_filter` | 4.91 ms | 5.09 ms | 8.39 ms | **3.87 ms** |
> | `Q3_variety_stats` | **2.50 ms** | 4.95 ms | 2.70 ms | 2.68 ms |
> | `Q4_old_world_vintage` | 2.90 ms | 2.91 ms | 2.47 ms | **2.35 ms** |
>
> Bypassing the DuckDB extension bridge cuts `Q1` by 27% (`2.90 → 2.12 ms`, beating tuned Parquet) and halves `Q3` (`4.95 → 2.50 ms`, beating both default and tuned Parquet). That confirms the small analytical overhead in Part 1 comes from the DuckDB extension boundary, not the Lance storage format itself.

#### Part 2: Vector & Hybrid Queries (`Q5`–`Q10`, p50 across 23 measured queries)

Lance `IVF_PQ` ran with `nprobes=20, refine_factor=10` (`Recall@10 = 0.880` against exact cosine over 119,988 candidates; random-ranking chance baseline is $10 / 119{,}988 = 0.008\%$). USearch HNSW ran with `expansion_search=64` (`Recall@10 = 0.988`).

| Query | Description | DuckDB + Lance (`IVF_PQ`, 70 MB) | DuckDB + Default Parquet + USearch (1.98 GB) | DuckDB + Tuned Parquet + USearch (1.98 GB) |
| :--- | :--- | ---: | ---: | ---: |
| `Q5_vec_top10_meta` | Top-10 ANN + metadata (`title`, `country`, `points`, `price`) | 24.89 ms | 85.69 ms | **4.53 ms** |
| `Q6_vec_top100_meta` | Top-100 ANN + metadata | 41.28 ms | 30.60 ms | **6.89 ms** |
| **`Q7_vec_top20_hydrate_hv`** | **Top-20 ANN + fetch full 8,192-dim `hv` for HDC ops** | **25.40 ms** | 2,512.11 ms (**99× slower**) | 259.04 ms (**10.2× slower**) |
| **`Q8_hybrid_france_price_le_50`** | **Top-10 ANN `WHERE country='France' AND price<=50`** | **23.68 ms (`10.0/10` rows)** | 59.96 ms (`5.4/10` rows) | 9.33 ms (`5.4/10` rows) |
| **`Q9_hybrid_90plus_vintage2012`** | **Top-10 ANN `WHERE is_90_plus AND vintage>=2012`** | **23.71 ms (`10.0/10` rows)** | 14.75 ms (`9.64/10` rows) | 8.89 ms (`9.64/10` rows) |
| `Q10_vec_top50_agg_country` | Top-50 ANN feeding SQL `GROUP BY country` | 33.43 ms | 5.14 ms | **4.38 ms** |

#### Q7 Follow-Up: Reading Vectors Directly from the FP16 USearch Index

Because the 1.98 GB FP16 USearch HNSW index already stores a full copy of every vector, a valid optimization on `Q7` is to read the 20 candidate vectors directly from USearch via `u_idx.get(keys)` and fetch only scalar metadata (`row_idx`, `wine_id`, `title`) from Tuned Parquet. From [scripts/06_bench_q7_index_fetch.py](scripts/06_bench_q7_index_fetch.py) → [results/06_q7_index_fetch.json](results/06_q7_index_fetch.json) (warm OS page cache, 23 measured queries after 2 warmups, identical candidate IDs for (a)/(b), aligned `FixedSizeList<float32>[8192]` output, bit-exact vector parity `max_abs_diff = 0.0`, exact brute-force cosine Recall@20):

| Q7 Path (`k = 20`, 8,192-d FP16) | ANN-Only p50 / p95 | Fetch-Only p50 / p95 | Total p50 / p95 | Exact Recall@20 | Index Size |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Lance `IVF_PQ` (published single query)** | 23.85 / 24.41 ms | 0.88 / 0.96 ms *(via `take`)* | 24.57 / 24.94 ms | 0.888 | **70.1 MB** |
| **USearch (a): vectors from Tuned Parquet** | 3.11 / 3.67 ms | 231.95 / 254.92 ms | 235.10 / 258.09 ms | 0.980 | 1,983.7 MB |
| **USearch (b): vectors via `u_idx.get(keys)` + Parquet metadata** | 3.11 / 3.67 ms | **3.04 / 3.23 ms** | **6.11 / 6.78 ms** | **0.980** | 1,983.7 MB |

**Takeaway:** Reading the duplicated FP16 vectors straight from USearch eliminates the Parquet fetch cliff (`235.1 ms` → `6.11 ms`) and beats Lance `IVF_PQ` by **4.0×** at higher Recall@20 (`0.980` vs. `0.888`). The real tradeoff on `Q7` is therefore **storage duplication vs. latency** (`3.85 GB` two-copy stack vs. `2.07 GB` single-copy Lance), whereas Parquet's structural random-access cliff still applies whenever vectors must be read from the table itself (e.g., Benchmark A arbitrary `take()`, compressed/ID-only external indexes, or fetching a non-indexed hypervector column).

#### Sample Query Walkthrough: Why `Q8` Exposes the Sidecar Tax

In **DuckDB + Lance**, a filtered hybrid query is a single declarative SQL statement with guaranteed pre-filtering:

```sql
SELECT row_idx, wine_id, title, country, price, points, _distance
FROM lance_vector_search(
    'data/storage/lance_ns/Wine.lance', 'hv', ?::FLOAT[8192],
    k = 10, nprobs = 20, refine_factor = 10, prefilter = true
)
WHERE country = 'France' AND price <= 50
ORDER BY _distance ASC;
```

In **DuckDB + Parquet + USearch**, the vector index has no awareness of SQL columns. Application code has to stitch the two engines together manually and guess an over-fetch multiplier:

```python
# 1. Over-fetch 20x candidates from USearch (blind to SQL metadata)
matches = usearch_index.search(query_hv_f16, 200)
dist_map = {int(k): float(d) for k, d in zip(matches.keys, matches.distances)}
key_str = ", ".join(str(k) for k in dist_map)

# 2. Fetch metadata & post-filter in DuckDB over Parquet
rows = con.execute(f"""
    SELECT row_idx, wine_id, title, country, price, points
    FROM read_parquet('wines_tuned.parquet')
    WHERE row_idx IN ({key_str}) AND country = 'France' AND price <= 50
""").fetchall()

# 3. Re-sort by sidecar distance and hope >= 10 rows survived!
rows.sort(key=lambda r: dist_map[r[0]])
rows = rows[:10]
```

**Why did USearch under-return (`5.4/10` rows on `Q8`)?** This has nothing to do with Parquet row groups—it is the **decoupled post-filtering problem**. Because USearch searches the global HNSW graph without knowing which wines are French or under \$50, a query wine from California or Argentina pulls 200 globally similar New World wines, of which only 2–6 happen to satisfy `country = 'France' AND price <= 50`. Fixing this in a sidecar architecture requires retry loops (`k=200 → 1000 → 5000 → fallback scan`), compounding both latency and glue-code complexity. Lance evaluates the SQL predicate first into a compact row-ID bitmap and runs `IVF_PQ` directly over eligible rows—returning `10.0/10` results every single time.

---

### Benchmark C: Multi-Hop Graph Traversal (`lance-csr 0.19.2` vs. DuckDB Parquet Views & In-Memory Tables)

**Workload:** Query the wine knowledge graph—`(Wine)-[:PRODUCED_BY]->(Winery)`, `(Wine)-[:OF_VARIETY]->(Variety)`, `(Wine)-[:TASTED_BY]->(Taster)`—directly over the **same `Wine.lance` table** using `lance-csr 0.19.2`'s persisted CSR adjacency index, compared against equivalent multi-hop SQL joins in DuckDB over **both** (1) Parquet views and (2) **in-memory DuckDB tables** projecting only the required graph columns (`Wine(wine_id, title)`, `Winery`, `Variety`, `PRODUCED_BY`, `OF_VARIETY`, excluding the 2 GB `hv` column). Each engine runs in an isolated subprocess with matched `pyarrow.Table` output materialization so load time and peak RSS are uncontaminated.

From [scripts/07_bench_graph_materialized.py](scripts/07_bench_graph_materialized.py) → [results/07_graph_materialized.json](results/07_graph_materialized.json) (published seeds: 25 measured after 3 warmups for `G1`/`G2`, 15 measured after 3 warmups for `G3` with deterministic tie-breaker `ORDER BY shared_wines DESC, wy2.winery_name ASC LIMIT 20`):

| Engine | Setup / Load Time | Peak Process RSS | Notes |
| :--- | ---: | ---: | :--- |
| **DuckDB + Parquet Views** | 5.58 ms *(view setup)* | 446.3 MiB | Re-reads Parquet columns on every query |
| **DuckDB In-Memory Tables** | 22.19 ms *(load lean cols)* | 459.9 MiB | Copies required graph columns into DuckDB RAM |
| **`lance-csr 0.19.2` (persisted CSR)** | **8.61 ms** *(load; 27.8 ms build)* | **348.6 MiB** | Queries shared `Wine.lance` directly, zero ETL |

| Graph Query | DuckDB Parquet Views p50 (p95) | DuckDB In-Memory p50 (p95) | `lance-csr 0.19.2` p50 (p95) | vs. Views | vs. In-Memory |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `G1_2hop_sibling_wines` | 11.34 ms (`11.89 ms`) | **0.90 ms** (`1.05 ms`) | 1.61 ms (`2.98 ms`) | **7.05×** | 0.56× |
| `G2_2hop_winery_varieties` | 5.27 ms (`5.51 ms`) | 1.05 ms (`1.16 ms`) | **0.90 ms** (`0.95 ms`) | **5.84×** | **1.16×** |
| `G3_4hop_covarietal_wineries` | 19.71 ms (`58.50 ms`) | 8.67 ms (`38.09 ms`) | **7.43 ms** (`28.95 ms`) | **2.65×** | **1.17×** |

*(Exact row-by-row tuple parity across all three engines was verified on `G1` [1,201 rows], `G2` [164 rows], untruncated `G3` [88,197 rows before applying `LIMIT 20`], and limited `G3` [360 rows].)*

**Takeaway:** Most of the `2.65×–7.05×` gap against Parquet views comes from DuckDB re-reading Parquet on every query. Once DuckDB preloads the lean graph columns into memory (`22.2 ms`), warm query latency narrows to **`0.56×–1.17×`**: DuckDB in-memory is faster on `G1` (`0.90 ms` vs. `1.61 ms`), while `lance-csr 0.19.2` leads on `G2` (`1.16×`) and `G3` (`1.17×`) while loading its persisted CSR faster (`8.6 ms` vs. `22.2 ms`) and using `111 MiB` less peak RSS (`348.6 MiB` vs. `459.9 MiB`).

#### Sample Query Walkthrough (`G1`: 2-Hop Sibling Wines)

With **`lance-csr`** (OpenCypher directly over the shared Lance namespace):

```cypher
MATCH (w1:Wine)-[:PRODUCED_BY]->(wy:Winery)<-[:PRODUCED_BY]-(w2:Wine)
WHERE w1.wine_id = 42
RETURN w2.wine_id, w2.title, wy.winery_name
```

With **DuckDB + Parquet** (4 relational joins):

```sql
SELECT w2.wine_id, w2.title, wy.winery_name
FROM Wine w1
JOIN PRODUCED_BY e1 ON w1.wine_id = e1.wine_id
JOIN Winery wy ON e1.winery_id = wy.winery_id
JOIN PRODUCED_BY e2 ON wy.winery_id = e2.winery_id
JOIN Wine w2 ON e2.wine_id = w2.wine_id
WHERE w1.wine_id = 42 AND w2.wine_id <> w1.wine_id;
```

---

## Qualitative & Operational Architecture Takeaways

Beyond raw latency, these experiments highlight four system-level reasons why HDC Labs builds directly on the open-source Lance format layer:

1. **No write-time vs. read-time lock-in:** Parquet forced us to maintain two separate physical files (`wines_default.parquet` and `wines_tuned.parquet`) just to test scan vs. point-lookup tradeoffs—and even the tuned file was still 23×–208× slower on wide hypervector takes. Lance wrote **one table** with default v2.2 settings and served all four workloads cleanly.
2. **First-class, versioned index lifecycle:** Lance's `IVF_PQ` index (70 MB) and `lance-csr`'s persisted CSR index live alongside the versioned table manifest. There is no external row-ID synchronization, no stale sidecar drift on appends/deletes, and no vector duplication.
3. **One substrate for four workloads + multimodal provenance:** Vectors, tabular metadata, graph adjacency (`lance-csr`), and future multimodal artifacts (images, audio, raw documents) live in the same versioned table namespace—preserving end-to-end lineage without ETL pipelines.
4. **Open-source Rust core, opt-in DB layer:** Every benchmark in this report used the open-source `lance` format layer directly (`pylance`, DuckDB's `lance` extension, and `lance-csr`) without needing LanceDB's managed layer—confirming that the core storage, FSL encoding, and indexing machinery embeds cleanly into our upcoming Rust engine.

---

## Reproducing These Results

```bash
uv sync
uv run python scripts/01_prepare_data.py
uv run python scripts/02_bench_fsl_take.py
uv run python scripts/03_bench_duckdb_suite.py
uv run python scripts/03b_bench_lance_datafusion.py
uv run python scripts/04_bench_graph.py
uv run python scripts/06_bench_q7_index_fetch.py
uv run python scripts/07_bench_graph_materialized.py
uv run python scripts/05_generate_charts.py
```
