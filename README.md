# Lance vs. Parquet for Hyperdimensional Computing (HDC)

Reproducible end-to-end benchmarks comparing **Lance v2.2** against **Apache Parquet** (both default and random-access-tuned, paired with an external **USearch** HNSW index and **DuckDB**) across **four simultaneous HDC workloads** on a single dataset:

1. **Wide random `take`** of $D = 8{,}192$-dimensional `float16` hypervectors (`FixedSizeList`, 16 KiB/row) with TorchHD unbind ($\otimes$) and cosine rescoring.
2. **Disk-backed approximate vector search & filtered hybrid SQL** (`IVF_PQ` in Lance via DuckDB's `lance` extension vs. memory-mapped USearch HNSW + DuckDB over Parquet).
3. **Analytical SQL scans & aggregations** in DuckDB over the exact same tables.
4. **Multi-hop graph traversal** using [`lance-csr`](https://github.com/hyperdimensionalcomputingai/lance-csr) directly over the shared `Wine.lance` table vs. multi-hop SQL joins in DuckDB over Parquet.

All storage layouts use **Zstd compression** for an apples-to-apples disk footprint comparison.

- Full methodology, query walkthroughs, and tables: **[REPORT.md](REPORT.md)**
- Blog post outline: **[BLOG.md](BLOG.md)**
- Publication charts: **[results/charts/](results/charts/)**

---

## Headline Results (119,988 Wines × 8,192-dim `float16`, Zstd)

| Workload | Lance v2.2 (`IVF_PQ` + `lance-csr`) | Tuned Parquet (50 KiB pages + USearch) | Default Parquet (+ USearch) |
| :--- | ---: | ---: | ---: |
| **Table write time** | **1.49 s** | 20.21 s | 20.93 s |
| **Total disk footprint (data + vector index)** | **2.07 GB** (`70 MB` idx) | 3.85 GB (`1.98 GB` idx) | 3.85 GB (`1.98 GB` idx) |
| **Random `take` ($k = 10$, 8,192-d HV)** | **0.82 ms** | 170.42 ms (`208×` slower) | 2,507.33 ms (`3,058×` slower) |
| **Analytical SQL (`Q1`–`Q4` in DuckDB)** | **3.2–5.4 ms** | 1.9–4.0 ms | 2.0–9.0 ms |
| **Vector top-20 + fetch full 8,192-d HV (`Q7`)** | **24.57 ms** (`R@20=0.888`) | 235.10 ms from Parquet / **6.11 ms** via `u_idx.get()` (`R@20=0.980`) | 2,512.11 ms from Parquet |
| **Filtered hybrid search (`Q8`, `France`, $\le$ \$50)** | **23.68 ms (`10/10` rows)** | 9.33 ms (`5.4/10` rows*) | 59.96 ms (`5.4/10` rows*) |
| **Graph traversal (`G1`–`G3`, `lance-csr 0.19.2`)** | **0.90–7.43 ms** (`349 MiB` RSS) | **0.90–8.67 ms** (DuckDB in-mem, `460 MiB` RSS) | 5.27–19.71 ms (DuckDB Parquet views) |

*\*Even with a 20× over-fetch (`k = 200`), the decoupled external index under-returned on selective SQL filters because it cannot pre-filter metadata columns.*

---

## Repository Layout

```text
.
├── README.md
├── REPORT.md                         # Full findings, tables, and sample query walkthroughs
├── BLOG.md                           # Blog post outline
├── pyproject.toml                    # Python 3.14 dependencies managed with uv
├── src/lance_vs_parquet_hdc/
│   └── config.py                     # Shared paths, seeds, Rademacher projection, DuckDB helper
├── scripts/
│   ├── 00_smoke_check.py             # Verifies dataset, pylance, DuckDB lance ext, usearch, lance-csr
│   ├── 01_prepare_data.py            # Projects 8,192-d HVs, writes Lance/Parquet, builds IVF_PQ/USearch/CSR
│   ├── 02_bench_fsl_take.py          # Benchmark A: wide FSL random take + TorchHD compute
│   ├── 03_bench_duckdb_suite.py      # Benchmark B: 10-query analytical + vector/hybrid DuckDB suite
│   ├── 03b_bench_lance_datafusion.py # Analytical Q1-Q4 footnote: native Lance DataFusion SQL vs DuckDB
│   ├── 04_bench_graph.py             # Benchmark C: multi-hop graph traversal (lance-csr vs DuckDB views)
│   ├── 05_generate_charts.py         # Generates ggplot-style PNG charts in results/charts/
│   ├── 06_bench_q7_index_fetch.py    # Q7 follow-up: USearch index get() vs Tuned Parquet vs Lance + R@20
│   └── 07_bench_graph_materialized.py # Graph follow-up: lance-csr 0.19.2 vs DuckDB in-mem & Parquet views
└── results/
    ├── 01_storage_prep.json
    ├── 02_fsl_take.json
    ├── 03_duckdb_suite.json
    ├── 03b_lance_datafusion_sql.json
    ├── 04_graph_traversal.json
    ├── 06_q7_index_fetch.json
    ├── 07_graph_materialized.json
    └── charts/                       # 300 DPI ggplot-style benchmark figures
```

---

## Reproducing the Benchmarks

### Prerequisites

- **Python 3.14+** and **[uv](https://docs.astral.sh/uv/)**
- ~8 GB of free disk space for the generated Lance, Parquet, and USearch storage artifacts under `data/storage/`
- The deduplicated `data/winemag/wines.parquet` dataset (119,988 rows, ~13 MB; see [data/winemag/README.md](data/winemag/README.md)) is included in this repository. On a fresh clone without precomputed embeddings, `scripts/01_prepare_data.py` automatically computes and caches `data/winemag/nomic_desc_embeddings_f32.pt` via FastEmbed (`nomic-ai/nomic-embed-text-v1.5-Q`).

### 1. Install dependencies

```bash
uv sync
```

### 2. Install the DuckDB `lance` extension locally

The benchmark scripts load DuckDB extensions from `.duckdb_extensions/` in the repository root so runs remain self-contained:

```bash
uv run python -c "
import duckdb
con = duckdb.connect(config={'extension_directory': '.duckdb_extensions'})
con.execute('INSTALL lance;')
con.execute('LOAD lance;')
print('DuckDB lance extension ready.')
"
```

### 3. Run the smoke check

Verify your dataset files and installed library versions before running the full suite:

```bash
uv run python scripts/00_smoke_check.py
```

### 4. Prepare storage layouts and indexes

Projects the 768-dim Nomic embeddings into $D = 8{,}192$ `float16` hypervectors (seed `42`), writes Lance v2.2 + `IVF_PQ`, Parquet (default & tuned), the USearch HNSW external index, and the shared `lance-csr` graph tables (~4 minutes on Apple Silicon):

```bash
uv run python scripts/01_prepare_data.py
```

### 5. Run the benchmarks and regenerate charts

```bash
uv run python scripts/02_bench_fsl_take.py
uv run python scripts/03_bench_duckdb_suite.py
uv run python scripts/03b_bench_lance_datafusion.py
uv run python scripts/04_bench_graph.py
uv run python scripts/06_bench_q7_index_fetch.py
uv run python scripts/07_bench_graph_materialized.py
uv run python scripts/05_generate_charts.py
```

Each script writes its raw measurements to `results/*.json`, and `05_generate_charts.py` renders all six standalone charts to `results/charts/*.png`.

### Code style

```bash
uv run ruff check src/ scripts/
uv run ruff format --check src/ scripts/
```
