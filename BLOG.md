# Why We're Building HDC Labs on Lance (Outline)

*Outline-only draft for the HDC Labs engineering blog. Full empirical tables live in [REPORT.md](REPORT.md); charts live in `results/charts/`.*

---

## Why single-query benchmarks miss the point

*Purpose: Open with a broad-to-narrow funnel that frames the storage decision around end-to-end workloads rather than isolated file reads.*

- **Broad idea:** When teams pick a storage format, they rarely run just one read pattern forever. A format that looks great in a single-purpose microbenchmark can become awkward once real applications need mixed queries, evolving indexes, and years of data growth.
- **Domain:** In hyperdimensional computing (HDC), our core data objects are wide, fixed-size hypervectors stored alongside structured attributes, relationships, and eventually raw multimodal artefacts.
- **Problem and question:** Tuning Parquet for a known access pattern (shrinking page sizes, adding offset indexes, picking codecs, as shown in [Onehouse's multimodal lakehouse comparison](https://www.onehouse.ai/blog/lance-vs-parquet-multimodal-workloads)) narrows raw point-lookup gaps, but it forces write-time layout decisions upfront. What happens when we don't know every downstream read pattern at ingestion time, and we need one table to serve four distinct workloads?
- **Specific scenario:** Introduce our reproducible benchmark on 119,988 wine reviews (`winemag`) projected into $D = 8{,}192$ `float16` hypervectors, comparing Lance v2.2 (`stable`) against both default and random-access-tuned Parquet.

---

## Four access patterns on a single table

*Purpose: Define what an HDC production table actually has to support simultaneously, setting up the exact criteria our experiments test.*

- **1. Wide random takes:** Fetching $k$ scattered 8,192-dim hypervectors (16 KiB each) from disk to run TorchHD operations like binding ($\otimes$), unbinding, bundling ($\oplus$), and exact rescoring.
- **2. Disk-backed vector search:** Running approximate nearest-neighbour retrieval with selective metadata filters and a compact index footprint.
- **3. Analytical SQL:** Slicing, filtering, and aggregating structured columns (country, variety, price, vintage) in DuckDB.
- **4. Multi-hop graph traversal:** Walking entity relationships (`Wine -> Winery`, `Wine -> Variety`, `Wine -> Taster`) directly over the same dataset with [`lance-csr`](https://github.com/hyperdimensionalcomputingai/lance-csr), without ETL into a separate graph database.
- **Bonus provenance note (qualitative):** Storing multimodal artefacts (images, documents, audio) alongside structured records and hypervectors in the same versioned table keeps lineage intact without juggling external object paths.

---

## Set up a fair test: 120,000 wines at 8,192 dimensions

*Purpose: Establish methodological fairness upfront so sceptical data engineers trust the numbers.*

- **Data and projection:** 119,988 `winemag` rows + precomputed 768-dim Nomic embeddings projected via one seeded Rademacher matrix into L2-normalized $D = 8{,}192$ hypervectors (`float16` on disk, `float32` in TorchHD compute).
- **Fair compression:** Zstd across all three table layouts (Lance v2.2 via field metadata, Parquet default, and Parquet tuned with 50 KiB pages, row group size 4,096, and page indexes).
- **Fair vector baselines:** Lance uses its native disk-based `IVF_PQ` index (`num_partitions=256`, `num_sub_vectors=512`, cosine). For Parquet, we pair DuckDB with a memory-mapped USearch HNSW external index (`view=True`, `f16` cosine) rather than an unindexed brute-force scan. Briefly explain why USearch is fairer to Parquet than DuckDB `vss` (which requires ingesting Parquet into a `.duckdb` database file first).

---

## Write once, query however you need

*Purpose: Show the ingestion and storage footprint contrast, and explain why write-time layout lock-in hurts at terabyte scale.*

- **Charts:** `results/charts/01_write_time.png` and `results/charts/02_disk_footprint.png`
- **Write speed:** Lance v2.2 writes the 120k × 8,192 table in **1.49 s** vs. **20.21 s** (Parquet tuned) and **20.93 s** (Parquet default), roughly 14× faster, with zero layout knobs.
- **Total footprint (data + vector index):** Lance + `IVF_PQ` totals **2.07 GB** (`1.997 GB` data + `70.1 MB` index). Parquet + USearch totals **3.85 GB** (`1.862 GB` data + `1.984 GB` external index) because an external HNSW graph must duplicate all raw vectors to avoid slow Parquet reads during graph traversal.
- **Architectural point:** Parquet forces you to lock physical page and row-group choices at write time; Lance decouples ingestion from later indexing and compaction decisions.

---

## Pull scattered 8,192-dim hypervectors off disk

*Purpose: Prove Lance's Fixed-Size List (FSL) structural encoding advantage on the core HDC hydration loop.*

- **Chart:** `results/charts/03_fsl_random_take.png`
- **Numbers:** At $k \in \{10, 100, 1000\}$ random rows (hydrating metadata + 8,192-dim `hv` + TorchHD unbind/cosine), Lance `take()` runs in **0.82 ms / 3.81 ms / 23.81 ms** (p50 I/O + decode). Even Onehouse-style tuned Parquet read by DuckDB takes **170.4 ms / 479.6 ms / 556.6 ms** (23× to 208× slower), while default Parquet takes **2,507–2,620 ms** in DuckDB and **~12,000 ms** in PyArrow.

### Why Parquet struggles with wide fixed-size lists

- Contrast Lance's recursive structural encoding (treating primitive `FixedSizeList` as contiguous fixed-width blocks with direct byte-stride offsets) against Parquet's nested `LIST` representation (Dremel repetition/definition levels across 8,192 elements per row plus page decompression).

---

## Mix SQL analytics and vector search in DuckDB

*Purpose: Show the complete 10-query DuckDB suite, being candid about where an mmap'd external HNSW index is fast and where it breaks down.*

- **Charts:** `results/charts/04_duckdb_analytical.png` and `results/charts/05_duckdb_vector_hybrid.png`

### Analytical scans stay fast

- **Analytical SQL (`Q1`–`Q4`):** DuckDB over Lance runs in **3.2–5.4 ms**, right alongside DuckDB over Parquet (**1.9–9.0 ms**), even beating default Parquet on `Q2_selective_filter` (`5.36 ms` vs. `9.03 ms`). Fast random takes don't ruin analytical scans.

### Hydrating hypervectors exposes the gap

- **Vector + hypervector hydration (`Q7`):** When a query retrieves top-20 neighbours *and* their full 8,192-dim hypervectors for HDC rescoring, Lance takes **25.4 ms** vs. **259.0 ms** (tuned Parquet + USearch, 10.2× slower) and **2,512 ms** (default Parquet + USearch, 99× slower).

### Why external indexes under-return on filtered search

- **Filtered hybrid search (`Q8`–`Q9`):** Walk through the `Q8` SQL (`WHERE country = 'France' AND price <= 50`, top-10). Show the single Lance SQL query (`prefilter = true`, returning **10.0/10** rows in `23.7 ms`) beside the multi-step Python + USearch + DuckDB glue code (20× over-fetch `k=200`, still returning only **5.4/10** rows on average because the external index can't see SQL predicates).
- **Candid tradeoff (`Q5`, `Q6`, `Q10`):** Acknowledge clearly that on metadata-only vector queries at 120k rows, an mmap'd 1.98 GB USearch HNSW graph is faster (`4.4–9.3 ms`) than a 70 MB disk-based `IVF_PQ` index (`24.9–41.3 ms`). Weigh that against 28× larger index storage, manual row-ID synchronization, and post-filter under-returns.

---

## Traverse relationships with lance-csr

*Purpose: Showcase the fourth access pattern on the exact same `Wine.lance` table and highlight HDC Labs' open-source `lance-csr` engine.*

- **Chart:** `results/charts/06_graph_traversal.png`
- **Setup:** Build a persistent CSR adjacency index (0.12 s build, 75.6 ms cold load for 335k edges) over `PRODUCED_BY`, `OF_VARIETY`, and `TASTED_BY` referencing the *same* `Wine.lance` table with zero duplication.
- **Numbers:** `lance-csr` OpenCypher beats DuckDB + Parquet multi-hop SQL joins by **4.60×** on 2-hop sibling wines (`2.66 ms` vs. `12.21 ms`), **4.08×** on 2-hop winery varieties (`1.34 ms` vs. `5.45 ms`), and **1.90×** on 4-hop co-varietal peer wineries (`10.87 ms` vs. `20.66 ms`), with exact row-count parity verified across all three queries.
- **Walkthrough:** Show the 3-line OpenCypher query for `G1` next to its 4-join SQL equivalent.

---

## Why we embed the Lance format layer directly

*Purpose: Tie the benchmark back to HDC Labs' architecture and explain why embedding the open-source Lance Rust core matters.*

- **File and table format combined:** Versioning, schema evolution, and index lifecycle (`IVF_PQ`, CSR) live inside the open-source format layer itself, keeping data and indexes in sync without external orchestration.
- **LanceDB is opt-in:** Notice that none of our benchmarks even used LanceDB's database wrapper; everything ran on `pylance`, DuckDB's `lance` extension, and `lance-csr`.
- **Direct Rust integration:** Because the core format, FSL encoding, and indexing machinery are open-source Rust crates, we can embed them straight into our upcoming custom Rust engine at HDC Labs.

---

## Conclusions

*Purpose: Close with balanced engineering judgement rather than format tribalism.*

- Parquet remains the universal choice for traditional BI, wide SQL warehouse interoperability (Spark, Trino, Snowflake, Iceberg/Delta), and purely sequential analytical tables.
- For vector-first, multi-pattern HDC systems that combine wide hypervector random takes, filtered vector retrieval, SQL analytics, and graph traversal on one dataset, Lance gives us a single open substrate we can build on without fighting write-time tradeoffs.
