"""Prepare winemag 8192-dim HDC dataset across Lance v2.2, Parquet (default & tuned), USearch, and graph tables."""

from __future__ import annotations

import shutil

import lance
import lance_csr
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from usearch.index import Index

from lance_vs_parquet_hdc.config import (
    EMBEDDING_DIM,
    HV_DIM,
    IVF_NUM_PARTITIONS,
    IVF_NUM_SUB_VECTORS,
    LANCE_NS_DIR,
    LANCE_STORAGE_VERSION,
    LANCE_WINES_PATH,
    NUM_QUERIES,
    PARQUET_DEFAULT_PATH,
    PARQUET_DIR,
    PARQUET_TUNED_PAGE_BYTES,
    PARQUET_TUNED_PATH,
    PARQUET_TUNED_ROW_GROUP_SIZE,
    RANDOM_SEED,
    RAW_DATA_DIR,
    RESULTS_DIR,
    USEARCH_CONNECTIVITY,
    USEARCH_EXPANSION_ADD,
    USEARCH_EXPANSION_SEARCH,
    USEARCH_INDEX_PATH,
    Timer,
    build_graph_config,
    dir_size_bytes,
    project_embeddings_to_hv_f16,
    save_json,
)

ZSTD_META = {"lance-encoding:compression": "zstd"}
NOMIC_MODEL_ID = "nomic-ai/nomic-embed-text-v1.5-Q"
NOMIC_DOC_PREFIX = "search_document: "


def load_or_compute_embeddings(df: pl.DataFrame) -> torch.Tensor:
    """Load cached (N, 768) float32 Nomic embeddings, or compute and cache them if missing.

    Checks for `nomic_desc_embeddings_f32.pt` first, then `nomic_desc_embeddings_f32.npy`.
    If neither exists (e.g. fresh clone without large binary caches), embeds all wine
    descriptions via FastEmbed (`nomic-ai/nomic-embed-text-v1.5-Q` with the
    `"search_document: "` prefix), L2-normalizes in float32, and saves the `.pt` cache.
    """
    pt_path = RAW_DATA_DIR / "nomic_desc_embeddings_f32.pt"
    npy_path = RAW_DATA_DIR / "nomic_desc_embeddings_f32.npy"

    if pt_path.exists():
        print(f"Loading cached PyTorch embeddings from {pt_path}...")
        return torch.load(pt_path, map_location="cpu", weights_only=True).to(torch.float32)

    if npy_path.exists():
        print(f"Loading cached NumPy embeddings from {npy_path}...")
        return torch.from_numpy(np.load(npy_path).copy()).to(torch.float32)

    # Lazy import so cached runs don't pay ONNX/FastEmbed import overhead
    from fastembed import TextEmbedding

    print(
        f"No cached embeddings found in {RAW_DATA_DIR}. "
        f"Computing {df.height:,} description embeddings with {NOMIC_MODEL_ID}..."
    )
    descriptions = [str(d or "") for d in df["description"].to_list()]
    # Sort by text length to minimize ONNX padding waste, then restore original row order
    order = sorted(range(len(descriptions)), key=lambda i: len(descriptions[i]))
    prefixed = [f"{NOMIC_DOC_PREFIX}{descriptions[i]}" for i in order]

    cache_dir = RAW_DATA_DIR / ".fastembed_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    model = TextEmbedding(model_name=NOMIC_MODEL_ID, cache_dir=str(cache_dir))

    emb_np = np.empty((len(descriptions), EMBEDDING_DIM), dtype=np.float32)
    with Timer() as t_emb:
        for pos, vec in zip(order, model.embed(prefixed, batch_size=64), strict=True):
            emb_np[pos] = vec

    emb_f32 = torch.from_numpy(emb_np)
    emb_f32 = torch.nn.functional.normalize(emb_f32, p=2, dim=-1)
    tmp_path = pt_path.with_suffix(".tmp.pt")
    torch.save(emb_f32, tmp_path)
    tmp_path.replace(pt_path)
    print(
        f"Computed and cached {tuple(emb_f32.shape)} embeddings to {pt_path} in {t_emb.elapsed_s:.1f}s"
    )
    return emb_f32


def add_zstd_metadata(schema: pa.Schema) -> pa.Schema:
    """Attach Lance Zstd compression metadata to every field in a PyArrow schema."""
    return pa.schema(
        [pa.field(f.name, f.type, nullable=f.nullable, metadata=ZSTD_META) for f in schema]
    )


def build_arrow_table(df: pl.DataFrame, hvs_f16: torch.Tensor) -> pa.Table:
    """Combine Polars metadata table with FixedSizeList(float16, HV_DIM) hypervector column."""
    # Ensure a contiguous 0..N-1 integer row_idx for clean cross-format random take & USearch keys
    df = df.with_row_index("row_idx").with_columns(pl.col("row_idx").cast(pl.Int64))
    meta_table = df.to_arrow()

    flat_np = hvs_f16.reshape(-1).numpy()
    flat_arr = pa.array(flat_np, type=pa.float16())
    hv_col = pa.FixedSizeListArray.from_arrays(flat_arr, HV_DIM)

    table = meta_table.append_column(
        pa.field("hv", pa.list_(pa.float16(), HV_DIM), nullable=False),
        hv_col,
    )
    return table.cast(add_zstd_metadata(table.schema))


def build_graph_tables(df: pl.DataFrame) -> dict[str, pa.Table]:
    """Derive normalized entity & edge tables from winemag for multi-hop graph benchmarks.

    Graph schema (reusing Wine.lance as the Wine node table with zero duplication):
      (Wine)-[:PRODUCED_BY]->(Winery)
      (Wine)-[:OF_VARIETY]->(Variety)
      (Wine)-[:TASTED_BY]->(Taster)
    """
    base = df.select(["wine_id", "winery", "variety", "taster_name", "country", "points", "price"])

    # Winery nodes & PRODUCED_BY edges
    wineries_df = (
        base.select("winery")
        .drop_nulls()
        .unique()
        .sort("winery")
        .with_row_index("winery_id")
        .with_columns(pl.col("winery_id").cast(pl.Int64))
        .rename({"winery": "winery_name"})
    )
    produced_by_df = (
        base.select(["wine_id", "winery"])
        .drop_nulls()
        .join(wineries_df, left_on="winery", right_on="winery_name", how="inner")
        .select(["wine_id", "winery_id"])
    )

    # Variety nodes & OF_VARIETY edges
    varieties_df = (
        base.select("variety")
        .drop_nulls()
        .unique()
        .sort("variety")
        .with_row_index("variety_id")
        .with_columns(pl.col("variety_id").cast(pl.Int64))
        .rename({"variety": "variety_name"})
    )
    of_variety_df = (
        base.select(["wine_id", "variety"])
        .drop_nulls()
        .join(varieties_df, left_on="variety", right_on="variety_name", how="inner")
        .select(["wine_id", "variety_id"])
    )

    # Taster nodes & TASTED_BY edges
    tasters_df = (
        base.select("taster_name")
        .drop_nulls()
        .unique()
        .sort("taster_name")
        .with_row_index("taster_id")
        .with_columns(pl.col("taster_id").cast(pl.Int64))
    )
    tasted_by_df = (
        base.select(["wine_id", "taster_name"])
        .drop_nulls()
        .join(tasters_df, on="taster_name", how="inner")
        .select(["wine_id", "taster_id"])
    )

    tables = {
        "Winery": wineries_df.to_arrow(),
        "PRODUCED_BY": produced_by_df.to_arrow(),
        "Variety": varieties_df.to_arrow(),
        "OF_VARIETY": of_variety_df.to_arrow(),
        "Taster": tasters_df.to_arrow(),
        "TASTED_BY": tasted_by_df.to_arrow(),
    }
    return {name: tbl.cast(add_zstd_metadata(tbl.schema)) for name, tbl in tables.items()}


def main() -> None:
    if LANCE_NS_DIR.exists():
        shutil.rmtree(LANCE_NS_DIR)
    if PARQUET_DIR.exists():
        shutil.rmtree(PARQUET_DIR)
    LANCE_NS_DIR.mkdir(parents=True, exist_ok=True)
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading winemag parquet & description embeddings...")
    df = pl.read_parquet(RAW_DATA_DIR / "wines.parquet")
    emb_f32 = load_or_compute_embeddings(df)
    assert df.height == emb_f32.shape[0], "Row count mismatch between parquet and embeddings"
    print(f"Loaded {df.height:,} wines and embeddings shape {tuple(emb_f32.shape)}")

    with Timer() as t_proj:
        hvs_f16 = project_embeddings_to_hv_f16(emb_f32)
    print(f"Projected to {tuple(hvs_f16.shape)} float16 hypervectors in {t_proj.elapsed_s:.2f}s")

    arrow_tbl = build_arrow_table(df, hvs_f16)
    del emb_f32  # free 352 MiB before writing

    # 1. Write Parquet (default scan-friendly settings + Zstd)
    print("Writing Parquet (default, Zstd)...")
    with Timer() as t_pq_def:
        pq.write_table(
            arrow_tbl,
            PARQUET_DEFAULT_PATH,
            compression="zstd",
        )
    pq_def_bytes = dir_size_bytes(PARQUET_DEFAULT_PATH)
    print(f"  Done in {t_pq_def.elapsed_s:.2f}s | {pq_def_bytes / 1e6:.1f} MB")

    # 2. Write Parquet (Onehouse-style random-access-tuned + Zstd)
    print("Writing Parquet (random-access tuned: 50 KiB pages, RG=4096, page index, Zstd)...")
    with Timer() as t_pq_tuned:
        pq.write_table(
            arrow_tbl,
            PARQUET_TUNED_PATH,
            compression="zstd",
            row_group_size=PARQUET_TUNED_ROW_GROUP_SIZE,
            data_page_size=PARQUET_TUNED_PAGE_BYTES,
            write_page_index=True,
        )
    pq_tuned_bytes = dir_size_bytes(PARQUET_TUNED_PATH)
    print(f"  Done in {t_pq_tuned.elapsed_s:.2f}s | {pq_tuned_bytes / 1e6:.1f} MB")

    # 3. Write Lance (v2.2 stable + Zstd, zero layout tuning)
    print(f"Writing Lance (version={LANCE_STORAGE_VERSION}, Zstd)...")
    with Timer() as t_lance_write:
        ds = lance.write_dataset(
            arrow_tbl,
            LANCE_WINES_PATH,
            data_storage_version=LANCE_STORAGE_VERSION,
        )
    lance_data_bytes = dir_size_bytes(LANCE_WINES_PATH)
    print(
        f"  Done in {t_lance_write.elapsed_s:.2f}s | storage_version={ds.data_storage_version} | "
        f"data={lance_data_bytes / 1e6:.1f} MB"
    )

    # 4. Build Lance native IVF_PQ vector index on hv
    print(
        f"Building Lance IVF_PQ index (partitions={IVF_NUM_PARTITIONS}, "
        f"sub_vectors={IVF_NUM_SUB_VECTORS}, metric=cosine)..."
    )
    with Timer() as t_lance_idx:
        ds.create_index(
            "hv",
            index_type="IVF_PQ",
            metric="cosine",
            num_partitions=IVF_NUM_PARTITIONS,
            num_sub_vectors=IVF_NUM_SUB_VECTORS,
        )
    lance_total_bytes = dir_size_bytes(LANCE_WINES_PATH)
    lance_idx_bytes = lance_total_bytes - lance_data_bytes
    print(
        f"  Done in {t_lance_idx.elapsed_s:.2f}s | index={lance_idx_bytes / 1e6:.1f} MB | "
        f"total={lance_total_bytes / 1e6:.1f} MB"
    )

    # 5. Build USearch HNSW sidecar index for Parquet (float16 cosine)
    print(
        f"Building USearch sidecar index (M={USEARCH_CONNECTIVITY}, "
        f"ef_add={USEARCH_EXPANSION_ADD}, f16 cosine)..."
    )
    keys = np.arange(df.height, dtype=np.uint64)
    vecs_np = hvs_f16.numpy()
    with Timer() as t_usearch:
        u_idx = Index(
            ndim=HV_DIM,
            metric="cos",
            dtype="f16",
            connectivity=USEARCH_CONNECTIVITY,
            expansion_add=USEARCH_EXPANSION_ADD,
            expansion_search=USEARCH_EXPANSION_SEARCH,
        )
        u_idx.add(keys, vecs_np)
        u_idx.save(str(USEARCH_INDEX_PATH))
    usearch_bytes = dir_size_bytes(USEARCH_INDEX_PATH)
    print(f"  Done in {t_usearch.elapsed_s:.2f}s | sidecar={usearch_bytes / 1e6:.1f} MB")

    # 6. Write graph node & edge tables (shared Lance namespace + Parquet mirrors)
    print("Writing graph node/edge tables and building lance-csr persistent CSR...")
    graph_tables = build_graph_tables(df)
    graph_stats: dict[str, dict[str, int]] = {}
    for name, tbl in graph_tables.items():
        lance.write_dataset(
            tbl,
            LANCE_NS_DIR / f"{name}.lance",
            data_storage_version=LANCE_STORAGE_VERSION,
        )
        pq.write_table(tbl, PARQUET_DIR / f"{name}.parquet", compression="zstd")
        graph_stats[name] = {
            "rows": tbl.num_rows,
            "lance_bytes": dir_size_bytes(LANCE_NS_DIR / f"{name}.lance"),
            "parquet_bytes": dir_size_bytes(PARQUET_DIR / f"{name}.parquet"),
        }

    # Pre-build and persist CSR index in lance-csr
    graph_cfg = build_graph_config()
    with Timer() as t_csr:
        ns = lance_csr.DirNamespace(str(LANCE_NS_DIR))
        eng = lance_csr.CypherEngine(graph_cfg, ns, use_csr=True, persist_csr=True)
        csr_stats = eng.csr_stats()
    print(f"  Built & persisted CSR in {t_csr.elapsed_s:.2f}s | stats={csr_stats}")

    # Save deterministic query row indices for downstream benchmarks
    rng = np.random.default_rng(RANDOM_SEED)
    query_row_indices = rng.choice(df.height, size=NUM_QUERIES, replace=False).tolist()

    summary = {
        "config": {
            "num_rows": df.height,
            "hv_dim": HV_DIM,
            "hv_dtype": "float16",
            "compression": "zstd",
            "random_seed": RANDOM_SEED,
            "lance_storage_version": ds.data_storage_version,
            "ivf_num_partitions": IVF_NUM_PARTITIONS,
            "ivf_num_sub_vectors": IVF_NUM_SUB_VECTORS,
            "parquet_tuned_page_bytes": PARQUET_TUNED_PAGE_BYTES,
            "parquet_tuned_row_group_size": PARQUET_TUNED_ROW_GROUP_SIZE,
            "usearch_connectivity": USEARCH_CONNECTIVITY,
            "usearch_expansion_add": USEARCH_EXPANSION_ADD,
            "usearch_expansion_search": USEARCH_EXPANSION_SEARCH,
        },
        "timings_s": {
            "projection_f32_to_f16": round(t_proj.elapsed_s, 3),
            "parquet_default_write": round(t_pq_def.elapsed_s, 3),
            "parquet_tuned_write": round(t_pq_tuned.elapsed_s, 3),
            "lance_write": round(t_lance_write.elapsed_s, 3),
            "lance_ivf_pq_build": round(t_lance_idx.elapsed_s, 3),
            "usearch_hnsw_build": round(t_usearch.elapsed_s, 3),
            "lance_csr_build": round(t_csr.elapsed_s, 3),
        },
        "disk_bytes": {
            "parquet_default_data": pq_def_bytes,
            "parquet_tuned_data": pq_tuned_bytes,
            "usearch_sidecar_index": usearch_bytes,
            "parquet_default_plus_usearch": pq_def_bytes + usearch_bytes,
            "parquet_tuned_plus_usearch": pq_tuned_bytes + usearch_bytes,
            "lance_data_only": lance_data_bytes,
            "lance_ivf_pq_index": lance_idx_bytes,
            "lance_total_with_index": lance_total_bytes,
        },
        "graph_tables": graph_stats,
        "csr_stats": csr_stats,
        "query_row_indices": query_row_indices,
    }
    save_json(RESULTS_DIR / "01_storage_prep.json", summary)
    print(f"\nSaved prep summary to {RESULTS_DIR / '01_storage_prep.json'}")


if __name__ == "__main__":
    main()
