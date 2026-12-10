"""Smoke check: inspect winemag data and verify installed APIs on a tiny subset."""

from __future__ import annotations

import inspect
import tempfile
from pathlib import Path

import duckdb
import lance
import lance_csr
import polars as pl
import pyarrow as pa
import torch
import torchhd
import usearch
from usearch.index import Index

from lance_vs_parquet_hdc.config import (
    LANCE_STORAGE_VERSION,
    RAW_DATA_DIR,
    connect_duckdb,
)


def main() -> None:
    print("=== 1. Inspect winemag dataset & embeddings ===")
    df = pl.read_parquet(RAW_DATA_DIR / "wines.parquet")
    print(f"wines.parquet shape: {df.shape}")
    print("schema:", df.schema)
    for col in ["country", "province", "variety", "winery", "taster_name"]:
        if col in df.columns:
            print(f"  {col}: n_unique={df[col].n_unique()}, nulls={df[col].null_count()}")

    pt_path = RAW_DATA_DIR / "nomic_desc_embeddings_f32.pt"
    if pt_path.exists():
        emb = torch.load(pt_path, map_location="cpu", weights_only=True)
        print(f"cached embeddings tensor: shape={tuple(emb.shape)}, dtype={emb.dtype}")
    else:
        print(
            f"No cached embeddings at {pt_path} yet "
            "(01_prepare_data.py will compute and cache them automatically)."
        )

    print("\n=== 2. Check pylance write_dataset & create_index signatures ===")
    print("lance version:", lance.__version__)
    print("write_dataset sig:", inspect.signature(lance.write_dataset))
    print("LanceDataset.create_index sig:", inspect.signature(lance.LanceDataset.create_index))

    print("\n=== 3. Check lance_csr exports ===")
    print("lance_csr dir:", [a for a in dir(lance_csr) if not a.startswith("_")])

    print("\n=== 4. Check usearch Index signature ===")
    print("usearch version:", usearch.__version__)
    print("usearch.index.Index sig:", inspect.signature(Index.__init__))

    print("\n=== 5. Check TorchHD bind/bundle/cosine_similarity ===")
    a = torchhd.random(2, 64, dtype=torch.float32)
    b = torchhd.random(2, 64, dtype=torch.float32)
    bound = torchhd.bind(a, b)
    sim = torchhd.cosine_similarity(bound, a)
    print(f"torchhd bind+cosine ok: sim shape={tuple(sim.shape)}")

    print("\n=== 6. Mini end-to-end Lance (latest + Zstd + IVF_PQ) & DuckDB check ===")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        n_rows = 512
        dim = 256
        vecs = torch.randn(n_rows, dim, dtype=torch.float32)
        vecs = torch.nn.functional.normalize(vecs, dim=-1).to(torch.float16)

        zstd_meta = {
            "lance-encoding:compression": "zstd",
        }
        schema = pa.schema(
            [
                pa.field("id", pa.int64(), metadata=zstd_meta),
                pa.field("country", pa.string(), metadata=zstd_meta),
                pa.field(
                    "hv",
                    pa.list_(pa.float16(), dim),
                    metadata=zstd_meta,
                ),
            ]
        )
        flat = pa.array(vecs.reshape(-1).numpy(), type=pa.float16())
        fsl = pa.FixedSizeListArray.from_arrays(flat, dim)
        tbl = pa.table(
            {
                "id": pa.array(range(n_rows), type=pa.int64()),
                "country": pa.array(["US" if i % 2 == 0 else "France" for i in range(n_rows)]),
                "hv": fsl,
            },
            schema=schema,
        )

        # Test latest stable storage version (2.2)
        ds_path = tmp_path / "mini.lance"
        ds = lance.write_dataset(tbl, ds_path, data_storage_version=LANCE_STORAGE_VERSION)
        print("Wrote mini.lance, data_storage_version:", ds.data_storage_version)
        print("Lance take(5) rows:", ds.take([0, 10, 20, 30, 40]).num_rows)

        # Build IVF_PQ index
        ds.create_index(
            "hv",
            index_type="IVF_PQ",
            metric="cosine",
            num_partitions=4,
            num_sub_vectors=16,
        )
        print("Created IVF_PQ index. Indices:", ds.list_indices())

        # Test DuckDB lance extension using workspace-local extension dir
        con = connect_duckdb(load_lance=True)
        try:
            qvec = vecs[0].to(torch.float32).tolist()
            res = con.execute(
                f"SELECT id, country, _distance FROM lance_vector_search('{ds_path}', 'hv', ?::FLOAT[{dim}], k = 5) ORDER BY _distance ASC",
                [qvec],
            ).fetchall()
            print("DuckDB lance_vector_search ok, top-3:", res[:3])
        except duckdb.Error as e:
            print("DuckDB lance extension error:", e)
        finally:
            con.close()

        # Inspect lance_csr key classes
        print("\n=== 7. Check lance_csr API signatures ===")
        for cls_name in [
            "GraphConfig",
            "GraphConfigBuilder",
            "CypherEngine",
            "CypherQuery",
            "DirNamespace",
        ]:
            obj = getattr(lance_csr, cls_name)
            print(f"{cls_name}: {dir(obj)}")


if __name__ == "__main__":
    main()
