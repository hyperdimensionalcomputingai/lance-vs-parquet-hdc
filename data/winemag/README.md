# Winemag Dataset (`wines.parquet`)

- **Source:** [Wine Reviews on Kaggle](https://www.kaggle.com/datasets/zynicide/wine-reviews) (`winemag-data-130k-v2.csv`, originally 129,971 rows).
- **Preparation:** The raw Kaggle CSV was deduplicated down to **119,988 unique Wine Enthusiast reviews** and saved as `wines.parquet` (~13 MB) with 18 typed columns (`wine_id`, `title`, `description`, `country`, `province`, `region_1`, `variety`, `winery`, `designation`, `taster_name`, `points`, `price`, `log_price`, `vintage`, `is_nv`, `has_designation`, `is_old_world`, `is_90_plus`).
- **Description embeddings:** Precomputed 768-dim `float32` embeddings (`nomic_desc_embeddings_f32.pt` / `.npy`, ~352 MB) are intentionally excluded from Git. Running `uv run python scripts/01_prepare_data.py` loads the cached `.pt` or `.npy` file if present, or automatically generates and caches `nomic_desc_embeddings_f32.pt` using FastEmbed (`nomic-ai/nomic-embed-text-v1.5-Q`, `"search_document: "` prefix) if missing.
