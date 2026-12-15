"""Generate 6 standalone ggplot-style publication charts from the benchmark JSON results."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from lance_vs_parquet_hdc.config import RESULTS_DIR

CHARTS_DIR = RESULTS_DIR / "charts"

# Clean ggplot2-inspired palette (colorblind-friendly, high contrast)
C_LANCE = "#0072B2"  # Rich blue for Lance / lance-csr
C_LANCE_IDX = "#56B4E9"  # Light sky blue for Lance IVF_PQ index
C_PQ_TUNED = "#E69F00"  # Warm amber for Parquet (random-access tuned)
C_PQ_DEF = "#D55E00"  # Burnt vermilion for Parquet (default)
C_USEARCH = "#CC79A7"  # Muted magenta for external USearch HNSW index
C_PQ_PA_TUN = "#F0C869"  # Lighter amber for PyArrow tuned
C_PQ_PA_DEF = "#E89973"  # Lighter vermilion for PyArrow default
C_BG = "#F4F5F7"  # Soft ggplot2 panel background
C_GRID = "#FFFFFF"  # Crisp white gridlines
C_TEXT = "#1F2937"  # Dark slate text
C_SUBTEXT = "#4B5563"  # Muted slate subtitle text


def apply_ggplot_theme(ax: plt.Axes, grid_axis: str = "y") -> None:
    """Apply a clean ggplot2-inspired visual theme to a Matplotlib Axes."""
    ax.set_facecolor(C_BG)
    ax.set_axisbelow(True)
    ax.grid(True, axis=grid_axis, color=C_GRID, linewidth=1.5)
    if grid_axis == "y":
        ax.grid(False, axis="x")
    elif grid_axis == "x":
        ax.grid(False, axis="y")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#D1D5DB")
        ax.spines[spine].set_linewidth(1.0)
    ax.tick_params(colors=C_TEXT, labelsize=12.0, length=0)
    ax.xaxis.label.set_color(C_TEXT)
    ax.yaxis.label.set_color(C_TEXT)


def setup_rcparams() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "figure.facecolor": "#FFFFFF",
            "axes.labelsize": 13.0,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#D1D5DB",
            "legend.fontsize": 11.5,
        }
    )


def plot_write_time(prep: dict) -> Path:
    """Chart 1: Table write speed (119,988 x 8,192 float16, Zstd)."""
    fig, ax = plt.subplots(figsize=(9.6, 5.8), dpi=300)
    fig.subplots_adjust(top=0.80, bottom=0.17, left=0.11, right=0.96)
    apply_ggplot_theme(ax, grid_axis="y")

    labels = [
        "Lance v2.2\n(Zstd)",
        "Tuned Parquet\n(50 KiB pages, Zstd)",
        "Default Parquet\n(Zstd)",
    ]
    times = [
        prep["timings_s"]["lance_write"],
        prep["timings_s"]["parquet_tuned_write"],
        prep["timings_s"]["parquet_default_write"],
    ]
    colors = [C_LANCE, C_PQ_TUNED, C_PQ_DEF]
    x = np.arange(len(labels))

    bars = ax.bar(x, times, width=0.52, color=colors, edgecolor="#FFFFFF", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12.0)
    ax.set_ylabel("Write time (seconds, lower is better)")
    ax.set_ylim(0, max(times) * 1.24)

    for bar, val in zip(bars, times):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.55,
            f"{val:.2f} s",
            ha="center",
            va="bottom",
            fontsize=12.5,
            fontweight="bold",
            color=C_TEXT,
        )

    ax.annotate(
        f"≈{times[1] / times[0]:.0f}× faster\nthan tuned Parquet",
        xy=(0, times[0] + 2.5),
        xytext=(0.48, 12.2),
        fontsize=12.2,
        fontweight="bold",
        color=C_LANCE,
        arrowprops={"arrowstyle": "->", "color": C_LANCE, "lw": 1.8},
        bbox={"boxstyle": "round,pad=0.38", "fc": "#FFFFFF", "ec": C_LANCE, "lw": 1.2},
    )

    fig.suptitle(
        "Table Write Time (119,988 Wines × 8,192-dim float16)",
        x=0.11,
        y=0.945,
        ha="left",
        fontsize=16.5,
        fontweight="bold",
        color=C_TEXT,
    )
    fig.text(
        0.11,
        0.865,
        "Local WineMag table writes with Zstd compression, before vector index build.",
        fontsize=11.8,
        color=C_SUBTEXT,
    )

    out = CHARTS_DIR / "01_write_time.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_disk_footprint(prep: dict) -> Path:
    """Chart 2: Stacked total disk footprint (table data + vector index)."""
    fig, ax = plt.subplots(figsize=(9.6, 5.8), dpi=300)
    fig.subplots_adjust(top=0.80, bottom=0.17, left=0.11, right=0.96)
    apply_ggplot_theme(ax, grid_axis="y")

    labels = [
        "Lance v2.2\n+ IVF_PQ",
        "Default Parquet\n+ USearch HNSW",
        "Tuned Parquet\n+ USearch HNSW",
    ]
    data_gb = [
        prep["disk_bytes"]["lance_data_only"] / 1e9,
        prep["disk_bytes"]["parquet_default_data"] / 1e9,
        prep["disk_bytes"]["parquet_tuned_data"] / 1e9,
    ]
    idx_gb = [
        prep["disk_bytes"]["lance_ivf_pq_index"] / 1e9,
        prep["disk_bytes"]["usearch_sidecar_index"] / 1e9,
        prep["disk_bytes"]["usearch_sidecar_index"] / 1e9,
    ]
    x = np.arange(len(labels))

    ax.bar(
        x,
        data_gb,
        width=0.52,
        color=C_LANCE,
        edgecolor="#FFFFFF",
        linewidth=1.0,
        label="Table data (Zstd)",
    )
    ax.bar(
        x,
        idx_gb,
        bottom=data_gb,
        width=0.52,
        color=C_PQ_TUNED,
        edgecolor="#FFFFFF",
        linewidth=1.0,
        label="Vector index (IVF_PQ / USearch HNSW)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12.0)
    ax.set_ylabel("Total disk footprint (GB, lower is better)")
    ax.set_ylim(0, 5.6)

    for i, (d_val, i_val) in enumerate(zip(data_gb, idx_gb)):
        tot = d_val + i_val
        idx_label = f"{i_val * 1000:.0f} MB idx" if i_val < 0.2 else f"{i_val:.2f} GB idx"
        ax.text(
            i,
            tot + 0.1,
            f"{tot:.2f} GB\n({idx_label})",
            ha="center",
            va="bottom",
            fontsize=11.8,
            fontweight="bold",
            color=C_TEXT,
        )

    ax.legend(loc="upper left", fontsize=11.5)

    fig.suptitle(
        "Total Disk Footprint: Table Data + Vector Index (Zstd)",
        x=0.11,
        y=0.945,
        ha="left",
        fontsize=16.5,
        fontweight="bold",
        color=C_TEXT,
    )
    fig.text(
        0.11,
        0.865,
        "USearch stores FP16 vectors here. Lance IVF_PQ stores compact codes and refines from the table.",
        fontsize=11.5,
        color=C_SUBTEXT,
    )

    out = CHARTS_DIR / "02_disk_footprint.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_fsl_random_take(fsl: dict) -> Path:
    """Chart 3: Wide FSL random take latency (log scale) across k=10, 100, 1000."""
    fig, ax = plt.subplots(figsize=(12.2, 6.2), dpi=300)
    fig.subplots_adjust(top=0.80, bottom=0.17, left=0.10, right=0.97)
    apply_ggplot_theme(ax, grid_axis="y")

    ks = ["k=10", "k=100", "k=1000"]
    series = [
        ("lance_take", "Lance v2.2 take()", C_LANCE),
        ("parquet_tuned_duckdb_filter", "Tuned Parquet (DuckDB)", C_PQ_TUNED),
        ("parquet_default_duckdb_filter", "Default Parquet (DuckDB)", C_PQ_DEF),
        ("parquet_tuned_pyarrow_take", "Tuned Parquet (PyArrow)", C_PQ_PA_TUN),
        ("parquet_default_pyarrow_take", "Default Parquet (PyArrow)", C_PQ_PA_DEF),
    ]

    x = np.arange(len(ks))
    width = 0.16
    offsets = (np.arange(len(series)) - (len(series) - 1) / 2) * width

    for (key, label, color), offset in zip(series, offsets):
        vals = [fsl["benchmarks"][k][key]["io_only"]["p50_ms"] for k in ks]
        bars = ax.bar(
            x + offset,
            vals,
            width=width,
            label=label,
            color=color,
            edgecolor="#FFFFFF",
            linewidth=0.9,
        )
        for bar, val in zip(bars, vals):
            txt = f"{val:.2f}" if val < 10 else (f"{val:.0f}" if val >= 100 else f"{val:.1f}")
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val * 1.18,
                txt,
                ha="center",
                va="bottom",
                fontsize=11.0,
                fontweight="bold" if key == "lance_take" else "normal",
                color=C_LANCE if key == "lance_take" else C_TEXT,
            )

    ax.set_yscale("log")
    ax.set_ylim(0.25, 500000)
    ax.set_xticks(x)
    labels = []
    for k in ks:
        readers = fsl["benchmarks"][k]
        ratio = (
            readers["parquet_tuned_duckdb_filter"]["io_only"]["p50_ms"]
            / readers["lance_take"]["io_only"]["p50_ms"]
        )
        labels.append(f"{k} rows\n({ratio:.0f}× vs. tuned DuckDB)")
    ax.set_xticklabels(labels, fontsize=12.0)
    ax.set_ylabel("Median I/O + decode latency (ms, log scale)")
    ax.legend(loc="upper left", ncol=3, fontsize=11.2)

    fig.suptitle(
        "Wide Fixed-Size List Random Take (D = 8,192 float16 Hypervectors)",
        x=0.10,
        y=0.945,
        ha="left",
        fontsize=16.5,
        fontweight="bold",
        color=C_TEXT,
    )
    fig.text(
        0.10,
        0.865,
        "Local WineMag reads: Lance take(), DuckDB row filters and PyArrow take().",
        fontsize=11.8,
        color=C_SUBTEXT,
    )

    out = CHARTS_DIR / "03_fsl_random_take.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_duckdb_analytical(ddb: dict) -> Path:
    """Chart 4: Analytical SQL queries (Q1-Q4) in DuckDB."""
    fig, ax = plt.subplots(figsize=(10.4, 5.8), dpi=300)
    fig.subplots_adjust(top=0.80, bottom=0.19, left=0.10, right=0.96)
    apply_ggplot_theme(ax, grid_axis="y")

    aq_keys = ["Q1_agg_country", "Q2_selective_filter", "Q3_variety_stats", "Q4_old_world_vintage"]
    aq_labels = [
        "Q1\nCountry\naggregation",
        "Q2\nSelective\nfilter",
        "Q3\nVariety\nstatistics",
        "Q4\nVintage &\nOld World",
    ]
    x = np.arange(len(aq_keys))
    w = 0.25

    for (key, label, color), off in zip(
        [
            ("lance", "DuckDB + Lance v2.2", C_LANCE),
            ("parquet_tuned", "DuckDB + Tuned Parquet", C_PQ_TUNED),
            ("parquet_default", "DuckDB + Default Parquet", C_PQ_DEF),
        ],
        [-w, 0.0, w],
    ):
        vals = [ddb["analytical"][q][key]["p50_ms"] for q in aq_keys]
        bars = ax.bar(
            x + off, vals, width=w, label=label, color=color, edgecolor="#FFFFFF", linewidth=0.9
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.18,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=11.2,
                fontweight="bold" if key == "lance" else "normal",
                color=C_LANCE if key == "lance" else C_TEXT,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(aq_labels, fontsize=11.8)
    ax.set_ylim(0, 12.0)
    ax.set_ylabel("Median query latency (ms, linear)")
    ax.legend(loc="upper right", fontsize=11.2)

    fig.suptitle(
        "DuckDB Analytical SQL Queries (Q1–Q4, 119,988 Wines)",
        x=0.10,
        y=0.945,
        ha="left",
        fontsize=16.5,
        fontweight="bold",
        color=C_TEXT,
    )
    fig.text(
        0.10,
        0.865,
        "Same DuckDB 2.0 SQL engine across all formats. Lance stays in the 3–5 ms range alongside native Parquet.",
        fontsize=11.8,
        color=C_SUBTEXT,
    )

    out = CHARTS_DIR / "04_duckdb_analytical.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_duckdb_vector_hybrid(ddb: dict) -> Path:
    """Chart 5: Indexed Vector & Hybrid SQL queries (Q5-Q10) in DuckDB."""
    fig, ax = plt.subplots(figsize=(12.6, 6.4), dpi=300)
    fig.subplots_adjust(top=0.80, bottom=0.19, left=0.09, right=0.97)
    apply_ggplot_theme(ax, grid_axis="y")

    vq_keys = [
        "Q5_vec_top10_meta",
        "Q6_vec_top100_meta",
        "Q7_vec_top20_hydrate_hv",
        "Q8_hybrid_france_price_le_50",
        "Q9_hybrid_90plus_vintage2012",
        "Q10_vec_top50_agg_country",
    ]
    vq_labels = [
        "Q5\nTop-10\n(meta)",
        "Q6\nTop-100\n(meta)",
        "Q7\nTop-20 +\nfull 8192-d HV",
        "Q8\nHybrid\nFrance≤$50",
        "Q9\nHybrid\n90+ ≥2012",
        "Q10\nTop-50 →\nGROUP BY",
    ]
    x = np.arange(len(vq_keys))
    w = 0.26

    for (key, label, color), off in zip(
        [
            ("lance", "DuckDB + Lance (IVF_PQ, 70 MB)", C_LANCE),
            ("parquet_tuned_usearch", "DuckDB + Tuned Parquet + USearch (1.98 GB)", C_PQ_TUNED),
            ("parquet_default_usearch", "DuckDB + Default Parquet + USearch (1.98 GB)", C_PQ_DEF),
        ],
        [-w, 0.0, w],
    ):
        vals = [ddb["vector_hybrid"]["queries"][q][key]["p50_ms"] for q in vq_keys]
        bars = ax.bar(
            x + off, vals, width=w, label=label, color=color, edgecolor="#FFFFFF", linewidth=0.9
        )
        for bar, val in zip(bars, vals):
            txt = f"{val:.0f}" if val >= 100 else f"{val:.1f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val * 1.18,
                txt,
                ha="center",
                va="bottom",
                fontsize=10.8,
                fontweight="bold" if key == "lance" else "normal",
                color=C_LANCE if key == "lance" else C_TEXT,
            )

    ax.set_yscale("log")
    ax.set_ylim(2, 24000)
    ax.set_xticks(x)
    ax.set_xticklabels(vq_labels, fontsize=11.5)
    ax.set_ylabel("Median query latency (ms, log scale)")
    ax.legend(loc="upper right", fontsize=11.0)

    ax.annotate(
        "10×–99× faster vs. Parquet HV fetch\n(6.1 ms if read from 1.98 GB HNSW)",
        xy=(2 - w, 58),
        xytext=(0.95, 1300),
        fontsize=10.5,
        fontweight="bold",
        color=C_LANCE,
        ha="center",
        arrowprops={"arrowstyle": "->", "color": C_LANCE, "lw": 1.6},
        bbox={"boxstyle": "round,pad=0.35", "fc": "#FFFFFF", "ec": C_LANCE, "lw": 1.1},
    )
    ax.annotate(
        "USearch returned 5.4/10 rows\n(20× over-fetch) vs. 10/10 on Lance",
        xy=(3 + 0.0, 22),
        xytext=(4.15, 420),
        fontsize=11.0,
        fontweight="bold",
        color=C_PQ_DEF,
        ha="center",
        arrowprops={"arrowstyle": "->", "color": C_PQ_DEF, "lw": 1.6},
        bbox={"boxstyle": "round,pad=0.35", "fc": "#FFFFFF", "ec": C_PQ_DEF, "lw": 1.1},
    )

    fig.suptitle(
        "DuckDB Indexed Vector & Hybrid SQL Queries (Q5–Q10)",
        x=0.09,
        y=0.945,
        ha="left",
        fontsize=16.5,
        fontweight="bold",
        color=C_TEXT,
    )
    fig.text(
        0.09,
        0.865,
        "Q8 and Q9: Lance prefilters. DuckDB filters candidates from one global USearch lookup.",
        fontsize=11.8,
        color=C_SUBTEXT,
    )

    out = CHARTS_DIR / "05_duckdb_vector_hybrid.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_graph_traversal(graph_mat: dict) -> Path:
    """Chart 6: Multi-hop graph traversal (lance-csr 0.19.2 vs DuckDB in-mem vs Parquet views)."""
    fig, ax = plt.subplots(figsize=(12.8, 6.2), dpi=300)
    fig.subplots_adjust(top=0.79, bottom=0.16, left=0.27, right=0.95)
    apply_ggplot_theme(ax, grid_axis="x")

    g_keys = ["G1_2hop_sibling_wines", "G2_2hop_winery_varieties", "G3_4hop_covarietal_wineries"]
    g_labels = [
        "G1: 2-hop sibling wines\n(same winery)",
        "G2: 2-hop winery →\nvarieties produced",
        "G3: 4-hop co-varietal\npeer wineries (top 20)",
    ]
    y = np.arange(len(g_keys))[::-1]
    h = 0.25

    csr_p50 = [graph_mat["queries"][k]["lance_csr"]["p50_ms"] for k in g_keys]
    mem_p50 = [graph_mat["queries"][k]["duckdb_in_memory"]["p50_ms"] for k in g_keys]
    view_p50 = [graph_mat["queries"][k]["duckdb_parquet_views"]["p50_ms"] for k in g_keys]
    sp_mem = [graph_mat["queries"][k]["lance_csr_vs_in_memory_p50"] for k in g_keys]

    bars_csr = ax.barh(
        y + h,
        csr_p50,
        height=h,
        color=C_LANCE,
        edgecolor="#FFFFFF",
        linewidth=0.9,
        label="lance-csr 0.19.2 (OpenCypher on Wine.lance, 349 MiB RSS)",
    )
    bars_mem = ax.barh(
        y,
        mem_p50,
        height=h,
        color=C_PQ_TUNED,
        edgecolor="#FFFFFF",
        linewidth=0.9,
        label="DuckDB In-Memory Tables (lean cols, 22 ms load, 460 MiB RSS)",
    )
    bars_view = ax.barh(
        y - h,
        view_p50,
        height=h,
        color=C_PQ_DEF,
        edgecolor="#FFFFFF",
        linewidth=0.9,
        label="DuckDB + Parquet Views (zero preload, 446 MiB RSS)",
    )

    for bar, val, sp in zip(bars_csr, csr_p50, sp_mem):
        ax.text(
            val + 0.35,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f} ms ({sp:.2f}× vs. in-mem)",
            va="center",
            ha="left",
            fontsize=11.0,
            fontweight="bold",
            color=C_LANCE,
        )
    for bar, val in zip(bars_mem, mem_p50):
        ax.text(
            val + 0.35,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f} ms",
            va="center",
            ha="left",
            fontsize=10.8,
            color=C_TEXT,
        )
    for bar, val in zip(bars_view, view_p50):
        ax.text(
            val + 0.35,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f} ms",
            va="center",
            ha="left",
            fontsize=10.8,
            color=C_TEXT,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(g_labels, fontsize=12.0)
    ax.set_xlim(0, max(view_p50) * 1.38)
    ax.set_xlabel("Median warm query latency (ms, lower is better, Arrow output)")
    ax.legend(loc="upper right", fontsize=10.6)

    csr_load = graph_mat["setup_and_memory"]["lance_csr"]["csr_load_init_ms"]
    fig.suptitle(
        "Multi-Hop Graph Traversal: lance-csr 0.19.2 vs. DuckDB (335k Edges)",
        x=0.04,
        y=0.945,
        ha="left",
        fontsize=16.5,
        fontweight="bold",
        color=C_TEXT,
    )
    fig.text(
        0.04,
        0.865,
        f"Exact row-by-row parity on G1–G3. lance-csr persisted load: {csr_load:.1f} ms (2.6×–7.1× vs. views; 0.56×–1.17× vs. in-mem).",
        fontsize=11.0,
        color=C_SUBTEXT,
    )

    out = CHARTS_DIR / "06_graph_traversal.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main() -> None:
    setup_rcparams()
    if CHARTS_DIR.exists():
        shutil.rmtree(CHARTS_DIR)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    prep = json.loads((RESULTS_DIR / "01_storage_prep.json").read_text())
    fsl = json.loads((RESULTS_DIR / "02_fsl_take.json").read_text())
    ddb = json.loads((RESULTS_DIR / "03_duckdb_suite.json").read_text())
    graph_mat = json.loads((RESULTS_DIR / "07_graph_materialized.json").read_text())

    paths = [
        plot_write_time(prep),
        plot_disk_footprint(prep),
        plot_fsl_random_take(fsl),
        plot_duckdb_analytical(ddb),
        plot_duckdb_vector_hybrid(ddb),
        plot_graph_traversal(graph_mat),
    ]
    for p in paths:
        print(f"Generated {p}")


if __name__ == "__main__":
    main()
