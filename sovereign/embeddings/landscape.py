"""
Variant embedding landscape analysis.

Takes the set of all variant effects for an individual and produces:
- Magnitude statistics
- UMAP projection for visualisation
- Clustering
- Cosine similarity pairs
- Comparison between individuals
- Full report with figures
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def _effects_to_arrays(variant_effects: list) -> dict:
    """Convert list of effect dicts to numpy arrays and metadata DataFrame."""
    metadata = []
    global_vecs = []
    local_vecs = []
    site_vecs = []

    for e in variant_effects:
        metadata.append(
            {
                "gene": e["gene"],
                "rsid": e["rsid"],
                "protein_id": e["protein_id"],
                "ref_aa": e["ref_aa"],
                "alt_aa": e["alt_aa"],
                "position": e["position"],
                "original_length": e["original_length"],
                "global_magnitude": e["global_magnitude"],
                "local_magnitude": e["local_magnitude"],
                "site_magnitude": e["site_magnitude"],
                "log_likelihood_ratio": e["log_likelihood_ratio"],
            }
        )
        global_vecs.append(e["global_effect"])
        local_vecs.append(e["local_effect"])
        site_vecs.append(e["site_effect"])

    return {
        "metadata": pd.DataFrame(metadata),
        "global_effects": np.array(global_vecs),
        "local_effects": np.array(local_vecs),
        "site_effects": np.array(site_vecs),
    }


def analyse_magnitudes(variant_effects: list) -> dict:
    """Compute statistics on effect sizes."""
    arrays = _effects_to_arrays(variant_effects)
    meta = arrays["metadata"]

    stats = {}
    for col in ["global_magnitude", "local_magnitude", "site_magnitude", "log_likelihood_ratio"]:
        vals = meta[col].values
        stats[col] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "median": float(np.median(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "q25": float(np.percentile(vals, 25)),
            "q75": float(np.percentile(vals, 75)),
        }

    # Correlation between LLR and embedding magnitudes
    llr = meta["log_likelihood_ratio"].values
    for mag_col in ["global_magnitude", "local_magnitude", "site_magnitude"]:
        corr = float(np.corrcoef(np.abs(llr), meta[mag_col].values)[0, 1])
        stats[f"corr_abs_llr_vs_{mag_col}"] = corr

    return stats


def compute_umap(variant_effects: list, use: str = "local", **umap_kwargs) -> np.ndarray:
    """
    Compute 2D UMAP projection.

    Args:
        use: which effect vectors to project — 'local', 'global', 'site', or 'concat'
        **umap_kwargs: passed to UMAP constructor
    """
    import umap

    arrays = _effects_to_arrays(variant_effects)

    if use == "global":
        X = arrays["global_effects"]
    elif use == "site":
        X = arrays["site_effects"]
    elif use == "concat":
        X = np.concatenate([arrays["global_effects"], arrays["local_effects"]], axis=1)
    else:
        X = arrays["local_effects"]

    defaults = {"n_neighbors": 15, "min_dist": 0.1, "n_components": 2, "random_state": 42}
    defaults.update(umap_kwargs)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    reducer = umap.UMAP(**defaults)
    coords = reducer.fit_transform(X_scaled)

    return coords


def cluster_variants(variant_effects: list, use: str = "local", k: int = 5) -> np.ndarray:
    """Cluster variant effects using KMeans."""
    arrays = _effects_to_arrays(variant_effects)

    if use == "global":
        X = arrays["global_effects"]
    elif use == "site":
        X = arrays["site_effects"]
    else:
        X = arrays["local_effects"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    return labels


def find_similar_pairs(variant_effects: list, use: str = "local", threshold: float = 0.5) -> pd.DataFrame:
    """Find pairs of variants with high cosine similarity in embedding space."""
    arrays = _effects_to_arrays(variant_effects)
    meta = arrays["metadata"]

    if use == "global":
        X = arrays["global_effects"]
    elif use == "site":
        X = arrays["site_effects"]
    else:
        X = arrays["local_effects"]

    sim = cosine_similarity(X)
    pairs = []
    n = len(sim)
    for i in range(n):
        for j in range(i + 1, n):
            if sim[i, j] > threshold:
                pairs.append(
                    {
                        "gene_1": meta.iloc[i]["gene"],
                        "rsid_1": meta.iloc[i]["rsid"],
                        "gene_2": meta.iloc[j]["gene"],
                        "rsid_2": meta.iloc[j]["rsid"],
                        "cosine_similarity": float(sim[i, j]),
                    }
                )

    df = pd.DataFrame(pairs)
    if len(df) > 0:
        df = df.sort_values("cosine_similarity", ascending=False)
    return df


def compare_individuals(effects_1: list, effects_2: list) -> dict:
    """Compare variant landscapes between two individuals."""
    stats_1 = analyse_magnitudes(effects_1)
    stats_2 = analyse_magnitudes(effects_2)

    arr_1 = _effects_to_arrays(effects_1)
    arr_2 = _effects_to_arrays(effects_2)

    genes_1 = set(arr_1["metadata"]["gene"])
    genes_2 = set(arr_2["metadata"]["gene"])

    shared = genes_1 & genes_2
    unique_1 = genes_1 - genes_2
    unique_2 = genes_2 - genes_1

    return {
        "person1_n_variants": len(effects_1),
        "person2_n_variants": len(effects_2),
        "shared_genes": len(shared),
        "unique_to_person1": len(unique_1),
        "unique_to_person2": len(unique_2),
        "person1_stats": stats_1,
        "person2_stats": stats_2,
    }


def generate_landscape_report(variant_effects: list, output_dir: str):
    """
    Generate the complete P1 output: data files, statistics, figures.

    Saves to output_dir:
        variant_metadata.csv
        global_effects.npy
        local_effects.npy
        site_effects.npy
        umap_coordinates.csv
        landscape_summary.json
        figures/magnitude_distribution.png
        figures/umap_landscape.png
        figures/llr_vs_magnitude.png
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)

    print("  Extracting arrays...")
    arrays = _effects_to_arrays(variant_effects)
    meta = arrays["metadata"]

    # Save data files
    meta.to_csv(out / "variant_metadata.csv", index=False)
    np.save(out / "global_effects.npy", arrays["global_effects"])
    np.save(out / "local_effects.npy", arrays["local_effects"])
    np.save(out / "site_effects.npy", arrays["site_effects"])

    # Magnitude statistics
    print("  Computing statistics...")
    stats = analyse_magnitudes(variant_effects)

    # UMAP
    print("  Computing UMAP (local effects)...")
    if len(variant_effects) >= 15:
        n_neighbors = min(15, len(variant_effects) - 1)
        coords = compute_umap(variant_effects, use="local", n_neighbors=n_neighbors)
        umap_df = meta[["gene", "rsid"]].copy()
        umap_df["umap_x"] = coords[:, 0]
        umap_df["umap_y"] = coords[:, 1]
        umap_df.to_csv(out / "umap_coordinates.csv", index=False)
    else:
        print("  (too few variants for UMAP, skipping)")
        coords = None

    # Clustering
    if len(variant_effects) >= 10:
        k = min(5, len(variant_effects) // 2)
        labels = cluster_variants(variant_effects, use="local", k=k)
        meta["cluster"] = labels
    else:
        labels = None

    # Similar pairs
    print("  Finding similar variant pairs...")
    similar = find_similar_pairs(variant_effects, use="local", threshold=0.5)
    if len(similar) > 0:
        similar.to_csv(out / "similar_pairs.csv", index=False)

    # Top variants
    top_global = meta.nlargest(20, "global_magnitude")
    top_local = meta.nlargest(20, "local_magnitude")

    # Summary
    summary = {
        "n_variants": len(variant_effects),
        "embedding_dim": int(arrays["global_effects"].shape[1]) if len(variant_effects) > 0 else 0,
        "magnitude_stats": stats,
        "top_20_global": top_global[["gene", "rsid", "ref_aa", "alt_aa", "global_magnitude"]].to_dict("records"),
        "top_20_local": top_local[["gene", "rsid", "ref_aa", "alt_aa", "local_magnitude"]].to_dict("records"),
        "n_similar_pairs_above_0.5": len(similar),
    }
    with open(out / "landscape_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # --- Figures ---
    print("  Generating figures...")

    # 1. Magnitude distribution
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].hist(meta["global_magnitude"], bins=30, color="steelblue", edgecolor="white")
    axes[0].set_xlabel("Global effect magnitude")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Global embedding difference")

    axes[1].hist(meta["local_magnitude"], bins=30, color="darkorange", edgecolor="white")
    axes[1].set_xlabel("Local effect magnitude (±10 window)")
    axes[1].set_title("Local embedding difference")

    axes[2].hist(meta["log_likelihood_ratio"], bins=30, color="forestgreen", edgecolor="white")
    axes[2].set_xlabel("Log-likelihood ratio")
    axes[2].set_title("ESM-2 masked marginal LLR")

    plt.tight_layout()
    plt.savefig(fig_dir / "magnitude_distribution.png", dpi=150)
    plt.close()

    # 2. UMAP landscape
    if coords is not None:
        fig, ax = plt.subplots(figsize=(8, 8))
        scatter_color = meta["local_magnitude"].values
        sc = ax.scatter(
            coords[:, 0], coords[:, 1],
            c=scatter_color, cmap="viridis", s=20, alpha=0.7,
        )
        plt.colorbar(sc, ax=ax, label="Local effect magnitude")
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        ax.set_title("Variant Embedding Landscape (local effects)")
        plt.tight_layout()
        plt.savefig(fig_dir / "umap_landscape.png", dpi=150)
        plt.close()

    # 3. LLR vs embedding magnitude — the key comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    llr = meta["log_likelihood_ratio"].values
    for i, (mag_col, label, color) in enumerate([
        ("local_magnitude", "Local magnitude", "darkorange"),
        ("global_magnitude", "Global magnitude", "steelblue"),
    ]):
        mag = meta[mag_col].values
        axes[i].scatter(np.abs(llr), mag, s=15, alpha=0.5, color=color)
        corr = np.corrcoef(np.abs(llr), mag)[0, 1]
        axes[i].set_xlabel("|Log-likelihood ratio|")
        axes[i].set_ylabel(label)
        axes[i].set_title(f"{label} vs |LLR| (r={corr:.3f})")

    plt.tight_layout()
    plt.savefig(fig_dir / "llr_vs_magnitude.png", dpi=150)
    plt.close()

    print(f"\n  Results saved to: {out}")
    print(f"  Variants processed: {len(variant_effects)}")
    print(f"  Embedding dimension: {summary['embedding_dim']}")
    if len(similar) > 0:
        print(f"  Similar pairs (cosine > 0.5): {len(similar)}")
    print(f"  LLR-local correlation: {stats.get('corr_abs_llr_vs_local_magnitude', 'N/A'):.3f}")
    print(f"  LLR-global correlation: {stats.get('corr_abs_llr_vs_global_magnitude', 'N/A'):.3f}")

    return summary
