"""Step 3: Test whether P1 convergent clusters map to physically interacting proteins in STRING."""

import os
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from collections import defaultdict

from .variant_mapping import INDIVIDUALS, SUPERPOP


def build_clusters_from_pairs(similar_pairs_df, min_size=3):
    """Reconstruct convergent clusters using greedy clustering from similar_pairs."""
    # Build adjacency: gene -> set of similar genes
    adj = defaultdict(set)
    for _, row in similar_pairs_df.iterrows():
        g1, g2 = row['gene_1'], row['gene_2']
        if not isinstance(g1, str) or not isinstance(g2, str):
            continue
        adj[g1].add(g2)
        adj[g2].add(g1)

    all_genes = set(adj.keys())
    assigned = set()
    clusters = []

    # Greedy: for each unassigned gene, try to grow a cluster
    for seed in sorted(all_genes):
        if seed in assigned:
            continue
        cluster = {seed}
        candidates = adj[seed] - assigned
        for cand in sorted(candidates):
            # Check if cand is similar to ALL current cluster members
            if all(cand in adj[member] for member in cluster):
                cluster.add(cand)
        if len(cluster) >= min_size:
            clusters.append(cluster)
            assigned.update(cluster)

    return clusters


def count_string_edges(gene_set, gene_mapping, graph):
    """Count how many gene pairs in gene_set have STRING edges."""
    string_ids = []
    for g in gene_set:
        if g in gene_mapping:
            string_ids.append(gene_mapping[g])
    n_edges = 0
    for i in range(len(string_ids)):
        for j in range(i + 1, len(string_ids)):
            if graph.has_edge(string_ids[i], string_ids[j]):
                n_edges += 1
    return n_edges, len(string_ids)


def run_string_enrichment(data_dir, graph, gene_mapping):
    """Run STRING enrichment analysis for all individuals."""
    p1_dir = os.path.join(data_dir, 'results', 'p1_1kgp_multi')
    p2_dir = os.path.join(data_dir, 'results', 'p2_network')
    fig_dir = os.path.join(p2_dir, 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    rng = np.random.RandomState(42)
    n_permutations = 1000
    all_results = []
    per_individual = []

    for label in INDIVIDUALS:
        print(f"\n  {label}: Analysing STRING enrichment of convergent clusters...")
        ind_dir = os.path.join(p1_dir, label)
        similar_pairs = pd.read_csv(os.path.join(ind_dir, 'similar_pairs.csv'))
        meta = pd.read_csv(os.path.join(ind_dir, 'variant_metadata.csv'))

        # Get all mapped variant genes for this individual (for null sampling)
        all_variant_genes = [g for g in meta['gene'].unique() if g in gene_mapping]

        # Build clusters
        clusters = build_clusters_from_pairs(similar_pairs)
        print(f"    Clusters found: {len(clusters)}, sizes: {[len(c) for c in clusters[:10]]}...")

        cluster_results = []
        for ci, cluster in enumerate(clusters):
            genes = list(cluster)
            obs_edges, n_mapped = count_string_edges(genes, gene_mapping, graph)
            cluster_size = len(genes)

            # Null: random gene sets of same size from this individual's mapped genes
            null_edges = []
            for _ in range(n_permutations):
                if len(all_variant_genes) >= cluster_size:
                    rand_genes = rng.choice(all_variant_genes, size=cluster_size, replace=False)
                    ne, _ = count_string_edges(rand_genes, gene_mapping, graph)
                    null_edges.append(ne)
                else:
                    null_edges.append(0)
            mean_expected = np.mean(null_edges) if null_edges else 0
            enrichment = obs_edges / mean_expected if mean_expected > 0 else (float('inf') if obs_edges > 0 else 1.0)
            p_val = np.mean([ne >= obs_edges for ne in null_edges]) if null_edges else 1.0

            cluster_results.append({
                'individual': label,
                'cluster_idx': ci,
                'cluster_size': cluster_size,
                'n_mapped': n_mapped,
                'observed_edges': obs_edges,
                'expected_edges': mean_expected,
                'enrichment_ratio': enrichment,
                'p_value': p_val,
            })

        if cluster_results:
            cr_df = pd.DataFrame(cluster_results)
            mean_obs = cr_df['observed_edges'].mean()
            mean_exp = cr_df['expected_edges'].mean()
            mean_enrich = cr_df['enrichment_ratio'].replace([np.inf], np.nan).mean()
            frac_enriched = (cr_df['enrichment_ratio'] > 1.5).mean()

            per_individual.append({
                'individual': label,
                'superpop': SUPERPOP[label],
                'n_clusters': len(clusters),
                'mean_cluster_size': cr_df['cluster_size'].mean(),
                'mean_observed_edges': mean_obs,
                'mean_expected_edges': mean_exp,
                'mean_enrichment_ratio': mean_enrich,
                'frac_enriched_gt_1_5': frac_enriched,
            })
            all_results.extend(cluster_results)
            print(f"    Mean obs edges: {mean_obs:.2f}, Mean exp edges: {mean_exp:.2f}, "
                  f"Enrichment: {mean_enrich:.2f}, Frac enriched>1.5: {frac_enriched:.2f}")

    # Save results
    results_df = pd.DataFrame(all_results)
    results_path = os.path.join(p2_dir, 'string_enrichment_results.csv')
    results_df.to_csv(results_path, index=False)
    print(f"\n  Results saved: {results_path}")

    per_ind_df = pd.DataFrame(per_individual)

    # Overall
    overall_enrich = results_df['enrichment_ratio'].replace([np.inf], np.nan).mean()
    overall_pval = results_df['p_value'].mean()

    # Figure: grouped bar chart
    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(INDIVIDUALS))
    width = 0.35
    obs_vals = per_ind_df.set_index('individual').loc[INDIVIDUALS, 'mean_observed_edges'].values
    exp_vals = per_ind_df.set_index('individual').loc[INDIVIDUALS, 'mean_expected_edges'].values
    ax.bar(x - width / 2, obs_vals, width, label='Observed STRING edges', color='#2196F3')
    ax.bar(x + width / 2, exp_vals, width, label='Expected (random)', color='#BDBDBD')
    ax.set_xlabel('Individual')
    ax.set_ylabel('Mean STRING edges per cluster')
    ax.set_title('STRING Interaction Enrichment of Convergent Clusters')
    ax.set_xticks(x)
    ax.set_xticklabels(INDIVIDUALS, rotation=45, ha='right')
    ax.legend()
    ax.annotate(f'Overall enrichment: {overall_enrich:.2f}x\nMean p-value: {overall_pval:.4f}',
                xy=(0.98, 0.95), xycoords='axes fraction', ha='right', va='top',
                fontsize=10, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    plt.tight_layout()
    fig_path = os.path.join(fig_dir, 'string_enrichment.png')
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"  Figure saved: {fig_path}")

    # Summary
    enriched_str = "ARE" if overall_enrich > 1.5 else "are NOT"
    print(f"\n  === STRING Enrichment Summary ===")
    print(f"  Convergent clusters {enriched_str} enriched for STRING interactions "
          f"(enrichment ratio = {overall_enrich:.2f}, mean p = {overall_pval:.4f})")

    return results_df, per_ind_df
