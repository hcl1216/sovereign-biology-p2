"""Steps 7-9: Pathway perturbation analysis, scalar vs vector comparison, and directional analysis."""

import os
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from .variant_mapping import INDIVIDUALS, SUPERPOP


def compute_pathway_perturbation(data_dir, pathways, gene_mapping, node_list):
    """Step 7: Aggregate propagated vectors by Reactome pathway for each individual."""
    p2_dir = os.path.join(data_dir, 'results', 'p2_network')
    fig_dir = os.path.join(p2_dir, 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    node_idx = {node: i for i, node in enumerate(node_list)}
    # Reverse mapping: STRING_id -> gene_symbol
    string_to_gene = {v: k for k, v in gene_mapping.items()}

    all_pathway_results = []

    for label in INDIVIDUALS:
        print(f"\n  {label}: Computing pathway perturbation...")
        ind_dir = os.path.join(p2_dir, label)

        # Load propagated data
        prop_vectors = np.load(os.path.join(ind_dir, 'propagated_vectors.npy'))
        prop_scalars = np.load(os.path.join(ind_dir, 'propagated_scalars.npy'))

        # Load initial vectors to know which nodes have direct variants
        with open(os.path.join(ind_dir, 'initial_vectors.pkl'), 'rb') as f:
            initial = pickle.load(f)
        direct_variant_nodes = set(initial.keys())

        pathway_rows = []
        for pid, pinfo in pathways.items():
            pname = pinfo['name']
            pgenes = pinfo['genes']

            # Map pathway genes to node indices
            indices = []
            n_direct = 0
            for gene in pgenes:
                if gene in gene_mapping:
                    sid = gene_mapping[gene]
                    if sid in node_idx:
                        indices.append(node_idx[sid])
                        if sid in direct_variant_nodes:
                            n_direct += 1

            if len(indices) < 2:
                continue

            # Vector pathway analysis
            pathway_vectors = prop_vectors[indices]  # n_genes x 480
            pathway_vector_sum = pathway_vectors.sum(axis=0)  # 480-d
            pathway_magnitude = np.linalg.norm(pathway_vector_sum)
            pathway_mean_magnitude = pathway_magnitude / np.sqrt(len(indices))

            # Scalar pathway analysis
            pathway_scalar_sum = prop_scalars[indices].sum()

            pathway_rows.append({
                'pathway_id': pid,
                'pathway_name': pname,
                'n_genes': len(indices),
                'n_genes_with_direct_variant': n_direct,
                'pathway_magnitude': pathway_magnitude,
                'pathway_mean_magnitude': pathway_mean_magnitude,
                'scalar_pathway_score': pathway_scalar_sum,
                'individual': label,
            })

        pdf = pd.DataFrame(pathway_rows)
        pdf['rank_vector'] = pdf['pathway_mean_magnitude'].rank(ascending=False).astype(int)
        pdf['rank_scalar'] = pdf['scalar_pathway_score'].rank(ascending=False).astype(int)
        pdf.to_csv(os.path.join(ind_dir, 'pathway_perturbation.csv'), index=False)
        all_pathway_results.append(pdf)
        print(f"    Pathways analysed: {len(pdf)}")

    all_df = pd.concat(all_pathway_results, ignore_index=True)

    # Heatmap: top 30 pathways by mean magnitude across individuals
    print("\n  Creating pathway heatmap...")
    mean_mag = all_df.groupby('pathway_id')['pathway_mean_magnitude'].mean().nlargest(30)
    top_pids = mean_mag.index.tolist()
    top_names = {pid: pathways[pid]['name'] for pid in top_pids if pid in pathways}

    heatmap_data = pd.DataFrame(index=INDIVIDUALS, columns=top_pids, dtype=float)
    for label in INDIVIDUALS:
        ind_df = all_df[all_df['individual'] == label].set_index('pathway_id')
        for pid in top_pids:
            if pid in ind_df.index:
                heatmap_data.loc[label, pid] = ind_df.loc[pid, 'pathway_mean_magnitude']
            else:
                heatmap_data.loc[label, pid] = 0.0

    heatmap_data = heatmap_data.astype(float)
    # Rename columns to pathway names (truncated)
    col_names = [top_names.get(pid, pid)[:40] for pid in top_pids]
    heatmap_data.columns = col_names

    fig, ax = plt.subplots(figsize=(16, 10))
    sns.clustermap(heatmap_data, cmap='YlOrRd', figsize=(16, 10),
                   xticklabels=True, yticklabels=True,
                   linewidths=0.5)
    plt.savefig(os.path.join(fig_dir, 'pathway_heatmap.png'), dpi=300, bbox_inches='tight')
    plt.close('all')
    print(f"  Heatmap saved.")

    # Report top 5 per individual
    print("\n  === Top 5 Pathways per Individual (Vector-based) ===")
    for label in INDIVIDUALS:
        ind_df = all_df[all_df['individual'] == label].nlargest(5, 'pathway_mean_magnitude')
        print(f"\n  {label}:")
        for _, row in ind_df.iterrows():
            print(f"    {row['pathway_name'][:60]:60s}  mag={row['pathway_mean_magnitude']:.4f}")

    return all_df


def scalar_vs_vector_comparison(data_dir, all_pathway_df):
    """Step 8: Compare scalar vs vector pathway rankings."""
    p2_dir = os.path.join(data_dir, 'results', 'p2_network')
    fig_dir = os.path.join(p2_dir, 'figures')

    comparison_rows = []
    all_scatter_data = []

    for label in INDIVIDUALS:
        ind_df = all_pathway_df[all_pathway_df['individual'] == label].copy()
        if len(ind_df) < 10:
            continue

        rho, pval = stats.spearmanr(ind_df['rank_vector'], ind_df['rank_scalar'])

        # Vector-specific: top 20 vector but NOT top 50 scalar
        vector_top20 = set(ind_df.nsmallest(20, 'rank_vector')['pathway_id'])
        scalar_top50 = set(ind_df.nsmallest(50, 'rank_scalar')['pathway_id'])
        scalar_top20 = set(ind_df.nsmallest(20, 'rank_scalar')['pathway_id'])
        vector_top50 = set(ind_df.nsmallest(50, 'rank_vector')['pathway_id'])

        vector_specific = vector_top20 - scalar_top50
        scalar_specific = scalar_top20 - vector_top50

        comparison_rows.append({
            'individual': label,
            'superpop': SUPERPOP[label],
            'spearman_rho': rho,
            'spearman_pval': pval,
            'n_vector_specific': len(vector_specific),
            'n_scalar_specific': len(scalar_specific),
        })

        # For scatter plot
        for _, row in ind_df.iterrows():
            pid = row['pathway_id']
            cat = 'neither'
            if pid in vector_top20 and pid in scalar_top20:
                cat = 'concordant'
            elif pid in vector_specific:
                cat = 'vector-specific'
            elif pid in scalar_specific:
                cat = 'scalar-specific'
            all_scatter_data.append({
                'rank_vector': row['rank_vector'],
                'rank_scalar': row['rank_scalar'],
                'category': cat,
                'individual': label,
            })

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(os.path.join(p2_dir, 'scalar_vs_vector_comparison.csv'), index=False)

    mean_rho = comp_df['spearman_rho'].mean()
    print(f"\n  === Scalar vs Vector Comparison ===")
    print(f"  Mean Spearman correlation between vector and scalar pathway rankings: rho = {mean_rho:.4f}")
    print(comp_df[['individual', 'spearman_rho', 'n_vector_specific', 'n_scalar_specific']].to_string(index=False))

    if mean_rho < 0.6:
        print(f"\n  rho = {mean_rho:.3f} < 0.6: STRONG directional signal -- vectors find substantially different pathways")
    elif mean_rho < 0.85:
        print(f"\n  rho = {mean_rho:.3f} in [0.6, 0.85]: MODERATE directional signal -- vectors rerank pathways significantly")
    else:
        print(f"\n  rho = {mean_rho:.3f} > 0.85: WEAK directional signal -- vectors and scalars find similar pathways")

    # Vector-specific pathways across individuals
    print(f"\n  Vector-specific pathways (top-20 vector, NOT top-50 scalar):")
    for _, row in comp_df.iterrows():
        if row['n_vector_specific'] > 0:
            ind_df = all_pathway_df[all_pathway_df['individual'] == row['individual']]
            vector_top20 = set(ind_df.nsmallest(20, 'rank_vector')['pathway_id'])
            scalar_top50 = set(ind_df.nsmallest(50, 'rank_scalar')['pathway_id'])
            vs = vector_top20 - scalar_top50
            for pid in vs:
                prow = ind_df[ind_df['pathway_id'] == pid].iloc[0]
                print(f"    {row['individual']}: {prow['pathway_name'][:60]} (vec_rank={prow['rank_vector']}, "
                      f"scalar_rank={prow['rank_scalar']})")

    # Scatter plot
    scatter_df = pd.DataFrame(all_scatter_data)
    colors = {'concordant': '#4CAF50', 'vector-specific': '#2196F3',
              'scalar-specific': '#FF5722', 'neither': '#BDBDBD'}
    fig, ax = plt.subplots(figsize=(10, 10))
    for cat in ['neither', 'concordant', 'vector-specific', 'scalar-specific']:
        subset = scatter_df[scatter_df['category'] == cat]
        ax.scatter(subset['rank_vector'], subset['rank_scalar'],
                   c=colors[cat], alpha=0.3, s=10, label=cat)
    ax.set_xlabel('Vector rank')
    ax.set_ylabel('Scalar rank')
    ax.set_title(f'Scalar vs Vector Pathway Rankings (mean rho = {mean_rho:.3f})')
    ax.plot([0, scatter_df['rank_vector'].max()], [0, scatter_df['rank_scalar'].max()],
            'k--', alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'scalar_vs_vector_scatter.png'), dpi=300)
    plt.close()
    print(f"  Scatter plot saved.")

    return comp_df, mean_rho


def directional_analysis(data_dir, all_pathway_df, pathways, gene_mapping, node_list):
    """Step 9: Analyse directional structure across individuals for top pathways."""
    p2_dir = os.path.join(data_dir, 'results', 'p2_network')
    fig_dir = os.path.join(p2_dir, 'figures')
    node_idx = {node: i for i, node in enumerate(node_list)}

    # Top 10 pathways by mean perturbation
    mean_mag = all_pathway_df.groupby('pathway_id')['pathway_mean_magnitude'].mean()
    top10_pids = mean_mag.nlargest(10).index.tolist()

    rng = np.random.RandomState(42)
    n_perms = 1000
    pop_labels = [SUPERPOP[ind] for ind in INDIVIDUALS]

    results = []
    pathway_cos_matrices = {}

    for pid in top10_pids:
        pinfo = pathways.get(pid, {})
        pname = pinfo.get('name', pid)
        pgenes = pinfo.get('genes', set())

        # Get pathway node indices
        indices = []
        for gene in pgenes:
            if gene in gene_mapping:
                sid = gene_mapping[gene]
                if sid in node_idx:
                    indices.append(node_idx[sid])
        if len(indices) < 2:
            continue

        # Get pathway vector for each individual
        ind_vectors = []
        for label in INDIVIDUALS:
            ind_dir = os.path.join(p2_dir, label)
            prop_vectors = np.load(os.path.join(ind_dir, 'propagated_vectors.npy'))
            pathway_vec = prop_vectors[indices].sum(axis=0)
            ind_vectors.append(pathway_vec)
        ind_vectors = np.array(ind_vectors)  # 10 x 480

        # Cosine similarity matrix
        norms = np.linalg.norm(ind_vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normed = ind_vectors / norms
        cos_matrix = normed @ normed.T  # 10 x 10

        pathway_cos_matrices[pid] = (pname, cos_matrix)

        # Within vs between population similarity
        within_sims = []
        between_sims = []
        for i in range(10):
            for j in range(i + 1, 10):
                if pop_labels[i] == pop_labels[j]:
                    within_sims.append(cos_matrix[i, j])
                else:
                    between_sims.append(cos_matrix[i, j])

        mean_within = np.mean(within_sims) if within_sims else 0
        mean_between = np.mean(between_sims) if between_sims else 0
        mean_all = np.mean(cos_matrix[np.triu_indices(10, k=1)])

        # Permutation test
        obs_diff = mean_within - mean_between
        perm_diffs = []
        for _ in range(n_perms):
            perm_labels = rng.permutation(pop_labels)
            w, b = [], []
            for i in range(10):
                for j in range(i + 1, 10):
                    if perm_labels[i] == perm_labels[j]:
                        w.append(cos_matrix[i, j])
                    else:
                        b.append(cos_matrix[i, j])
            perm_diffs.append(np.mean(w) - np.mean(b))
        perm_pval = np.mean([d >= obs_diff for d in perm_diffs])

        results.append({
            'pathway_id': pid,
            'pathway_name': pname,
            'mean_within_pop_cosine': mean_within,
            'mean_between_pop_cosine': mean_between,
            'mean_all_cosine': mean_all,
            'within_minus_between': obs_diff,
            'perm_pvalue': perm_pval,
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(p2_dir, 'directional_analysis_results.csv'), index=False)

    print(f"\n  === Directional Analysis (Top 10 Pathways) ===")
    for _, row in results_df.iterrows():
        name = row['pathway_name'][:50]
        within = row['mean_within_pop_cosine']
        between = row['mean_between_pop_cosine']
        mean_all = row['mean_all_cosine']
        p = row['perm_pvalue']
        if mean_all > 0.8:
            tag = "CONSERVED direction"
        elif within > between + 0.1 and p < 0.05:
            tag = "POPULATION-STRUCTURED"
        elif mean_all < 0.3:
            tag = "INDIVIDUAL-SPECIFIC"
        else:
            tag = "mixed"
        print(f"    {name:50s} within={within:.3f} between={between:.3f} all={mean_all:.3f} p={p:.3f} [{tag}]")

    # Heatmap figure for top 3 pathways
    top3_pids = results_df.nlargest(3, 'mean_all_cosine')['pathway_id'].tolist()
    if not top3_pids:
        top3_pids = list(pathway_cos_matrices.keys())[:3]

    fig, axes = plt.subplots(1, min(3, len(top3_pids)), figsize=(18, 6))
    if len(top3_pids) == 1:
        axes = [axes]

    pop_order = ['AFR_1', 'AFR_2', 'AMR_1', 'AMR_2', 'EAS_1', 'EAS_2',
                 'EUR_1', 'EUR_2', 'SAS_1', 'SAS_2']
    reorder = [INDIVIDUALS.index(ind) for ind in pop_order]

    for ax_i, pid in enumerate(top3_pids[:3]):
        pname, cos_mat = pathway_cos_matrices[pid]
        # Reorder by superpopulation
        reordered = cos_mat[np.ix_(reorder, reorder)]
        im = axes[ax_i].imshow(reordered, cmap='RdBu_r', vmin=-1, vmax=1, aspect='equal')
        axes[ax_i].set_title(pname[:35], fontsize=9)
        axes[ax_i].set_xticks(range(10))
        axes[ax_i].set_xticklabels(pop_order, rotation=90, fontsize=7)
        axes[ax_i].set_yticks(range(10))
        axes[ax_i].set_yticklabels(pop_order, fontsize=7)

        # Add population blocks
        for start, end in [(0, 2), (2, 4), (4, 6), (6, 8), (8, 10)]:
            rect = plt.Rectangle((start - 0.5, start - 0.5), end - start, end - start,
                                 fill=False, edgecolor='black', linewidth=1.5)
            axes[ax_i].add_patch(rect)

    fig.colorbar(im, ax=axes, shrink=0.6, label='Cosine similarity')
    plt.suptitle('Pathway Perturbation Direction: Individual Similarity', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'pathway_direction_heatmaps.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Direction heatmaps saved.")

    return results_df
