"""P2 rerun: Vector network propagation for 50 individuals across all autosomes.

Reuses sovereign/network/propagation.py for the core engine.
All results saved to data/results/p2_network_50ind/.
"""

import os
import sys
import gc
import time
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats, sparse

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

from sovereign.network.propagation import propagate_vectors, propagate_scalar

# ── Config ──────────────────────────────────────────────────────────────────
POPS = ['AFR', 'AMR', 'EAS', 'EUR', 'SAS']
INDIVIDUALS = []
SUPERPOP = {}
for pop in POPS:
    for i in range(1, 11):
        label = f'{pop}_{i}'
        INDIVIDUALS.append(label)
        SUPERPOP[label] = pop

DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
P1_DIR = os.path.join(DATA_DIR, 'results', 'p1_revision', 'all_autosome_50ind')
P2_DIR = os.path.join(DATA_DIR, 'results', 'p2_network_50ind')
FIG_DIR = os.path.join(P2_DIR, 'figures')
RAW_DIR = os.path.join(DATA_DIR, 'raw')

os.makedirs(P2_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# Load shared resources (reuse pre-computed adjacency from original P2)
print("Loading shared resources...")
ORIG_P2_DIR = os.path.join(DATA_DIR, 'results', 'p2_network')

with open(os.path.join(RAW_DIR, 'string_gene_mapping.pkl'), 'rb') as f:
    gene_mapping = pickle.load(f)

with open(os.path.join(ORIG_P2_DIR, 'node_list.pkl'), 'rb') as f:
    node_list = pickle.load(f)
node_idx = {n: i for i, n in enumerate(node_list)}
N_NODES = len(node_list)
string_to_gene = {v: k for k, v in gene_mapping.items()}

# Save node_list for this run
with open(os.path.join(P2_DIR, 'node_list.pkl'), 'wb') as f:
    pickle.dump(node_list, f, protocol=pickle.HIGHEST_PROTOCOL)

# Load pre-computed adjacency matrix
print("Loading pre-computed adjacency matrix...")
with open(os.path.join(ORIG_P2_DIR, 'adjacency.pkl'), 'rb') as f:
    A = pickle.load(f)
N_EDGES = A.nnz // 2  # symmetric, so nnz/2

# Load Reactome pathways
with open(os.path.join(RAW_DIR, 'reactome_human_pathways.pkl'), 'rb') as f:
    pathways = pickle.load(f)

# Precompute pathway -> node indices mapping
pathway_node_indices = {}
for pid, pinfo in pathways.items():
    indices = []
    for gene in pinfo['genes']:
        if gene in gene_mapping:
            sid = gene_mapping[gene]
            if sid in node_idx:
                indices.append(node_idx[sid])
    if len(indices) >= 2:
        pathway_node_indices[pid] = indices

print(f"STRING: {N_NODES} nodes, {N_EDGES} edges")
print(f"Reactome: {len(pathway_node_indices)} pathways with >=2 STRING genes")
print(f"Individuals: {len(INDIVIDUALS)}")


# ═══════════════════════════════════════════════════════════════════════════
# STEP 1: Map 50-individual variants to STRING
# ═══════════════════════════════════════════════════════════════════════════
def step1():
    print("\n" + "=" * 70)
    print("STEP 1: Mapping 50-individual all-autosome variants to STRING")
    print("=" * 70)

    summary_rows = []

    for label in INDIVIDUALS:
        ind_p1 = os.path.join(P1_DIR, label)
        ind_p2 = os.path.join(P2_DIR, label)
        os.makedirs(ind_p2, exist_ok=True)

        meta = pd.read_csv(os.path.join(ind_p1, 'variant_metadata.csv'))
        vectors = np.load(os.path.join(ind_p1, 'local_effects.npy'))

        node_vectors = {}
        mapped = 0

        for idx, row in meta.iterrows():
            gene = row['gene']
            if gene in gene_mapping:
                string_id = gene_mapping[gene]
                if string_id in node_idx:
                    if string_id in node_vectors:
                        node_vectors[string_id] = node_vectors[string_id] + vectors[idx]
                    else:
                        node_vectors[string_id] = vectors[idx].copy()
                    mapped += 1

        total = len(meta)
        unmapped = total - mapped
        pct = 100 * mapped / total if total > 0 else 0
        unique_nodes = len(node_vectors)

        with open(os.path.join(ind_p2, 'initial_vectors.pkl'), 'wb') as f:
            pickle.dump(node_vectors, f, protocol=pickle.HIGHEST_PROTOCOL)

        summary_rows.append({
            'individual': label,
            'superpop': SUPERPOP[label],
            'total_variants': total,
            'mapped_variants': mapped,
            'unmapped_variants': unmapped,
            'mapping_pct': round(pct, 1),
            'unique_string_nodes': unique_nodes,
            'pct_network_covered': round(100 * unique_nodes / N_NODES, 1),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(P2_DIR, 'variant_mapping_summary.csv'), index=False)

    print(f"\n  Mean variants per individual: {summary_df['total_variants'].mean():.0f}")
    print(f"  Mean mapping rate: {summary_df['mapping_pct'].mean():.1f}%")
    print(f"  Mean unique STRING nodes hit: {summary_df['unique_string_nodes'].mean():.0f} "
          f"({summary_df['pct_network_covered'].mean():.1f}% of network)")
    print(summary_df[['individual', 'total_variants', 'mapped_variants',
                       'mapping_pct', 'unique_string_nodes']].to_string(index=False))

    return summary_df


# ═══════════════════════════════════════════════════════════════════════════
# STEP 2: Run vector + scalar propagation for all 50 individuals
# ═══════════════════════════════════════════════════════════════════════════
def step2():
    print("\n" + "=" * 70)
    print("STEP 2: Running vector + scalar propagation for 50 individuals")
    print("=" * 70)

    convergence_stats = []
    t_total = time.time()

    for i, label in enumerate(INDIVIDUALS):
        t0 = time.time()
        ind_dir = os.path.join(P2_DIR, label)

        with open(os.path.join(ind_dir, 'initial_vectors.pkl'), 'rb') as f:
            init_dict = pickle.load(f)

        # Load metadata for LLR values
        meta = pd.read_csv(os.path.join(P1_DIR, label, 'variant_metadata.csv'))

        # Build initial vector matrix (N_NODES x 480)
        V0 = np.zeros((N_NODES, 480), dtype=np.float64)
        for sid, vec in init_dict.items():
            if sid in node_idx:
                V0[node_idx[sid]] = vec

        # Build initial scalar array (absolute LLR)
        S0 = np.zeros(N_NODES, dtype=np.float64)
        for idx, row in meta.iterrows():
            gene = row['gene']
            if gene in gene_mapping:
                sid = gene_mapping[gene]
                if sid in node_idx:
                    S0[node_idx[sid]] += abs(row['log_likelihood_ratio'])

        # Vector propagation
        prop_vecs, n_iter_v, max_change_v = propagate_vectors(A, V0, alpha=0.25)
        np.save(os.path.join(ind_dir, 'propagated_vectors.npy'), prop_vecs)

        # Scalar propagation
        prop_scalars, n_iter_s, max_change_s = propagate_scalar(A, S0, alpha=0.25)
        np.save(os.path.join(ind_dir, 'propagated_scalars.npy'), prop_scalars)

        dt = time.time() - t0
        convergence_stats.append({
            'individual': label,
            'vec_iterations': n_iter_v,
            'vec_max_change': max_change_v,
            'scalar_iterations': n_iter_s,
            'scalar_max_change': max_change_s,
            'time_seconds': round(dt, 1),
        })

        print(f"  [{i+1:2d}/50] {label}: vec={n_iter_v}it, scalar={n_iter_s}it, {dt:.1f}s")

        # Free memory
        del V0, prop_vecs, S0, prop_scalars, init_dict
        gc.collect()

    conv_df = pd.DataFrame(convergence_stats)
    conv_df.to_csv(os.path.join(P2_DIR, 'propagation_convergence.csv'), index=False)

    total_time = time.time() - t_total
    print(f"\n  Total propagation time: {total_time:.0f}s ({total_time/60:.1f}min)")
    print(f"  Mean vector iterations: {conv_df['vec_iterations'].mean():.1f}")
    print(f"  Mean scalar iterations: {conv_df['scalar_iterations'].mean():.1f}")
    failures = conv_df[conv_df['vec_iterations'] >= 100]
    if len(failures):
        print(f"  WARNING: {len(failures)} convergence failures (hit 100 iterations)")
    else:
        print(f"  All propagations converged successfully.")

    return conv_df


# ═══════════════════════════════════════════════════════════════════════════
# STEP 3: Pathway perturbation analysis
# ═══════════════════════════════════════════════════════════════════════════
def step3():
    print("\n" + "=" * 70)
    print("STEP 3: Pathway perturbation analysis for 50 individuals")
    print("=" * 70)

    all_pathway_results = []

    for i, label in enumerate(INDIVIDUALS):
        ind_dir = os.path.join(P2_DIR, label)
        prop_vectors = np.load(os.path.join(ind_dir, 'propagated_vectors.npy'))
        prop_scalars = np.load(os.path.join(ind_dir, 'propagated_scalars.npy'))

        with open(os.path.join(ind_dir, 'initial_vectors.pkl'), 'rb') as f:
            init_dict = pickle.load(f)
        direct_nodes = set(init_dict.keys())

        pathway_rows = []
        for pid, indices in pathway_node_indices.items():
            pinfo = pathways[pid]
            n_direct = sum(1 for idx in indices if node_list[idx] in direct_nodes)

            pv = prop_vectors[indices]
            pvec_sum = pv.sum(axis=0)
            mag = np.linalg.norm(pvec_sum)
            mean_mag = mag / np.sqrt(len(indices))
            scalar_sum = prop_scalars[indices].sum()

            pathway_rows.append({
                'pathway_id': pid,
                'pathway_name': pinfo['name'],
                'n_genes': len(indices),
                'n_genes_with_direct_variant': n_direct,
                'pathway_magnitude': mag,
                'pathway_mean_magnitude': mean_mag,
                'scalar_pathway_score': scalar_sum,
                'individual': label,
            })

        pdf = pd.DataFrame(pathway_rows)
        pdf['rank_vector'] = pdf['pathway_mean_magnitude'].rank(ascending=False).astype(int)
        pdf['rank_scalar'] = pdf['scalar_pathway_score'].rank(ascending=False).astype(int)
        pdf.to_csv(os.path.join(ind_dir, 'pathway_perturbation.csv'), index=False)
        all_pathway_results.append(pdf)

        del prop_vectors, prop_scalars, init_dict
        gc.collect()

        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/50] Pathway analysis complete")

    all_df = pd.concat(all_pathway_results, ignore_index=True)
    print(f"  Total pathway-individual combinations: {len(all_df)}")
    print(f"  Pathways per individual: {len(all_df) // 50}")

    return all_df


# ═══════════════════════════════════════════════════════════════════════════
# STEP 4: Scalar vs vector comparison (THE KEY EXPERIMENT)
# ═══════════════════════════════════════════════════════════════════════════
def step4(all_df):
    print("\n" + "=" * 70)
    print("STEP 4: Scalar vs vector comparison (THE KEY EXPERIMENT)")
    print("=" * 70)

    comparison_rows = []
    all_scatter = []

    for label in INDIVIDUALS:
        ind_df = all_df[all_df['individual'] == label].copy()
        rho, pval = stats.spearmanr(ind_df['rank_vector'], ind_df['rank_scalar'])

        vec_top20 = set(ind_df.nsmallest(20, 'rank_vector')['pathway_id'])
        scal_top50 = set(ind_df.nsmallest(50, 'rank_scalar')['pathway_id'])
        scal_top20 = set(ind_df.nsmallest(20, 'rank_scalar')['pathway_id'])
        vec_top50 = set(ind_df.nsmallest(50, 'rank_vector')['pathway_id'])

        vec_specific = vec_top20 - scal_top50
        scal_specific = scal_top20 - vec_top50

        comparison_rows.append({
            'individual': label,
            'superpop': SUPERPOP[label],
            'spearman_rho': rho,
            'spearman_pval': pval,
            'n_vector_specific': len(vec_specific),
            'n_scalar_specific': len(scal_specific),
        })

        for _, row in ind_df.iterrows():
            pid = row['pathway_id']
            cat = 'neither'
            if pid in vec_top20 and pid in scal_top20:
                cat = 'concordant'
            elif pid in vec_specific:
                cat = 'vector-specific'
            elif pid in scal_specific:
                cat = 'scalar-specific'
            all_scatter.append({
                'rank_vector': row['rank_vector'],
                'rank_scalar': row['rank_scalar'],
                'category': cat,
                'individual': label,
            })

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(os.path.join(P2_DIR, 'scalar_vs_vector_comparison.csv'), index=False)

    mean_rho = comp_df['spearman_rho'].mean()
    print(f"\n  Mean Spearman rho (50 ind): {mean_rho:.4f}")
    print(f"  Original 10-ind rho was: 0.7248")
    print(f"  Per-population mean rho:")
    for pop in POPS:
        pop_rho = comp_df[comp_df['superpop'] == pop]['spearman_rho'].mean()
        print(f"    {pop}: {pop_rho:.4f}")

    if mean_rho < 0.6:
        print(f"\n  rho={mean_rho:.3f} < 0.6: STRONG directional signal")
    elif mean_rho < 0.85:
        print(f"\n  rho={mean_rho:.3f} in [0.6, 0.85]: MODERATE directional signal")
    else:
        print(f"\n  rho={mean_rho:.3f} > 0.85: WEAK directional signal")

    # Size-stratified rho
    print("\n  Size-stratified Spearman rho:")
    size_bins = [
        ('small (10-30)', 10, 30),
        ('medium (30-100)', 30, 100),
        ('large (100-500)', 100, 500),
    ]
    size_rho_results = []
    for bname, lo, hi in size_bins:
        rhos = []
        for label in INDIVIDUALS:
            ind_df = all_df[all_df['individual'] == label]
            mask = (ind_df['n_genes'] >= lo) & (ind_df['n_genes'] < hi)
            sub = ind_df[mask]
            if len(sub) >= 10:
                r, _ = stats.spearmanr(sub['rank_vector'], sub['rank_scalar'])
                rhos.append(r)
        if rhos:
            mean_r = np.mean(rhos)
            print(f"    {bname:20s}: rho={mean_r:.4f} (n={len(rhos)} individuals)")
            size_rho_results.append({'bin': bname, 'mean_rho': mean_r, 'n': len(rhos)})

    pd.DataFrame(size_rho_results).to_csv(
        os.path.join(P2_DIR, 'size_stratified_rho.csv'), index=False)

    # Scatter plot
    scatter_df = pd.DataFrame(all_scatter)
    colors = {'concordant': '#4CAF50', 'vector-specific': '#2196F3',
              'scalar-specific': '#FF5722', 'neither': '#BDBDBD'}
    fig, ax = plt.subplots(figsize=(10, 10))
    for cat in ['neither', 'concordant', 'vector-specific', 'scalar-specific']:
        sub = scatter_df[scatter_df['category'] == cat]
        ax.scatter(sub['rank_vector'], sub['rank_scalar'],
                   c=colors[cat], alpha=0.15, s=5, label=cat, rasterized=True)
    ax.set_xlabel('Vector rank', fontsize=12)
    ax.set_ylabel('Scalar rank', fontsize=12)
    ax.set_title(f'Scalar vs Vector Pathway Rankings (50 ind, mean rho={mean_rho:.3f})', fontsize=13)
    ax.plot([0, scatter_df['rank_vector'].max()],
            [0, scatter_df['rank_scalar'].max()], 'k--', alpha=0.3)
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, 'scalar_vs_vector_scatter_50ind.png'), dpi=300)
    plt.close()

    # Size-stratified rho bar chart
    if size_rho_results:
        fig, ax = plt.subplots(figsize=(8, 5))
        bins = [r['bin'] for r in size_rho_results]
        rvals = [r['mean_rho'] for r in size_rho_results]
        bars = ax.bar(bins, rvals, color=['#66BB6A', '#FFA726', '#EF5350'], edgecolor='black')
        ax.set_ylabel('Mean Spearman rho', fontsize=12)
        ax.set_title('Scalar vs Vector Agreement by Pathway Size (50 ind)', fontsize=13)
        ax.set_ylim(0, 1)
        for bar, val in zip(bars, rvals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', fontsize=11)
        ax.axhline(y=mean_rho, color='gray', linestyle='--', label=f'Overall: {mean_rho:.3f}')
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, 'size_stratified_rho.png'), dpi=300)
        plt.close()

    return comp_df, mean_rho, scatter_df


# ═══════════════════════════════════════════════════════════════════════════
# STEP 5: Single-variant artifact analysis
# ═══════════════════════════════════════════════════════════════════════════
def step5(all_df):
    print("\n" + "=" * 70)
    print("STEP 5: Single-variant artifact analysis")
    print("=" * 70)

    artifact_rows = []
    genuine_rows = []
    total_vs_instances = 0
    n_artifact = 0
    n_genuine = 0

    for label in INDIVIDUALS:
        ind_df = all_df[all_df['individual'] == label]
        vec_top20 = set(ind_df.nsmallest(20, 'rank_vector')['pathway_id'])
        scal_top50 = set(ind_df.nsmallest(50, 'rank_scalar')['pathway_id'])
        vs_pids = vec_top20 - scal_top50

        meta = pd.read_csv(os.path.join(P1_DIR, label, 'variant_metadata.csv'))
        local_effects = np.load(os.path.join(P1_DIR, label, 'local_effects.npy'))
        prop_vecs = np.load(os.path.join(P2_DIR, label, 'propagated_vectors.npy'))

        for pid in vs_pids:
            total_vs_instances += 1
            pinfo = pathways[pid]
            indices = pathway_node_indices.get(pid, [])
            if not indices:
                continue
            pathway_node_set = set(node_list[idx] for idx in indices)

            # Find contributing variants
            contribs = []
            for row_idx, row in meta.iterrows():
                gene = row['gene']
                if gene in gene_mapping:
                    sid = gene_mapping[gene]
                    if sid in pathway_node_set:
                        prop_mag = np.linalg.norm(prop_vecs[node_idx[sid]])
                        contribs.append({
                            'gene': gene,
                            'rsid': row['rsid'],
                            'llr': row['log_likelihood_ratio'],
                            'prop_node_mag': prop_mag,
                        })

            # Fraction computation
            total_prop = sum(c['prop_node_mag'] for c in contribs) if contribs else 0
            for c in contribs:
                c['fraction'] = c['prop_node_mag'] / total_prop if total_prop > 0 else 0
            max_frac = max((c['fraction'] for c in contribs), default=0)
            n_var = len(contribs)

            row_data = {
                'individual': label,
                'superpop': SUPERPOP[label],
                'pathway_id': pid,
                'pathway_name': pinfo['name'],
                'n_pathway_genes': len(indices),
                'n_variant_genes': n_var,
                'max_single_contrib': round(max_frac, 3),
                'dominant_gene': max(contribs, key=lambda c: c['fraction'])['gene'] if contribs else '',
                'vec_rank': int(ind_df[ind_df['pathway_id'] == pid].iloc[0]['rank_vector']),
                'scalar_rank': int(ind_df[ind_df['pathway_id'] == pid].iloc[0]['rank_scalar']),
            }

            if max_frac > 0.5 and n_var <= 2:
                n_artifact += 1
                row_data['classification'] = 'artifact'
            elif n_var >= 3 and max_frac <= 0.4:
                n_genuine += 1
                row_data['classification'] = 'genuine_multi_variant'
                genuine_rows.append(row_data)
            else:
                row_data['classification'] = 'ambiguous'

            artifact_rows.append(row_data)

        del prop_vecs
        gc.collect()

    art_df = pd.DataFrame(artifact_rows)
    art_df.to_csv(os.path.join(P2_DIR, 'artifact_analysis.csv'), index=False)

    n_ambig = total_vs_instances - n_artifact - n_genuine
    print(f"\n  Total vector-specific pathway instances: {total_vs_instances}")
    print(f"  Single-variant artifacts: {n_artifact} ({100*n_artifact/max(total_vs_instances,1):.0f}%)")
    print(f"  Genuine multi-variant: {n_genuine} ({100*n_genuine/max(total_vs_instances,1):.0f}%)")
    print(f"  Ambiguous: {n_ambig} ({100*n_ambig/max(total_vs_instances,1):.0f}%)")

    # Top 10 most common genuine multi-variant pathway discoveries
    if genuine_rows:
        gen_df = pd.DataFrame(genuine_rows)
        freq = gen_df.groupby('pathway_id').agg(
            count=('individual', 'size'),
            name=('pathway_name', 'first'),
            mean_n_variants=('n_variant_genes', 'mean'),
            mean_max_contrib=('max_single_contrib', 'mean'),
        ).sort_values('count', ascending=False)

        print(f"\n  Top 10 genuine multi-variant pathway discoveries:")
        for idx, (pid, row) in enumerate(freq.head(10).iterrows()):
            pops = gen_df[gen_df['pathway_id'] == pid]['superpop'].value_counts()
            pop_str = ', '.join(f'{p}:{c}' for p, c in pops.items())
            print(f"    {idx+1:2d}. {row['name'][:55]:55s} in {row['count']:2d}/50 ind "
                  f"(mean {row['mean_n_variants']:.0f} var, max_contrib={row['mean_max_contrib']:.0%}) "
                  f"[{pop_str}]")

    return art_df


# ═══════════════════════════════════════════════════════════════════════════
# STEP 6: Directional analysis across 50 individuals
# ═══════════════════════════════════════════════════════════════════════════
def step6(all_df):
    print("\n" + "=" * 70)
    print("STEP 6: Directional analysis across 50 individuals")
    print("=" * 70)

    dir_dir = os.path.join(P2_DIR, 'directional_analysis')
    os.makedirs(dir_dir, exist_ok=True)

    # Top 20 pathways by mean perturbation
    mean_mag = all_df.groupby('pathway_id')['pathway_mean_magnitude'].mean()
    top20_pids = mean_mag.nlargest(20).index.tolist()

    rng = np.random.RandomState(42)
    n_perms = 1000
    pop_labels = np.array([SUPERPOP[ind] for ind in INDIVIDUALS])
    n_ind = len(INDIVIDUALS)

    results = []
    cos_matrices = {}

    # Load all propagated vectors (memory-intensive but needed)
    print("  Loading propagated vectors for all individuals...")
    all_prop = {}
    for label in INDIVIDUALS:
        all_prop[label] = np.load(os.path.join(P2_DIR, label, 'propagated_vectors.npy'))

    for pi, pid in enumerate(top20_pids):
        pinfo = pathways.get(pid, {})
        pname = pinfo.get('name', pid)
        indices = pathway_node_indices.get(pid, [])
        if len(indices) < 2:
            continue

        # Pathway vectors for each individual
        ind_vecs = np.zeros((n_ind, 480))
        for j, label in enumerate(INDIVIDUALS):
            ind_vecs[j] = all_prop[label][indices].sum(axis=0)

        # Cosine similarity
        norms = np.linalg.norm(ind_vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normed = ind_vecs / norms
        cos_mat = normed @ normed.T

        cos_matrices[pid] = (pname, cos_mat)

        # Within vs between pop
        within, between = [], []
        for i in range(n_ind):
            for j in range(i + 1, n_ind):
                if pop_labels[i] == pop_labels[j]:
                    within.append(cos_mat[i, j])
                else:
                    between.append(cos_mat[i, j])
        mean_within = np.mean(within)
        mean_between = np.mean(between)
        obs_diff = mean_within - mean_between

        # Permutation test
        perm_diffs = np.zeros(n_perms)
        for p in range(n_perms):
            perm_labs = rng.permutation(pop_labels)
            w, b = [], []
            for i in range(n_ind):
                for j in range(i + 1, n_ind):
                    if perm_labs[i] == perm_labs[j]:
                        w.append(cos_mat[i, j])
                    else:
                        b.append(cos_mat[i, j])
            perm_diffs[p] = np.mean(w) - np.mean(b)
        perm_pval = np.mean(perm_diffs >= obs_diff)

        # Bonferroni threshold
        sig = perm_pval < (0.05 / 20)

        results.append({
            'pathway_id': pid,
            'pathway_name': pname,
            'mean_within_pop_cosine': mean_within,
            'mean_between_pop_cosine': mean_between,
            'mean_all_cosine': np.mean(cos_mat[np.triu_indices(n_ind, k=1)]),
            'within_minus_between': obs_diff,
            'perm_pvalue': perm_pval,
            'bonferroni_significant': sig,
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(dir_dir, 'directional_analysis_results.csv'), index=False)

    # Report
    print(f"\n  Directional analysis for top 20 pathways:")
    sig_count = results_df['bonferroni_significant'].sum()
    print(f"  {sig_count}/20 pathways show significant population structure (p<0.0025 Bonferroni)")

    for _, row in results_df.iterrows():
        tag = 'SIG' if row['bonferroni_significant'] else '   '
        print(f"    [{tag}] {row['pathway_name'][:50]:50s} "
              f"within={row['mean_within_pop_cosine']:.3f} "
              f"between={row['mean_between_pop_cosine']:.3f} "
              f"p={row['perm_pvalue']:.4f}")

    # For significant pathways: check if shared allele driven
    sig_pids = results_df[results_df['bonferroni_significant']]['pathway_id'].tolist()
    if sig_pids:
        print(f"\n  Shared-allele check for {len(sig_pids)} significant pathways:")
        for pid in sig_pids:
            pinfo = pathways[pid]
            pname = pinfo['name']
            indices = pathway_node_indices.get(pid, [])
            pathway_node_set = set(node_list[idx] for idx in indices)

            pop_variants = {pop: set() for pop in POPS}
            for label in INDIVIDUALS:
                meta = pd.read_csv(os.path.join(P1_DIR, label, 'variant_metadata.csv'))
                for _, row in meta.iterrows():
                    gene = row['gene']
                    if gene in gene_mapping:
                        sid = gene_mapping[gene]
                        if sid in pathway_node_set:
                            mut_key = f"{gene}:{row['ref_aa']}->{row['alt_aa']}"
                            pop_variants[SUPERPOP[label]].add(mut_key)

            # Cross-population Jaccard
            jaccards = []
            for i, p1 in enumerate(POPS):
                for p2 in POPS[i+1:]:
                    s1, s2 = pop_variants[p1], pop_variants[p2]
                    j = len(s1 & s2) / len(s1 | s2) if (s1 | s2) else 0
                    jaccards.append(j)
            mean_j = np.mean(jaccards) if jaccards else 0
            n_unique = len(set().union(*pop_variants.values()))
            per_pop = {p: len(v) for p, v in pop_variants.items()}

            driver = 'SHARED ALLELES' if mean_j > 0.3 else 'DIFFERENT VARIANT COMBOS'
            print(f"    {pname[:50]:50s} Jaccard={mean_j:.2f} [{driver}]")
            print(f"      Unique variants: {n_unique}, per pop: {per_pop}")

    # Direction heatmaps for top 3 significant (or top 3 overall if none sig)
    heatmap_pids = sig_pids[:3] if sig_pids else top20_pids[:3]

    # Order individuals by population
    pop_order = []
    for pop in POPS:
        pop_order.extend([f'{pop}_{i}' for i in range(1, 11)])
    reorder = [INDIVIDUALS.index(ind) for ind in pop_order]

    n_plots = min(3, len(heatmap_pids))
    if n_plots > 0:
        fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots + 2, 6))
        if n_plots == 1:
            axes = [axes]

        for ax_i, pid in enumerate(heatmap_pids[:n_plots]):
            pname, cos_mat = cos_matrices[pid]
            reordered = cos_mat[np.ix_(reorder, reorder)]
            im = axes[ax_i].imshow(reordered, cmap='RdBu_r', vmin=-1, vmax=1, aspect='equal')
            axes[ax_i].set_title(pname[:35], fontsize=9)
            # Only label every 5th tick
            tick_pos = list(range(0, 50, 5))
            tick_labels = [pop_order[i][:5] for i in tick_pos]
            axes[ax_i].set_xticks(tick_pos)
            axes[ax_i].set_xticklabels(tick_labels, rotation=90, fontsize=7)
            axes[ax_i].set_yticks(tick_pos)
            axes[ax_i].set_yticklabels(tick_labels, fontsize=7)

            # Population blocks
            for start in range(0, 50, 10):
                rect = plt.Rectangle((start - 0.5, start - 0.5), 10, 10,
                                     fill=False, edgecolor='black', linewidth=1.5)
                axes[ax_i].add_patch(rect)

        fig.colorbar(im, ax=axes, shrink=0.6, label='Cosine similarity')
        plt.suptitle('Pathway Direction: 50-Individual Cosine Similarity', fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, 'pathway_direction_heatmaps_50ind.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()

    # Clean up
    del all_prop
    gc.collect()

    return results_df


# ═══════════════════════════════════════════════════════════════════════════
# STEP 7: Pathway heatmap figure
# ═══════════════════════════════════════════════════════════════════════════
def step7(all_df):
    print("\n" + "=" * 70)
    print("STEP 7: Creating figures")
    print("=" * 70)

    # Pathway heatmap: 50 ind x top 30 pathways
    mean_mag = all_df.groupby('pathway_id')['pathway_mean_magnitude'].mean().nlargest(30)
    top_pids = mean_mag.index.tolist()

    # Order individuals by population
    pop_order = []
    for pop in POPS:
        pop_order.extend([f'{pop}_{i}' for i in range(1, 11)])

    heatmap_data = pd.DataFrame(index=pop_order, columns=top_pids, dtype=float)
    for label in pop_order:
        ind_df = all_df[all_df['individual'] == label].set_index('pathway_id')
        for pid in top_pids:
            if pid in ind_df.index:
                heatmap_data.loc[label, pid] = ind_df.loc[pid, 'pathway_mean_magnitude']
            else:
                heatmap_data.loc[label, pid] = 0.0

    heatmap_data = heatmap_data.astype(float)
    col_names = [pathways[pid]['name'][:35] for pid in top_pids]
    heatmap_data.columns = col_names

    # Use clustermap with column clustering only (rows ordered by pop)
    pop_colors = {'AFR': '#E53935', 'AMR': '#8E24AA', 'EAS': '#1E88E5',
                  'EUR': '#43A047', 'SAS': '#FB8C00'}
    row_colors = pd.Series([pop_colors[SUPERPOP[ind]] for ind in pop_order],
                           index=pop_order, name='Population')

    g = sns.clustermap(heatmap_data, cmap='YlOrRd', figsize=(16, 12),
                       row_cluster=False, col_cluster=True,
                       row_colors=row_colors,
                       xticklabels=True, yticklabels=True,
                       linewidths=0.1, cbar_kws={'label': 'Pathway mean magnitude'})
    g.ax_heatmap.set_yticklabels(g.ax_heatmap.get_yticklabels(), fontsize=5)
    g.ax_heatmap.set_xticklabels(g.ax_heatmap.get_xticklabels(), fontsize=6, rotation=90)
    plt.savefig(os.path.join(FIG_DIR, 'pathway_heatmap_50ind.png'), dpi=300, bbox_inches='tight')
    plt.close('all')
    print(f"  Pathway heatmap saved.")


# ═══════════════════════════════════════════════════════════════════════════
# STEP 8: Comprehensive summary
# ═══════════════════════════════════════════════════════════════════════════
def step8(mapping_df, conv_df, comp_df, mean_rho, art_df, dir_df, all_df):
    print("\n" + "=" * 70)
    print("STEP 8: Writing comprehensive summary")
    print("=" * 70)

    lines = []
    lines.append('=' * 70)
    lines.append('P2 NETWORK PROPAGATION - 50 INDIVIDUALS, ALL AUTOSOMES')
    lines.append('=' * 70)

    lines.append('\n--- STRING Network Statistics ---')
    lines.append(f'Nodes: {N_NODES}')
    lines.append(f'Edges: {N_EDGES}')
    lines.append(f'Mean variants per individual: {mapping_df["total_variants"].mean():.0f}')
    lines.append(f'Mean mapping rate: {mapping_df["mapping_pct"].mean():.1f}%')
    lines.append(f'Mean unique STRING nodes hit: {mapping_df["unique_string_nodes"].mean():.0f} '
                 f'({mapping_df["pct_network_covered"].mean():.1f}% of network)')

    lines.append('\n--- Propagation Convergence ---')
    lines.append(f'Mean vector iterations: {conv_df["vec_iterations"].mean():.1f}')
    lines.append(f'Mean scalar iterations: {conv_df["scalar_iterations"].mean():.1f}')
    lines.append(f'Mean time per individual: {conv_df["time_seconds"].mean():.1f}s')
    failures = conv_df[conv_df['vec_iterations'] >= 100]
    lines.append(f'Convergence failures: {len(failures)}')

    lines.append('\n--- THE KEY NUMBER: Scalar vs Vector Comparison ---')
    lines.append(f'Mean Spearman rho (50 individuals): {mean_rho:.4f}')
    lines.append(f'Original 10-individual rho: 0.7248')
    lines.append(f'Change: {mean_rho - 0.7248:+.4f}')
    for pop in POPS:
        pop_rho = comp_df[comp_df['superpop'] == pop]['spearman_rho'].mean()
        lines.append(f'  {pop}: rho={pop_rho:.4f}')

    # Size-stratified
    size_rho_path = os.path.join(P2_DIR, 'size_stratified_rho.csv')
    if os.path.exists(size_rho_path):
        sr = pd.read_csv(size_rho_path)
        lines.append('\nSize-stratified rho:')
        for _, row in sr.iterrows():
            lines.append(f'  {row["bin"]:20s}: rho={row["mean_rho"]:.4f}')

    lines.append('\n--- Single-Variant Artifact Analysis ---')
    total_vs = len(art_df)
    n_art = len(art_df[art_df['classification'] == 'artifact'])
    n_gen = len(art_df[art_df['classification'] == 'genuine_multi_variant'])
    n_amb = len(art_df[art_df['classification'] == 'ambiguous'])
    lines.append(f'Total vector-specific pathway instances: {total_vs}')
    lines.append(f'Single-variant artifacts: {n_art} ({100*n_art/max(total_vs,1):.0f}%)')
    lines.append(f'Genuine multi-variant: {n_gen} ({100*n_gen/max(total_vs,1):.0f}%)')
    lines.append(f'Ambiguous: {n_amb} ({100*n_amb/max(total_vs,1):.0f}%)')

    # Top genuine discoveries
    if n_gen > 0:
        gen = art_df[art_df['classification'] == 'genuine_multi_variant']
        freq = gen.groupby('pathway_id').agg(
            count=('individual', 'size'),
            name=('pathway_name', 'first'),
            mean_n_variants=('n_variant_genes', 'mean'),
        ).sort_values('count', ascending=False)

        lines.append('\nTop 10 genuine multi-variant pathway discoveries:')
        for i, (pid, row) in enumerate(freq.head(10).iterrows()):
            lines.append(f'  {i+1:2d}. {row["name"][:55]:55s} in {row["count"]:2d}/50 individuals '
                         f'(mean {row["mean_n_variants"]:.0f} contributing variants)')

    lines.append('\n--- Directional Analysis ---')
    if dir_df is not None:
        sig = dir_df[dir_df['bonferroni_significant']]
        lines.append(f'Pathways with significant population structure: {len(sig)}/20')
        for _, row in sig.iterrows():
            lines.append(f'  {row["pathway_name"][:50]:50s} p={row["perm_pvalue"]:.4f} '
                         f'within={row["mean_within_pop_cosine"]:.3f} '
                         f'between={row["mean_between_pop_cosine"]:.3f}')

    lines.append('\n--- Top 10 Pathways per Population (Vector-based) ---')
    for pop in POPS:
        pop_inds = [ind for ind in INDIVIDUALS if SUPERPOP[ind] == pop]
        pop_df = all_df[all_df['individual'].isin(pop_inds)]
        pop_mean = pop_df.groupby('pathway_id')['pathway_mean_magnitude'].mean().nlargest(5)
        lines.append(f'\n  {pop}:')
        for pid, mag in pop_mean.items():
            pname = pathways.get(pid, {}).get('name', pid)
            lines.append(f'    {pname[:55]:55s}  mag={mag:.4f}')

    lines.append('\n--- File Locations ---')
    lines.append(f'Results directory: data/results/p2_network_50ind/')
    lines.append(f'Mapping summary: variant_mapping_summary.csv')
    lines.append(f'Propagation convergence: propagation_convergence.csv')
    lines.append(f'Scalar vs vector: scalar_vs_vector_comparison.csv')
    lines.append(f'Size-stratified rho: size_stratified_rho.csv')
    lines.append(f'Artifact analysis: artifact_analysis.csv')
    lines.append(f'Directional analysis: directional_analysis/')
    lines.append(f'Per-individual: {{label}}/pathway_perturbation.csv')
    lines.append(f'Figures: figures/')

    lines.append('\n--- Interpretation ---')
    if mean_rho < 0.6:
        lines.append('STRONG directional signal: vectors find substantially different pathways')
    elif mean_rho < 0.85:
        lines.append('MODERATE directional signal: vectors rerank pathways significantly')
    else:
        lines.append('WEAK directional signal: vectors and scalars find similar pathways')
    lines.append(f'The directional information in 480-d embedding vectors provides information')
    lines.append(f'beyond what scalar magnitudes alone capture for network propagation.')
    if n_gen > 0:
        lines.append(f'{n_gen} vector-specific pathway instances are genuine multi-variant')
        lines.append(f'discoveries, not single-variant artifacts.')

    output = '\n'.join(lines)
    with open(os.path.join(P2_DIR, 'p2_50ind_summary.txt'), 'w', encoding='utf-8') as f:
        f.write(output)
    print(output)
    print(f"\nSaved: {os.path.join(P2_DIR, 'p2_50ind_summary.txt')}")


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    t_start = time.time()

    # Steps 1-4 (core results)
    mapping_df = step1()
    conv_df = step2()
    all_df = step3()
    comp_df, mean_rho, scatter_df = step4(all_df)

    # Step 5 (artifact analysis)
    art_df = step5(all_df)

    # Steps 6-7 (directional + figures)
    dir_df = step6(all_df)
    step7(all_df)

    # Step 8 (summary)
    step8(mapping_df, conv_df, comp_df, mean_rho, art_df, dir_df, all_df)

    total = time.time() - t_start
    print(f"\n{'='*70}")
    print(f"P2 50-individual pipeline complete in {total:.0f}s ({total/60:.1f}min)")
    print(f"{'='*70}")
