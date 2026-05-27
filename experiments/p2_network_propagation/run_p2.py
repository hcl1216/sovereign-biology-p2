"""
Sovereign Biology Phase 2: Directional Network Propagation
Master runner script — executes Steps 1-10 in order.
"""

import os
import sys
import pickle
import time

import numpy as np
import pandas as pd

# Add project root to path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
P1_DIR = os.path.join(DATA_DIR, 'results', 'p1_1kgp_multi')
P2_DIR = os.path.join(DATA_DIR, 'results', 'p2_network')

INDIVIDUALS = ['EUR_1', 'EUR_2', 'AFR_1', 'AFR_2', 'EAS_1', 'EAS_2',
               'SAS_1', 'SAS_2', 'AMR_1', 'AMR_2']
SUPERPOP = {
    'EUR_1': 'EUR', 'EUR_2': 'EUR', 'AFR_1': 'AFR', 'AFR_2': 'AFR',
    'EAS_1': 'EAS', 'EAS_2': 'EAS', 'SAS_1': 'SAS', 'SAS_2': 'SAS',
    'AMR_1': 'AMR', 'AMR_2': 'AMR',
}


def banner(text):
    print(f"\n{'='*70}")
    print(f"  {text}")
    print(f"{'='*70}\n")


def step1():
    """Download and parse STRING v12."""
    banner("STEP 1: Download and parse STRING v12")
    from sovereign.network.string_parser import build_string_network
    G, gene_mapping = build_string_network(DATA_DIR)
    print(f"\n  STATUS: Step 1 complete. Nodes={G.number_of_nodes():,}, "
          f"Edges={G.number_of_edges():,}, Gene symbols={len(gene_mapping):,}")
    return G, gene_mapping


def step2(gene_mapping):
    """Map P1 variants to STRING network."""
    banner("STEP 2: Map P1 variants to STRING network")
    from sovereign.network.variant_mapping import map_variants_to_string
    summary = map_variants_to_string(DATA_DIR, gene_mapping)
    print(f"\n  STATUS: Step 2 complete. Mean mapping rate: {summary['mapping_pct'].mean():.1f}%")
    return summary


def step3(G, gene_mapping):
    """STRING enrichment of P1 convergent clusters."""
    banner("STEP 3: STRING enrichment of convergent clusters")
    from sovereign.network.string_enrichment import run_string_enrichment
    results, per_ind = run_string_enrichment(DATA_DIR, G, gene_mapping)
    print(f"\n  STATUS: Step 3 complete.")
    return results, per_ind


def step4(G, gene_mapping):
    """Build and test the vector propagation engine."""
    banner("STEP 4: Build and test vector propagation engine")
    from sovereign.network.propagation import propagate_vectors, propagate_scalar, graph_to_sparse

    # Build node list and adjacency matrix
    node_list = sorted(G.nodes())
    node_idx = {node: i for i, node in enumerate(node_list)}
    A = graph_to_sparse(G, node_list)
    N = len(node_list)
    D = 480

    print(f"  Network: {N} nodes, adjacency matrix shape: {A.shape}")

    # Reverse gene mapping for display
    string_to_gene = {v: k for k, v in gene_mapping.items()}

    # Test on EUR_1
    label = 'EUR_1'
    ind_dir = os.path.join(P2_DIR, label)
    with open(os.path.join(ind_dir, 'initial_vectors.pkl'), 'rb') as f:
        init_vecs = pickle.load(f)

    # Build initial matrix
    V_0 = np.zeros((N, D), dtype=np.float64)
    for sid, vec in init_vecs.items():
        if sid in node_idx:
            V_0[node_idx[sid]] = vec

    print(f"\n  Testing vector propagation on {label}...")
    t0 = time.time()
    V_prop, n_iter, max_change = propagate_vectors(A, V_0, alpha=0.25)
    elapsed = time.time() - t0
    print(f"    Converged in {n_iter} iterations, max_change={max_change:.2e}, time={elapsed:.1f}s")

    # Top 20 non-variant nodes by propagated magnitude
    direct_nodes = set(init_vecs.keys())
    magnitudes = np.linalg.norm(V_prop, axis=1)

    print(f"\n  Top 20 network-inferred perturbations (no direct variant):")
    indirect = [(i, magnitudes[i]) for i in range(N)
                if node_list[i] not in direct_nodes and magnitudes[i] > 0]
    indirect.sort(key=lambda x: -x[1])
    for rank, (i, mag) in enumerate(indirect[:20], 1):
        gene = string_to_gene.get(node_list[i], node_list[i])
        print(f"    {rank:2d}. {gene:15s}  magnitude={mag:.6f}")

    # Save EUR_1 propagated vectors
    np.save(os.path.join(ind_dir, 'propagated_vectors.npy'), V_prop)
    print(f"\n  Saved EUR_1 propagated vectors.")

    print(f"\n  STATUS: Step 4 complete. Propagation engine working.")
    return node_list, A


def step5(G, gene_mapping, node_list, A):
    """Run propagation for all 10 individuals."""
    banner("STEP 5: Run propagation for all 10 individuals")
    from sovereign.network.propagation import propagate_vectors, propagate_scalar

    node_idx = {node: i for i, node in enumerate(node_list)}
    string_to_gene = {v: k for k, v in gene_mapping.items()}
    N = len(node_list)
    D = 480

    convergence_iters = []

    for label in INDIVIDUALS:
        ind_dir = os.path.join(P2_DIR, label)

        # Check if already done
        vec_path = os.path.join(ind_dir, 'propagated_vectors.npy')
        scalar_path = os.path.join(ind_dir, 'propagated_scalars.npy')
        if os.path.exists(vec_path) and os.path.exists(scalar_path):
            print(f"  {label}: Already propagated, skipping.")
            convergence_iters.append(0)
            continue

        with open(os.path.join(ind_dir, 'initial_vectors.pkl'), 'rb') as f:
            init_vecs = pickle.load(f)

        # Build initial vector matrix
        V_0 = np.zeros((N, D), dtype=np.float64)
        for sid, vec in init_vecs.items():
            if sid in node_idx:
                V_0[node_idx[sid]] = vec

        # Build initial scalar scores (absolute LLR)
        meta = pd.read_csv(os.path.join(P1_DIR, label, 'variant_metadata.csv'))
        S_0 = np.zeros(N, dtype=np.float64)
        for _, row in meta.iterrows():
            gene = row['gene']
            if gene in gene_mapping:
                sid = gene_mapping[gene]
                if sid in node_idx:
                    S_0[node_idx[sid]] += abs(row['log_likelihood_ratio'])

        # Vector propagation
        t0 = time.time()
        V_prop, n_iter_v, mc_v = propagate_vectors(A, V_0, alpha=0.25)
        t_vec = time.time() - t0

        # Scalar propagation
        t0 = time.time()
        S_prop, n_iter_s, mc_s = propagate_scalar(A, S_0, alpha=0.25)
        t_scal = time.time() - t0

        np.save(vec_path, V_prop)
        np.save(scalar_path, S_prop)

        # Save summary
        direct_nodes = set(init_vecs.keys())
        magnitudes = np.linalg.norm(V_prop, axis=1)

        summary_rows = []
        for i in range(N):
            sid = node_list[i]
            gene = string_to_gene.get(sid, '')
            # Count variant neighbours
            n_var_nbrs = sum(1 for nbr in G.neighbors(sid) if nbr in direct_nodes)
            summary_rows.append({
                'gene_symbol': gene,
                'string_id': sid,
                'propagated_magnitude': magnitudes[i],
                'propagated_scalar': S_prop[i],
                'has_direct_variant': sid in direct_nodes,
                'n_variant_neighbours': n_var_nbrs,
            })
        pd.DataFrame(summary_rows).to_csv(
            os.path.join(ind_dir, 'propagated_summary.csv'), index=False)

        convergence_iters.append(n_iter_v)
        print(f"  {label}: vec_iter={n_iter_v} ({t_vec:.1f}s), scalar_iter={n_iter_s} ({t_scal:.1f}s)")

    active = [x for x in convergence_iters if x > 0]
    if active:
        print(f"\n  Mean iterations to converge: {np.mean(active):.1f}")
    print(f"\n  STATUS: Step 5 complete. All individuals propagated.")


def step6(gene_mapping):
    """Download and parse Reactome pathways."""
    banner("STEP 6: Download and parse Reactome pathways")
    from sovereign.network.reactome_parser import parse_reactome, download_reactome
    download_reactome(DATA_DIR)
    pathways = parse_reactome(DATA_DIR, gene_mapping)
    print(f"\n  STATUS: Step 6 complete. {len(pathways)} pathways loaded.")
    return pathways


def step7(pathways, gene_mapping, node_list):
    """Pathway perturbation analysis."""
    banner("STEP 7: Pathway perturbation analysis")
    from sovereign.network.pathway_analysis import compute_pathway_perturbation
    all_df = compute_pathway_perturbation(DATA_DIR, pathways, gene_mapping, node_list)
    print(f"\n  STATUS: Step 7 complete.")
    return all_df


def step8(all_pathway_df):
    """Scalar vs vector comparison."""
    banner("STEP 8: Scalar vs Vector Comparison (THE CRITICAL EXPERIMENT)")
    from sovereign.network.pathway_analysis import scalar_vs_vector_comparison
    comp_df, mean_rho = scalar_vs_vector_comparison(DATA_DIR, all_pathway_df)
    print(f"\n  STATUS: Step 8 complete. Mean Spearman rho = {mean_rho:.4f}")
    return comp_df, mean_rho


def step9(all_pathway_df, pathways, gene_mapping, node_list):
    """Directional analysis across individuals."""
    banner("STEP 9: Directional analysis across individuals")
    from sovereign.network.pathway_analysis import directional_analysis
    dir_df = directional_analysis(DATA_DIR, all_pathway_df, pathways, gene_mapping, node_list)
    print(f"\n  STATUS: Step 9 complete.")
    return dir_df


def step10(mapping_summary, enrichment_per_ind, comp_df, mean_rho, dir_df, G, gene_mapping, node_list):
    """Comprehensive summary."""
    banner("STEP 10: Comprehensive Summary")

    summary_path = os.path.join(P2_DIR, 'p2_comprehensive_summary.txt')
    lines = []
    lines.append("=" * 70)
    lines.append("SOVEREIGN BIOLOGY PHASE 2: COMPREHENSIVE SUMMARY")
    lines.append("Directional Network Propagation of Protein Language Model Embeddings")
    lines.append("=" * 70)

    lines.append("\n--- STRING Network Statistics ---")
    lines.append(f"Nodes: {G.number_of_nodes():,}")
    lines.append(f"Edges: {G.number_of_edges():,}")
    lines.append(f"Gene symbols mapped: {len(gene_mapping):,}")
    mean_pct = mapping_summary['mapping_pct'].mean()
    lines.append(f"Mean variant gene coverage: {mean_pct:.1f}%")

    lines.append("\n--- Variant Mapping Summary ---")
    lines.append(mapping_summary.to_string(index=False))

    if enrichment_per_ind is not None:
        lines.append("\n--- STRING Enrichment Results ---")
        lines.append(enrichment_per_ind.to_string(index=False))
        overall = enrichment_per_ind['mean_enrichment_ratio'].mean()
        lines.append(f"\nOverall enrichment ratio: {overall:.2f}")
        enriched = "YES" if overall > 1.5 else "NO"
        lines.append(f"Convergent clusters map to interacting proteins: {enriched}")

    lines.append("\n--- Propagation Convergence ---")
    for label in INDIVIDUALS:
        vec_path = os.path.join(P2_DIR, label, 'propagated_vectors.npy')
        if os.path.exists(vec_path):
            lines.append(f"  {label}: propagated vectors saved")

    lines.append("\n--- Top 10 Pathways per Individual (Vector-based) ---")
    for label in INDIVIDUALS:
        ppath = os.path.join(P2_DIR, label, 'pathway_perturbation.csv')
        if os.path.exists(ppath):
            pdf = pd.read_csv(ppath)
            top = pdf.nsmallest(10, 'rank_vector')
            lines.append(f"\n  {label}:")
            for _, row in top.iterrows():
                lines.append(f"    {row['rank_vector']:3d}. {row['pathway_name'][:55]:55s}  "
                              f"mag={row['pathway_mean_magnitude']:.4f}")

    lines.append(f"\n--- THE KEY NUMBER ---")
    lines.append(f"Mean Spearman rho (vector vs scalar pathway rankings): {mean_rho:.4f}")
    if mean_rho < 0.6:
        interp = "STRONG directional signal — vectors find substantially different pathways"
    elif mean_rho < 0.85:
        interp = "MODERATE directional signal — vectors rerank pathways significantly"
    else:
        interp = "WEAK directional signal — vectors and scalars find similar pathways"
    lines.append(f"Interpretation: {interp}")

    if comp_df is not None:
        lines.append("\n--- Scalar vs Vector Comparison per Individual ---")
        lines.append(comp_df.to_string(index=False))

    if dir_df is not None:
        lines.append("\n--- Directional Analysis (Top Pathways) ---")
        lines.append(dir_df.to_string(index=False))

    lines.append("\n--- File Locations ---")
    lines.append(f"STRING graph: data/raw/string_v12_human.gpickle")
    lines.append(f"Gene mapping: data/raw/string_gene_mapping.pkl")
    lines.append(f"Reactome pathways: data/raw/reactome_human_pathways.pkl")
    lines.append(f"Variant mapping summary: data/results/p2_network/variant_mapping_summary.csv")
    lines.append(f"STRING enrichment: data/results/p2_network/string_enrichment_results.csv")
    lines.append(f"Scalar vs vector: data/results/p2_network/scalar_vs_vector_comparison.csv")
    lines.append(f"Directional analysis: data/results/p2_network/directional_analysis_results.csv")
    for label in INDIVIDUALS:
        lines.append(f"  {label}/: initial_vectors.pkl, propagated_vectors.npy, "
                      f"propagated_scalars.npy, propagated_summary.csv, pathway_perturbation.csv")
    lines.append(f"\nFigures:")
    lines.append(f"  data/results/p2_network/figures/string_enrichment.png")
    lines.append(f"  data/results/p2_network/figures/pathway_heatmap.png")
    lines.append(f"  data/results/p2_network/figures/scalar_vs_vector_scatter.png")
    lines.append(f"  data/results/p2_network/figures/pathway_direction_heatmaps.png")

    lines.append(f"\n--- Interpretation ---")
    lines.append(f"Directional propagation of 480-dimensional ESM-2 variant effect vectors")
    lines.append(f"through the STRING protein interaction network {'reveals' if mean_rho < 0.85 else 'does not strongly reveal'} "
                  f"pathway perturbation patterns distinct from scalar propagation.")
    if mean_rho < 0.85:
        lines.append(f"This validates the methodological advance: preserving perturbation direction")
        lines.append(f"during network propagation captures biological information lost by scalar methods.")
    else:
        lines.append(f"Scalar and vector methods largely agree, suggesting magnitude dominates over direction.")

    summary_text = '\n'.join(lines)
    with open(summary_path, 'w') as f:
        f.write(summary_text)
    print(summary_text)
    print(f"\n  Summary saved: {summary_path}")
    print(f"\n  STATUS: Step 10 complete. P2 FINISHED.")


def main():
    os.makedirs(P2_DIR, exist_ok=True)

    # Steps 1-3: Infrastructure
    G, gene_mapping = step1()
    mapping_summary = step2(gene_mapping)
    enrichment_results, enrichment_per_ind = step3(G, gene_mapping)

    # Steps 4-5: Propagation
    node_list, A = step4(G, gene_mapping)
    step5(G, gene_mapping, node_list, A)

    # Steps 6-7: Pathway analysis
    pathways = step6(gene_mapping)
    all_pathway_df = step7(pathways, gene_mapping, node_list)

    # Step 8: Critical experiment
    comp_df, mean_rho = step8(all_pathway_df)

    # Step 9: Directional analysis
    dir_df = step9(all_pathway_df, pathways, gene_mapping, node_list)

    # Step 10: Summary
    step10(mapping_summary, enrichment_per_ind, comp_df, mean_rho, dir_df, G, gene_mapping, node_list)


if __name__ == '__main__':
    main()
