"""Step 2: Map P1 variant effect vectors to STRING network nodes."""

import os
import pickle

import numpy as np
import pandas as pd


INDIVIDUALS = ['EUR_1', 'EUR_2', 'AFR_1', 'AFR_2', 'EAS_1', 'EAS_2',
               'SAS_1', 'SAS_2', 'AMR_1', 'AMR_2']
SUPERPOP = {
    'EUR_1': 'EUR', 'EUR_2': 'EUR',
    'AFR_1': 'AFR', 'AFR_2': 'AFR',
    'EAS_1': 'EAS', 'EAS_2': 'EAS',
    'SAS_1': 'SAS', 'SAS_2': 'SAS',
    'AMR_1': 'AMR', 'AMR_2': 'AMR',
}


def map_variants_to_string(data_dir, gene_mapping):
    """Map P1 variant vectors to STRING nodes for all individuals."""
    p1_dir = os.path.join(data_dir, 'results', 'p1_1kgp_multi')
    p2_dir = os.path.join(data_dir, 'results', 'p2_network')
    os.makedirs(p2_dir, exist_ok=True)

    summary_rows = []

    for label in INDIVIDUALS:
        print(f"\n  Processing {label}...")
        ind_p1 = os.path.join(p1_dir, label)
        ind_p2 = os.path.join(p2_dir, label)
        os.makedirs(ind_p2, exist_ok=True)

        # Load P1 data
        meta = pd.read_csv(os.path.join(ind_p1, 'variant_metadata.csv'))
        vectors = np.load(os.path.join(ind_p1, 'local_effects.npy'))

        # Map genes to STRING
        node_vectors = {}
        mapped = 0
        unmapped_genes = []

        for idx, row in meta.iterrows():
            gene = row['gene']
            if gene in gene_mapping:
                string_id = gene_mapping[gene]
                # If multiple variants hit same gene/node, sum their vectors
                if string_id in node_vectors:
                    node_vectors[string_id] = node_vectors[string_id] + vectors[idx]
                else:
                    node_vectors[string_id] = vectors[idx].copy()
                mapped += 1
            else:
                unmapped_genes.append(gene)

        total = len(meta)
        unmapped = total - mapped
        pct = 100 * mapped / total if total > 0 else 0

        print(f"    Variants: {total}, Mapped: {mapped} ({pct:.1f}%), Unmapped: {unmapped}")

        # Save initial vectors dict
        with open(os.path.join(ind_p2, 'initial_vectors.pkl'), 'wb') as f:
            pickle.dump(node_vectors, f, protocol=pickle.HIGHEST_PROTOCOL)

        summary_rows.append({
            'individual': label,
            'superpop': SUPERPOP[label],
            'total_variants': total,
            'mapped_variants': mapped,
            'unmapped_variants': unmapped,
            'mapping_pct': round(pct, 1),
        })

    # Save summary
    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(p2_dir, 'variant_mapping_summary.csv')
    summary_df.to_csv(summary_path, index=False)
    print(f"\n  Mapping summary saved: {summary_path}")
    print(summary_df.to_string(index=False))

    return summary_df
