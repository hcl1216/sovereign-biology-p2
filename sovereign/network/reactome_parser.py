"""Step 6: Download and parse Reactome pathways."""

import gzip
import os
import pickle
import re
from collections import defaultdict

import requests


REACTOME_URL = "https://reactome.org/download/current/Ensembl2Reactome.txt"
MIN_PATHWAY_SIZE = 10
MAX_PATHWAY_SIZE = 500


def download_reactome(data_dir):
    """Download Reactome Ensembl mapping file."""
    raw_dir = os.path.join(data_dir, 'raw')
    os.makedirs(raw_dir, exist_ok=True)
    dest = os.path.join(raw_dir, 'Ensembl2Reactome.txt')
    if os.path.exists(dest):
        print(f"  Already exists: {dest}")
        return dest
    print(f"  Downloading Reactome mapping...")
    resp = requests.get(REACTOME_URL)
    resp.raise_for_status()
    with open(dest, 'w', encoding='utf-8') as f:
        f.write(resp.text)
    print(f"  Saved: {dest}")
    return dest


def build_ensg_to_gene_mapping(raw_dir, gene_mapping):
    """Build ENSG -> gene symbol mapping from STRING aliases file.

    Strategy: scan aliases for rows where alias is an ENSG ID and the STRING ID
    is in our reverse mapping. Use a reverse dict for O(1) lookups.
    """
    aliases_path = os.path.join(raw_dir, '9606.protein.aliases.v12.0.txt.gz')
    if not os.path.exists(aliases_path):
        return {}

    # Build reverse: STRING_id -> set of gene symbols
    string_to_genes = defaultdict(set)
    gene_pattern = re.compile(r'^[A-Z][A-Z0-9]{1,14}$')  # strict: no hyphens, no lowercase
    for gene, sid in gene_mapping.items():
        if gene_pattern.match(gene):
            string_to_genes[sid].add(gene)

    ensg_to_gene = {}
    print("  Building ENSG -> gene symbol mapping from STRING aliases...")
    with gzip.open(aliases_path, 'rt', encoding='utf-8') as f:
        header = f.readline()
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 3:
                continue
            string_id, alias, source = parts[0], parts[1], parts[2]
            if alias.startswith('ENSG') and 'Ensembl' in source:
                if string_id in string_to_genes:
                    # Pick shortest gene symbol (most likely the canonical one)
                    genes = string_to_genes[string_id]
                    best = min(genes, key=len)
                    ensg_to_gene[alias] = best

    print(f"  ENSG -> gene symbol mappings: {len(ensg_to_gene):,}")
    return ensg_to_gene


def parse_reactome(data_dir, gene_mapping):
    """Parse Reactome and build pathway_id -> dict with name + gene symbols."""
    raw_dir = os.path.join(data_dir, 'raw')
    reactome_path = os.path.join(raw_dir, 'Ensembl2Reactome.txt')
    output_path = os.path.join(raw_dir, 'reactome_human_pathways.pkl')

    if os.path.exists(output_path):
        print("  Reactome pathways already parsed. Loading...")
        with open(output_path, 'rb') as f:
            pathways = pickle.load(f)
        sizes = [len(v['genes']) for v in pathways.values()]
        print(f"  Pathways: {len(pathways)}, Median size: {sorted(sizes)[len(sizes)//2]}")
        return pathways

    if not os.path.exists(reactome_path):
        download_reactome(data_dir)

    # Parse Reactome: collect Homo sapiens pathway -> Ensembl gene IDs
    pathway_genes_ensembl = defaultdict(set)
    pathway_names = {}
    total_lines = 0
    human_lines = 0

    print("  Parsing Reactome file...")
    with open(reactome_path, 'r', encoding='utf-8') as f:
        for line in f:
            total_lines += 1
            parts = line.strip().split('\t')
            if len(parts) < 6:
                continue
            ensembl_id, pathway_id, url, pathway_name, evidence, species = parts[:6]
            if species != 'Homo sapiens':
                continue
            human_lines += 1
            pathway_genes_ensembl[pathway_id].add(ensembl_id)
            pathway_names[pathway_id] = pathway_name

    print(f"  Total lines: {total_lines:,}, Human entries: {human_lines:,}")
    print(f"  Total human pathways (before filtering): {len(pathway_genes_ensembl):,}")

    # Build ENSG -> gene symbol mapping
    ensg_to_gene = build_ensg_to_gene_mapping(raw_dir, gene_mapping)

    # Also allow direct gene symbol matches
    all_gene_symbols = set(gene_mapping.keys())

    # Build final pathways
    pathways = {}
    n_before = len(pathway_genes_ensembl)

    for pid, ensembl_ids in pathway_genes_ensembl.items():
        genes = set()
        for eid in ensembl_ids:
            if eid in ensg_to_gene:
                genes.add(ensg_to_gene[eid])
            elif eid in all_gene_symbols:
                genes.add(eid)
        if MIN_PATHWAY_SIZE <= len(genes) <= MAX_PATHWAY_SIZE:
            pathways[pid] = {
                'name': pathway_names[pid],
                'genes': genes,
            }

    sizes = [len(v['genes']) for v in pathways.values()]
    median_size = sorted(sizes)[len(sizes) // 2] if sizes else 0

    print(f"\n  === Reactome Summary ===")
    print(f"  Total human pathways: {n_before:,}")
    print(f"  Pathways after size filter ({MIN_PATHWAY_SIZE}-{MAX_PATHWAY_SIZE}): {len(pathways):,}")
    print(f"  Median pathway size: {median_size}")

    with open(output_path, 'wb') as f:
        pickle.dump(pathways, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  Saved: {output_path}")

    return pathways
