"""Step 1: Download and parse STRING v12 protein interaction network."""

import gzip
import os
import pickle
import re
from collections import defaultdict

import networkx as nx
import requests
from tqdm import tqdm


STRING_LINKS_URL = "https://stringdb-downloads.org/download/protein.links.v12.0/9606.protein.links.v12.0.txt.gz"
STRING_ALIASES_URL = "https://stringdb-downloads.org/download/protein.aliases.v12.0/9606.protein.aliases.v12.0.txt.gz"

VALID_ALIAS_SOURCES = {'Ensembl', 'BioMart', 'BLAST_UniProt', 'BLAST_KEGG'}
GENE_SYMBOL_PATTERN = re.compile(r'^[A-Z][A-Z0-9\-]{0,14}$')
MIN_SCORE = 400


def download_file(url, dest_path):
    """Download a file with progress bar."""
    if os.path.exists(dest_path):
        print(f"  Already exists: {dest_path}")
        return
    print(f"  Downloading: {url}")
    resp = requests.get(url, stream=True)
    resp.raise_for_status()
    total = int(resp.headers.get('content-length', 0))
    with open(dest_path, 'wb') as f:
        with tqdm(total=total, unit='B', unit_scale=True) as pbar:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
                pbar.update(len(chunk))
    print(f"  Saved: {dest_path}")


def parse_string_links(links_gz_path, min_score=MIN_SCORE):
    """Parse STRING protein.links into a NetworkX graph."""
    G = nx.Graph()
    n_total = 0
    n_kept = 0
    print("  Parsing protein links...")
    with gzip.open(links_gz_path, 'rt', encoding='utf-8') as f:
        header = f.readline()  # skip header
        for line in tqdm(f, desc="  Edges", unit=" lines"):
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            p1, p2, score = parts[0], parts[1], int(parts[2])
            n_total += 1
            if score >= min_score:
                G.add_edge(p1, p2, weight=score / 1000.0)
                n_kept += 1
    print(f"  Total edges in file: {n_total:,}")
    print(f"  Edges after filtering (score >= {min_score}): {n_kept:,}")
    print(f"  Nodes: {G.number_of_nodes():,}")
    return G


def parse_string_aliases(aliases_gz_path, graph):
    """Parse STRING aliases to build gene_symbol -> STRING_node_id mapping."""
    # Count interactions per node for disambiguation
    node_degree = dict(graph.degree())

    # Collect candidate mappings: gene_symbol -> list of (string_id, source)
    candidates = defaultdict(list)
    print("  Parsing protein aliases...")
    with gzip.open(aliases_gz_path, 'rt', encoding='utf-8') as f:
        header = f.readline()
        for line in tqdm(f, desc="  Aliases", unit=" lines"):
            parts = line.strip().split('\t')
            if len(parts) < 3:
                continue
            string_id, alias, source = parts[0], parts[1], parts[2]
            # Check if source is from a trusted database
            source_valid = any(vs in source for vs in VALID_ALIAS_SOURCES)
            if not source_valid:
                continue
            # Check if alias looks like a gene symbol
            if not GENE_SYMBOL_PATTERN.match(alias):
                continue
            # Only keep if the STRING node is in our filtered graph
            if string_id in node_degree:
                candidates[alias].append(string_id)

    # Resolve: for each gene symbol, pick the STRING ID with most interactions
    gene_mapping = {}
    for gene, string_ids in candidates.items():
        unique_ids = list(set(string_ids))
        if len(unique_ids) == 1:
            gene_mapping[gene] = unique_ids[0]
        else:
            best = max(unique_ids, key=lambda x: node_degree.get(x, 0))
            gene_mapping[gene] = best

    print(f"  Gene symbols mapped: {len(gene_mapping):,}")
    return gene_mapping


def build_string_network(data_dir):
    """Main function: download, parse, and save STRING network."""
    raw_dir = os.path.join(data_dir, 'raw')
    os.makedirs(raw_dir, exist_ok=True)

    links_gz = os.path.join(raw_dir, '9606.protein.links.v12.0.txt.gz')
    aliases_gz = os.path.join(raw_dir, '9606.protein.aliases.v12.0.txt.gz')
    graph_path = os.path.join(raw_dir, 'string_v12_human.gpickle')
    mapping_path = os.path.join(raw_dir, 'string_gene_mapping.pkl')

    # Check if already built
    if os.path.exists(graph_path) and os.path.exists(mapping_path):
        print("STRING network already built. Loading...")
        with open(graph_path, 'rb') as f:
            G = pickle.load(f)
        with open(mapping_path, 'rb') as f:
            gene_mapping = pickle.load(f)
        print(f"  Nodes: {G.number_of_nodes():,}")
        print(f"  Edges: {G.number_of_edges():,}")
        print(f"  Gene symbols mapped: {len(gene_mapping):,}")
        return G, gene_mapping

    # Download
    print("Step 1a: Downloading STRING v12 files...")
    download_file(STRING_LINKS_URL, links_gz)
    download_file(STRING_ALIASES_URL, aliases_gz)

    # Parse links
    print("\nStep 1b: Parsing protein interaction network...")
    G = parse_string_links(links_gz)

    # Parse aliases
    print("\nStep 1c: Building gene symbol mapping...")
    gene_mapping = parse_string_aliases(aliases_gz, G)

    # Save
    print("\nStep 1d: Saving...")
    with open(graph_path, 'wb') as f:
        pickle.dump(G, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  Graph saved: {graph_path}")

    with open(mapping_path, 'wb') as f:
        pickle.dump(gene_mapping, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  Mapping saved: {mapping_path}")

    print(f"\n=== STRING v12 Summary ===")
    print(f"  Total nodes: {G.number_of_nodes():,}")
    print(f"  Total edges: {G.number_of_edges():,}")
    print(f"  Gene symbols mapped: {len(gene_mapping):,}")

    return G, gene_mapping


if __name__ == '__main__':
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else r'C:\Sovereign Biology\BCN\data'
    build_string_network(data_dir)
