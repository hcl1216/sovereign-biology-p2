# Sovereign Biology P2: Directional Network Propagation of Protein Language Model Embeddings

> **Directional network propagation of protein language model embeddings reveals individual-specific pathway vulnerabilities**

## Overview

This repository extends the Sovereign Biology P1 analysis by propagating ESM-2 protein language model embedding effects through the STRING protein-protein interaction network using a novel **vector propagation** algorithm. Unlike scalar propagation (which spreads a single magnitude), vector propagation preserves the directionality of variant effects in embedding space, enabling detection of pathway-level perturbations invisible to scalar methods.

## Key Results

- **Spearman rho = 0.489** between scalar and vector pathway scores across 50 individuals, indicating vector propagation captures substantial information beyond scalar magnitude
- **RUNX3/CDKN1A transcription regulation** identified as a vector-specific pathway vulnerability in **34/50 individuals** (68%)
- **47% of vector-specific pathway detections** are single-variant artifacts; **25% are genuine multi-variant discoveries**
- Size-stratified analysis: smaller pathways (10-30 genes) show higher scalar-vector agreement (rho = 0.572) than large pathways (100-500 genes, rho = 0.454)
- Vector propagation converges in **24 iterations** (vs 30 for scalar), using 480-dimensional effect vectors

## Data

Uses the same 50-individual, 22-autosome dataset from P1 (1000 Genomes Phase 3, 30x coverage, GRCh38).

Additional data sources:
- **STRING v12**: Human protein-protein interaction network (19,488 nodes, 929,472 edges)
- **Reactome**: Pathway definitions for human biological processes

Raw data files not included due to size. STRING data available from [string-db.org](https://string-db.org/).

## Method

1. **Variant mapping**: Map individual missense variants to STRING network nodes via gene symbol matching (95.5% mapping rate)
2. **Vector propagation**: Iterative diffusion of 480-dimensional ESM-2 local effect vectors through the STRING network with restart probability alpha = 0.3
3. **Scalar propagation**: Standard network propagation of local effect magnitudes (single scalar per node)
4. **Pathway scoring**: Aggregate propagated signals per Reactome pathway; compare vector norm vs scalar sum
5. **Vector-specific detection**: Identify pathways where vector score exceeds scalar expectation (direction-dependent effects)

## Repository Structure

```
sovereign-biology-p2/
├── sovereign/                          # Core Python package
│   ├── network/                        # Network propagation and pathway analysis
│   │   ├── propagation.py              # Vector and scalar propagation algorithms
│   │   ├── pathway_analysis.py         # Reactome pathway scoring
│   │   ├── string_parser.py            # STRING network loading
│   │   ├── string_enrichment.py        # STRING enrichment analysis
│   │   ├── reactome_parser.py          # Reactome pathway parsing
│   │   └── variant_mapping.py          # Gene-to-network mapping
│   ├── embeddings/                     # ESM-2 model and variant effects (shared with P1)
│   ├── genome/                         # VCF parsing and sequences (shared with P1)
│   └── utils/                          # Caching, configuration
├── experiments/p2_network_propagation/ # Experiment scripts
│   ├── run_p2.py                       # Original 10-individual analysis
│   └── run_p2_50ind.py                 # 50-individual all-autosome analysis
├── figures/                            # Publication figures (PNG, 300 DPI)
├── LICENSE
└── README.md
```

## Figures

| Figure | Description |
|--------|-------------|
| `pathway_heatmap_50ind.png` | Top pathway scores across 50 individuals |
| `scalar_vs_vector_scatter_50ind.png` | Scalar vs vector pathway scores (rho = 0.489) |
| `size_stratified_rho.png` | Scalar-vector agreement by pathway size |
| `pathway_direction_heatmaps_50ind.png` | Directional pathway perturbation patterns |
| `artifact_breakdown.png` | Single-variant artifact analysis |

## Reproduction

### Requirements

```
Python >= 3.11
torch >= 2.2.0
fair-esm >= 2.0.0
scikit-learn >= 1.4.0
numpy >= 1.26
scipy >= 1.11
pandas >= 2.0
networkx >= 3.0
requests
tqdm
```

### Quick Start

```bash
# Install dependencies
pip install torch fair-esm scikit-learn numpy scipy pandas networkx requests tqdm

# Download STRING network (v12, human)
# Place 9606.protein.links.v12.0.txt.gz in data/raw/

# Run P2 analysis (requires P1 variant effects as input)
python experiments/p2_network_propagation/run_p2_50ind.py
```

## Relationship to P1

P2 builds on P1's variant embedding computation. The P1 pipeline must be run first to generate per-individual `local_effects.npy` and `variant_metadata.csv` files, which serve as input to the network propagation analysis.

- P1 repository: [sovereign-biology-p1](https://github.com/hcl1216/sovereign-biology-p1)

## Citation

If you use this code, please cite:

> Directional network propagation of protein language model embeddings reveals individual-specific pathway vulnerabilities. (2026)

## License

MIT License. See [LICENSE](LICENSE).
