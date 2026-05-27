"""
Variant effect computation using ESM-2.

For each variant, computes:
  1. Global effect — mean-pooled embedding difference (ref vs var)
  2. Local effect — per-residue embedding difference in ±window around variant site
  3. Log-likelihood ratio — ESM-2 masked marginal probability for ref vs alt AA

The local effect is where the real signal is.
The global effect is a sanity check.
The log-likelihood ratio is a scalar benchmark comparable to SIFT/PolyPhen.
"""

import torch
import numpy as np
from tqdm import tqdm

from sovereign.utils.config import VARIANT_WINDOW


@torch.no_grad()
def _get_representations(model, batch_converter, device, sequence: str):
    """
    Run ESM-2 on a single sequence.

    Returns:
        per_residue: (L, D) numpy array of per-residue embeddings
                     (excludes BOS/EOS tokens)
    """
    data = [("protein", sequence)]
    _, _, tokens = batch_converter(data)
    tokens = tokens.to(device)

    results = model(tokens, repr_layers=[model.num_layers], return_contacts=False)
    representations = results["representations"][model.num_layers]

    # Shape: (1, L+2, D) — strip BOS and EOS
    per_residue = representations[0, 1 : len(sequence) + 1, :].cpu().numpy()
    return per_residue


@torch.no_grad()
def _masked_marginal_log_ratio(
    model, alphabet, batch_converter, device, sequence: str, position: int,
    ref_aa: str, alt_aa: str,
) -> float:
    """
    Compute the ESM-2 masked marginal log-likelihood ratio.

    Masks the variant position, runs the model, and computes:
        log P(alt_aa | context) - log P(ref_aa | context)

    A negative value means the model considers the variant less likely
    than the reference (i.e. more damaging).

    Args:
        position: 1-based position in the sequence

    Returns:
        Log-likelihood ratio (float). Negative = variant is surprising.
    """
    data = [("protein", sequence)]
    _, _, tokens = batch_converter(data)
    tokens = tokens.to(device)

    # Mask the variant position (token index = position because of BOS at 0)
    mask_idx = position  # 1-based position maps to token index after BOS
    original_token = tokens[0, mask_idx].item()
    tokens[0, mask_idx] = alphabet.mask_idx

    results = model(tokens, repr_layers=[], return_contacts=False)
    logits = results["logits"][0, mask_idx, :]  # (vocab_size,)
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)

    ref_token = alphabet.get_idx(ref_aa)
    alt_token = alphabet.get_idx(alt_aa)

    llr = (log_probs[alt_token] - log_probs[ref_token]).item()
    return llr


def compute_variant_effect(
    model, alphabet, batch_converter, device,
    ref_seq: str, var_seq: str, position: int,
    ref_aa: str, alt_aa: str,
    window: int = VARIANT_WINDOW,
) -> dict:
    """
    Compute the full variant effect profile.

    Computes:
      - global_effect: mean-pooled embedding difference (D,)
      - local_effect: per-residue difference averaged over ±window (D,)
      - global_magnitude: L2 norm of global effect
      - local_magnitude: L2 norm of local effect
      - log_likelihood_ratio: masked marginal log P(alt)/P(ref)

    The local effect captures what the single substitution does to
    the protein's representation in the neighbourhood of the change.
    The global effect captures distant/allosteric perturbation.

    Args:
        position: 1-based amino acid position of the variant
        window: number of residues on each side for local effect
    """
    # Per-residue embeddings
    ref_repr = _get_representations(model, batch_converter, device, ref_seq)
    var_repr = _get_representations(model, batch_converter, device, var_seq)

    # Global effect: mean-pool then difference
    ref_global = ref_repr.mean(axis=0)
    var_global = var_repr.mean(axis=0)
    global_effect = var_global - ref_global
    global_magnitude = float(np.linalg.norm(global_effect))

    # Local effect: per-residue difference in ±window around variant site
    idx = position - 1  # 0-based
    start = max(0, idx - window)
    end = min(len(ref_seq), idx + window + 1)

    ref_local = ref_repr[start:end, :]
    var_local = var_repr[start:end, :]
    local_diff = var_local - ref_local
    local_effect = local_diff.mean(axis=0)
    local_magnitude = float(np.linalg.norm(local_effect))

    # Site-specific: just the variant position itself
    site_diff = var_repr[idx, :] - ref_repr[idx, :]
    site_magnitude = float(np.linalg.norm(site_diff))

    # Masked marginal log-likelihood ratio
    llr = _masked_marginal_log_ratio(
        model, alphabet, batch_converter, device,
        ref_seq, position, ref_aa, alt_aa,
    )

    return {
        "global_effect": global_effect,
        "local_effect": local_effect,
        "site_effect": site_diff,
        "global_magnitude": global_magnitude,
        "local_magnitude": local_magnitude,
        "site_magnitude": site_magnitude,
        "log_likelihood_ratio": llr,
    }


def batch_compute_effects(
    model, alphabet, batch_converter, device,
    sequence_pairs: list,
    window: int = VARIANT_WINDOW,
    show_progress: bool = True,
) -> list:
    """
    Compute variant effects for all sequence pairs.

    Args:
        sequence_pairs: list of dicts from get_sequence_pairs()

    Returns:
        List of dicts, each containing the input metadata
        plus all fields from compute_variant_effect().
    """
    results = []
    pbar = tqdm(sequence_pairs, desc="Computing embeddings", disable=not show_progress)

    for pair in pbar:
        try:
            effect = compute_variant_effect(
                model, alphabet, batch_converter, device,
                pair["ref_seq"], pair["var_seq"], pair["position"],
                pair["ref_aa"], pair["alt_aa"],
                window=window,
            )
            entry = {
                "gene": pair["gene"],
                "rsid": pair["rsid"],
                "protein_id": pair["protein_id"],
                "ref_aa": pair["ref_aa"],
                "alt_aa": pair["alt_aa"],
                "position": pair["position"],
                "original_length": pair["original_length"],
            }
            entry.update(effect)
            results.append(entry)
        except Exception as e:
            print(f"  Warning: failed on {pair['gene']} ({pair['rsid']}): {e}")
            continue

    return results
