"""
Protein sequence fetching and variant sequence construction.
Fetches reference sequences from Ensembl, builds mutant sequences.
"""

import requests
import time
import pandas as pd
from tqdm import tqdm

from sovereign.utils.cache import cache_get, cache_set
from sovereign.utils.config import ENSEMBL_REST, ESM_MAX_SEQ_LEN


def get_reference_sequence(identifier: str) -> str | None:
    """
    Fetch a protein sequence from Ensembl by transcript ID or protein ID.
    The sequence/id endpoint with type=protein works for both ENST and ENSP IDs.
    Caches the result.

    Returns:
        Amino acid sequence string, or None on failure.
    """
    cached = cache_get("protein_seq", identifier)
    if cached is not None:
        return cached.get("sequence")

    url = f"{ENSEMBL_REST}/sequence/id/{identifier}"
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    params = {"type": "protein"}

    for attempt in range(3):
        try:
            resp = requests.get(url, headers=headers, params=params, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                seq = data.get("seq", "")
                if seq:
                    cache_set("protein_seq", identifier, {"sequence": seq})
                    return seq
                cache_set("protein_seq", identifier, {"sequence": None})
                return None
            if resp.status_code == 429:
                time.sleep(2 * (attempt + 1))
                continue
            cache_set("protein_seq", identifier, {"sequence": None})
            return None
        except requests.exceptions.RequestException:
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue
            cache_set("protein_seq", identifier, {"sequence": None})
            return None

    return None


def build_variant_sequence(ref_seq: str, position: int, alt_aa: str) -> str | None:
    """
    Construct a mutant protein sequence by substituting one amino acid.

    Args:
        ref_seq: reference amino acid sequence
        position: 1-based position of the variant
        alt_aa: alternative amino acid (single letter)

    Returns:
        Mutant sequence string, or None if position is out of range.
    """
    idx = position - 1  # convert to 0-based
    if idx < 0 or idx >= len(ref_seq):
        return None
    return ref_seq[:idx] + alt_aa + ref_seq[idx + 1 :]


def _truncate_around_site(seq: str, position: int, max_len: int = ESM_MAX_SEQ_LEN) -> tuple:
    """
    If sequence exceeds max_len, truncate symmetrically around the variant site.

    Returns:
        (truncated_seq, new_position_1based)
    """
    if len(seq) <= max_len:
        return seq, position

    idx = position - 1  # 0-based
    half = max_len // 2
    start = max(0, idx - half)
    end = start + max_len
    if end > len(seq):
        end = len(seq)
        start = max(0, end - max_len)

    new_idx = idx - start
    return seq[start:end], new_idx + 1  # back to 1-based


def get_sequence_pairs(
    annotated_variants: pd.DataFrame, show_progress: bool = True
) -> list:
    """
    For each annotated missense variant, fetch the reference protein sequence
    and construct the variant sequence.

    Args:
        annotated_variants: DataFrame from annotate_variants()

    Returns:
        List of dicts, each with:
            gene, rsid, protein_id, ref_seq, var_seq, position,
            ref_aa, alt_aa, original_length
    """
    pairs = []
    rows = list(annotated_variants.iterrows())
    pbar = tqdm(rows, desc="Fetching sequences", disable=not show_progress)

    for _, row in pbar:
        # Use protein_id if available, fall back to transcript_id
        seq_id = row["protein_id"] if row["protein_id"] else row["transcript_id"]
        if not seq_id:
            continue

        ref_seq = get_reference_sequence(seq_id)
        if not ref_seq:
            continue

        position = int(row["protein_position"])
        alt_aa = row["alt_aa"]
        ref_aa = row["ref_aa"]

        # Verify the reference amino acid matches
        idx = position - 1
        if idx < 0 or idx >= len(ref_seq):
            continue
        if ref_seq[idx] != ref_aa:
            # Mismatch — skip this variant
            continue

        var_seq = build_variant_sequence(ref_seq, position, alt_aa)
        if var_seq is None:
            continue

        original_length = len(ref_seq)

        # Truncate if needed for ESM-2
        ref_trunc, new_pos = _truncate_around_site(ref_seq, position)
        var_trunc, _ = _truncate_around_site(var_seq, position)

        pairs.append(
            {
                "gene": row["gene"],
                "rsid": row["rsid"],
                "protein_id": seq_id,
                "ref_seq": ref_trunc,
                "var_seq": var_trunc,
                "position": new_pos,
                "ref_aa": ref_aa,
                "alt_aa": alt_aa,
                "original_length": original_length,
            }
        )

        # Small delay to be polite to Ensembl
        time.sleep(0.07)

    return pairs
