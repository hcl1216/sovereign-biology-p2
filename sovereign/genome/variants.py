"""
Variant annotation via Ensembl VEP REST API.
Queries the Variant Effect Predictor for consequence types,
filters for missense variants, and caches all responses.
"""

import time
import requests
import pandas as pd
from tqdm import tqdm

from sovereign.utils.cache import cache_get, cache_set
from sovereign.utils.config import (
    ENSEMBL_REST,
    ENSEMBL_VEP_BATCH_SIZE,
    ENSEMBL_RATE_LIMIT_PER_SEC,
)


def _vep_batch_query(rsids: list, retries: int = 3, backoff: float = 2.0) -> list:
    """
    POST a batch of rsIDs to Ensembl VEP.
    Returns list of VEP result dicts.
    """
    url = f"{ENSEMBL_REST}/vep/human/id"
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    payload = {"ids": rsids}

    for attempt in range(retries):
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=60)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 429:
                # Rate limited — back off
                wait = backoff * (2 ** attempt)
                time.sleep(wait)
                continue
            if resp.status_code in (400, 500, 503):
                wait = backoff * (2 ** attempt)
                time.sleep(wait)
                continue
            resp.raise_for_status()
        except requests.exceptions.RequestException:
            if attempt < retries - 1:
                time.sleep(backoff * (2 ** attempt))
                continue
            raise
    return []


def _extract_missense(vep_result: dict) -> dict | None:
    """
    Extract missense variant info from a single VEP result.
    Prefers canonical transcript (canonical=1), then ENST* transcripts.
    Uses transcript_id for protein lookup since protein_id is often absent.
    Returns dict with annotation fields, or None if not missense.
    """
    rsid = vep_result.get("id", "")
    transcript_consequences = vep_result.get("transcript_consequences", [])

    best_entry = None
    for tc in transcript_consequences:
        consequence_terms = tc.get("consequence_terms", [])
        if "missense_variant" not in consequence_terms:
            continue

        gene_symbol = tc.get("gene_symbol", "")
        transcript_id = tc.get("transcript_id", "")
        protein_id = tc.get("protein_id") or ""
        protein_start = tc.get("protein_start")
        amino_acids = tc.get("amino_acids", "")  # e.g. "A/V"
        is_canonical = tc.get("canonical", 0) == 1

        if not amino_acids or "/" not in amino_acids:
            continue
        if not protein_start:
            continue

        ref_aa, alt_aa = amino_acids.split("/")[:2]
        if len(ref_aa) != 1 or len(alt_aa) != 1:
            continue  # skip complex changes

        entry = {
            "rsid": rsid,
            "gene": gene_symbol,
            "transcript_id": transcript_id,
            "protein_id": protein_id,
            "protein_position": protein_start,
            "ref_aa": ref_aa,
            "alt_aa": alt_aa,
            "consequence": "missense_variant",
            "canonical": is_canonical,
        }

        # Prefer canonical transcript
        if is_canonical:
            return entry

        # Otherwise keep the first ENST entry
        if best_entry is None:
            best_entry = entry

    return best_entry


def annotate_variants(rsids: list, show_progress: bool = True) -> pd.DataFrame:
    """
    Annotate a list of rsIDs via Ensembl VEP.
    Filters for missense variants on canonical transcripts.
    Caches all API responses.

    Args:
        rsids: list of rsID strings
        show_progress: show tqdm progress bar

    Returns:
        DataFrame with columns: rsid, gene, transcript_id, protein_id,
        protein_position, ref_aa, alt_aa, consequence, canonical
    """
    missense = []
    uncached_rsids = []

    # Check cache first
    for rsid in rsids:
        cached = cache_get("vep", rsid)
        if cached is not None:
            if cached.get("is_missense", False):
                missense.append(cached["annotation"])
        else:
            uncached_rsids.append(rsid)

    if uncached_rsids:
        # Batch query uncached
        batches = [
            uncached_rsids[i : i + ENSEMBL_VEP_BATCH_SIZE]
            for i in range(0, len(uncached_rsids), ENSEMBL_VEP_BATCH_SIZE)
        ]

        pbar = tqdm(batches, desc="VEP annotation", disable=not show_progress)
        for batch in pbar:
            results = _vep_batch_query(batch)

            # Index results by ID for matching
            result_by_id = {}
            for r in results:
                rid = r.get("id", "")
                result_by_id[rid] = r

            for rsid in batch:
                if rsid in result_by_id:
                    ann = _extract_missense(result_by_id[rsid])
                    if ann is not None:
                        cache_set("vep", rsid, {"is_missense": True, "annotation": ann})
                        missense.append(ann)
                    else:
                        cache_set("vep", rsid, {"is_missense": False})
                else:
                    cache_set("vep", rsid, {"is_missense": False})

            # Respect rate limit
            time.sleep(1.0 / ENSEMBL_RATE_LIMIT_PER_SEC + 0.02)

    if not missense:
        return pd.DataFrame(
            columns=[
                "rsid", "gene", "transcript_id", "protein_id",
                "protein_position", "ref_aa", "alt_aa", "consequence", "canonical",
            ]
        )

    df = pd.DataFrame(missense)

    # Deduplicate: one variant per gene, prefer canonical transcript
    df = df.sort_values("canonical", ascending=False)
    df = df.drop_duplicates(subset=["gene"], keep="first")
    df = df.reset_index(drop=True)

    return df
