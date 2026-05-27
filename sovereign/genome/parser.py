"""
Consumer genome file parsers.
Handles 23andMe and AncestryDNA raw data formats.
"""

import pandas as pd
from pathlib import Path


def detect_format(filepath: str) -> str:
    """Auto-detect genome file format from header lines."""
    with open(filepath, "r") as f:
        for line in f:
            if line.startswith("#"):
                if "23andMe" in line or "23andme" in line:
                    return "23andme"
                if "AncestryDNA" in line or "Ancestry" in line:
                    return "ancestrydna"
                continue
            # First data line — infer from columns
            parts = line.strip().split("\t")
            if len(parts) == 4:
                return "23andme"
            parts = line.strip().split(",")
            if len(parts) == 5:
                return "ancestrydna"
            break
    return "23andme"  # default fallback


def parse_23andme(filepath: str) -> dict:
    """
    Parse a 23andMe raw data file.

    Returns:
        dict mapping rsid -> genotype string (e.g. 'AG', 'CC', '--')
    """
    variants = {}
    with open(filepath, "r") as f:
        for line in f:
            if line.startswith("#") or line.strip() == "":
                continue
            parts = line.strip().split("\t")
            if len(parts) < 4:
                continue
            rsid = parts[0]
            genotype = parts[3]
            if genotype != "--" and rsid.startswith("rs"):
                variants[rsid] = genotype
    return variants


def parse_ancestrydna(filepath: str) -> dict:
    """
    Parse an AncestryDNA raw data file.

    Returns:
        dict mapping rsid -> genotype string
    """
    variants = {}
    with open(filepath, "r") as f:
        for line in f:
            if line.startswith("#") or line.strip() == "":
                continue
            parts = line.strip().split("\t")
            if len(parts) < 5:
                # Try comma-separated
                parts = line.strip().split(",")
            if len(parts) < 5:
                continue
            rsid = parts[0]
            allele1 = parts[3]
            allele2 = parts[4]
            if allele1 != "0" and allele2 != "0" and rsid.startswith("rs"):
                variants[rsid] = allele1 + allele2
    return variants


def parse_genome(filepath: str) -> dict:
    """
    Auto-detect format and parse.

    Returns:
        dict mapping rsid -> genotype string
    """
    fmt = detect_format(filepath)
    if fmt == "ancestrydna":
        return parse_ancestrydna(filepath)
    return parse_23andme(filepath)
