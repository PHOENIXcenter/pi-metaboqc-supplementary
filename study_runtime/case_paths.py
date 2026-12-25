"""Resolve shared study bundles from the supplementary checkout."""

import os

REPOSITORY = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))


def prepared_cases_root():
    """Return the directory consumed by study QC and downstream analyses."""
    return os.path.join(REPOSITORY, os.environ.get("PIMQC_CASE_OUTPUT") or os.path.join("data", "processed"))


def source_case_directory(study):
    """Return the public source directory for a study before table conversion."""
    source = os.environ.get("PIMQC_CASE_RAW") or os.path.join("data", "raw")
    return os.path.join(REPOSITORY, source, study)
