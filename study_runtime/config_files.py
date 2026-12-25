"""Preserve the inputs that define a fitted study configuration."""

import hashlib
import json
from pathlib import Path
import shutil

from .file_identity import file_sha256


def config_sha256(primary):
    """Fingerprint both layers, retaining the raw-file digest for single-file runs."""
    from pimqc.io import pipeline_config_paths

    paths = pipeline_config_paths(primary)
    if len(paths) == 1:
        return file_sha256(paths[0])
    # The primary bytes specify the companion's relative path. Ordered hashes
    # identify both inputs even when the whole study is moved to another PC.
    hashes = [file_sha256(path) for path in paths]
    return hashlib.sha256(json.dumps(hashes, separators=(",", ":")).encode()).hexdigest()


def copy_study_parameters(primary, destination):
    """Copy a study's primary and declared companion into a portable bundle."""
    from pimqc.io import pipeline_config_paths

    primary, *advanced = pipeline_config_paths(primary)
    destination = Path(destination)
    sources = [(primary, destination / "pipeline_parameters.toml")]
    for layer in advanced:
        if not layer.is_relative_to(primary.parent):
            raise ValueError(f"Place {layer} inside {primary.parent} to export a self-contained study bundle.")
        target = destination / layer.relative_to(primary.parent)
        if target == sources[0][1]:
            raise ValueError(f"The advanced configuration would overwrite the exported primary file: {layer}")
        sources.append((layer, target))
    # Publish the referenced file first. Exact source bytes preserve fingerprints.
    for source, target in reversed(sources):
        if not target.is_file() or file_sha256(target) != file_sha256(source):
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    return [target for _, target in sources]
