"""Export the trusted local π fit once, during fitting. Reports only read CSV files."""
import pickle
from tempfile import TemporaryDirectory
from pathlib import Path

import pandas as pd
import numpy as np

from run_native_full_workflows import _sha256, _write_json
from workflow_report import portable_dir, read_json
from fig4_metrics import METHODS


def load_checkpoint(run, stage):
    directory = run / ".checkpoints/pi_auto"
    matches = list(directory.glob(stage + "StageRunner_*.pkl"))
    if len(matches) != 1:
        raise ValueError(f"Expected one {stage} checkpoint in {directory}, found {len(matches)}.")
    path = matches[0]
    # The historical fit has a signed-off checksum record. Check it before loading.
    record = run / "figure4/Fig4_Sources.json"
    if record.exists():
        sources = read_json(record)
        source = (sources["correction_checkpoint"] if stage == "Correction" else
                  sources["workflows"]["pi_auto"]["qc_endpoint_source"])
        if _sha256(path) != source["sha256"]:
            raise ValueError(f"Checkpoint checksum mismatch for {stage}.")
    with path.open("rb") as stream:
        item = pickle.load(stream)
    if item["identity"]["runner"] != stage + "StageRunner":
        raise ValueError(f"Unexpected checkpoint identity in {path}")
    return item["result"]


def export_portable(run, verified):
    from fit_pi_auto_workflow import _linearize_pi_final

    folder = portable_dir(run)
    if folder.exists():
        raise FileExistsError(f"Portable matrices already exist at {folder}")
    raw, status = verified["raw"], verified["status"]["pi_auto"]
    data = load_checkpoint(run, "Normalization").data
    attrs = data.context.extra_attrs
    endpoint = _linearize_pi_final(data.intensity, attrs["value_scale"], attrs)
    final = verified["finals"]["pi_auto"]
    np.testing.assert_allclose(endpoint.loc[final.index, final.columns], final, rtol=1e-10, atol=1e-10)
    audit = load_checkpoint(run, "Correction").audit
    selected = audit.selected_label
    if selected != status["correction_auto_profile"]["selected_label"]:
        raise ValueError("Selected correction method differs from the verified fit.")
    methods = list(dict.fromkeys([selected, *METHODS]))
    manifest = dict(inputs=verified["sources"], selected=selected,
                    pi_status_sha256=_sha256(run / "workflows/demo/pi_auto/base/status.json"),
                    normalization=attrs.get("norm_method", status["selected_methods"]["normalization"]),
                    conditional_scores={}, methods=methods)
    compression = {"method": "gzip", "mtime": 0}
    with TemporaryDirectory(dir=folder.parent) as tmp:
        dest = Path(tmp) / "portable"
        dest.mkdir()
        endpoint.to_csv(dest / "normalized_linear.csv.gz", compression=compression)
        for method in methods:
            candidate = audit.candidate_results[method]
            original = candidate["stage_dfs"]["Original"]
            if not original.columns.get_level_values("Sample Name").equals(raw.columns):
                raise ValueError(f"Sample order differs for {method}.")
            np.testing.assert_allclose(original, raw.loc[original.index], rtol=1e-10, atol=1e-10)
            for key, frames in (("full", "stage_dfs"), ("oof", "stage_oof_dfs")):
                frame = next(reversed(candidate[frames].values()))
                if not frame.index.equals(original.index) or not frame.columns.equals(original.columns):
                    raise ValueError(f"Mismatched identifiers for {method} {key}.")
                values = frame.copy()
                values.columns = raw.columns
                mask = pd.DataFrame(np.asarray(frame.attrs["evaluation_support_mask"], dtype=bool),
                                    index=values.index, columns=values.columns)
                values.to_csv(dest / f"{method}_{key}.csv.gz", compression=compression)
                mask.astype("uint8").to_csv(dest / f"{method}_{key}_mask.csv.gz", compression=compression)
            constraint = candidate["oof_constraint"]
            pd.DataFrame(constraint["feature_evidence"]).to_csv(
                dest / f"{method}_evidence.csv.gz", index=False, compression=compression)
            manifest["conditional_scores"][method] = constraint["conditional_score"]
        manifest["sha256"] = {p.name: _sha256(p) for p in sorted(dest.iterdir())}
        _write_json(dest / "manifest.json", manifest)
        dest.rename(folder)
    return folder
