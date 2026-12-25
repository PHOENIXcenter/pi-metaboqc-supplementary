"""Apply PCPFM's documented feature-table workflow to common study inputs."""

import argparse
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from study_runtime.file_identity import file_sha256


PCPFM_VERSION = "1.1.3"
SCIPY_VERSION = "1.13.1"
INSTALL_HELP = (
    f"Install pcpfm=={PCPFM_VERSION} and its declared dependencies. "
    "PCPFM pins scipy==1.13.1. A different SciPy version requires an explicit, recorded compatibility trial."
)
FEATURE_FIELDS = (
    "id_number", "mz", "rtime", "rtime_left_base", "rtime_right_base",
    "parent_masstrack_id", "peak_area", "cSelectivity", "goodness_fitting", "snr",
    "detection_counts",
)


def backend_version():
    """Verify the reference package before starting any numerical work."""
    try:
        installed = version("pcpfm")
    except PackageNotFoundError as exc:
        raise RuntimeError(INSTALL_HELP) from exc
    if installed != PCPFM_VERSION:
        raise RuntimeError(f"Expected PCPFM {PCPFM_VERSION}, found {installed}.")
    return installed


def check_pcpfm_environment(*, allow_scipy_mismatch=False):
    """Resolve the actual reference implementation and numerical dependencies."""
    installed = backend_version()
    try:
        from pcpfm.Acquisition import Acquisition
        from pcpfm.Experiment import Experiment
        from pcpfm.FeatureTable import FeatureTable
        from combat.pycombat import pycombat
    except ImportError as exc:
        raise RuntimeError(f"The PCPFM feature-table API cannot load: {exc}. {INSTALL_HELP}") from exc
    dependencies = ("combat", "matchms", "numpy", "pandas", "scipy")
    try:
        packages = {name: version(name) for name in dependencies}
    except PackageNotFoundError as exc:
        raise RuntimeError(f"The PCPFM runtime is missing {exc.name}. {INSTALL_HELP}") from exc
    matches_scipy_pin = packages["scipy"] == SCIPY_VERSION
    if not matches_scipy_pin and not allow_scipy_mismatch:
        raise RuntimeError(f"PCPFM {installed} declares scipy=={SCIPY_VERSION}. {INSTALL_HELP}")
    modules = [api.__module__ for api in (Acquisition, Experiment, FeatureTable, pycombat)]
    modules.append("pcpfm.utils")
    return {"pcpfm": installed, "python": sys.version, "dependency_versions": packages,
            "matches_scipy_pin": matches_scipy_pin,
            "module_sha256": {name: file_sha256(find_spec(name).origin) for name in modules}}


def run(dataset, scenario, *, inputs, output_root, allow_scipy_mismatch=False):
    """Fit study and pooled QC together and publish the study endpoint separately."""
    full_started = perf_counter()
    runtime = check_pcpfm_environment(allow_scipy_mismatch=allow_scipy_mismatch)
    from pcpfm.Acquisition import Acquisition
    from pcpfm.Experiment import Experiment
    from pcpfm.FeatureTable import FeatureTable

    source = Path(inputs) / dataset
    intensity = source / scenario / "intensity.csv"
    metadata = source / "metadata.csv"
    manifest = json.loads((source / scenario / "manifest.json").read_text(encoding="utf-8"))
    if (manifest["dataset"], manifest["scenario"]) != (dataset, scenario):
        raise ValueError(f"Prepared manifest identity differs from {dataset}/{scenario}.")
    for key, path in (("matrix_sha256", intensity), ("metadata_sha256", metadata)):
        if file_sha256(path) != manifest[key]:
            raise ValueError(f"Prepared input failed its checksum: {path}")
    matrix = pd.read_csv(intensity, index_col=0, float_precision="round_trip",
                         converters={0: str})
    source_meta = pd.read_csv(metadata, dtype={"Sample Name": str, "Batch": str}).set_index("Sample Name")
    if (not matrix.index.is_unique or not matrix.columns.is_unique or not source_meta.index.is_unique
            or not matrix.columns.equals(source_meta.index) or list(matrix.shape) != manifest["shape"]):
        raise ValueError(f"Prepared sample or feature identities do not align for {dataset}/{scenario}.")
    input_blank_samples = int(source_meta["Sample Type"].eq("Blank").sum())
    meta = source_meta.copy()
    if (not meta["Sample Type"].isin(["Blank", "QC", "Sample"]).all()
            or not meta["Batch"].notna().all()
            or not meta["Sample Type"].eq("Sample").any()
            or not meta["Sample Type"].eq("Blank").any()):
        raise ValueError("Expected Blank, study/QC roles and explicit batch labels in the shared feature table.")
    if matrix.columns.intersection(FEATURE_FIELDS).size:
        raise ValueError("A sample name collides with a PCPFM feature metadata field.")

    dest = Path(output_root) / "workflows" / dataset / "pcpfm" / scenario
    exp = Experiment(dataset, str(dest))
    exp.acquisitions = [Acquisition(name, metadata_tags={"Sample Type": role, "Batch": batch},
                                    experiment=exp)
                        for name, role, batch in meta[["Sample Type", "Batch"]].itertuples(name=None)]
    feature_metadata = pd.DataFrame(index=matrix.index, columns=FEATURE_FIELDS)
    feature_metadata["id_number"] = matrix.index
    # PCPFM's shared-table operations only require IDs and intensity columns.
    # The unused Asari peak descriptors are unavailable on the shared input.
    table = FeatureTable(pd.concat([feature_metadata, matrix.fillna(0.0)], axis=1), exp, "shared")
    study_ids = meta.index[meta["Sample Type"].eq("Sample")]
    qc_ids = meta.index[meta["Sample Type"].eq("QC")]

    steps = []

    def stage(name, operation, **kwargs):
        started = perf_counter()
        operation(**kwargs)
        # The PCPFM CLI's default FeatureTable.save() does this after each step.
        table.drop_invariants()
        values = table.feature_table.loc[:, table.sample_columns]
        if not values.columns.equals(meta.index):
            raise ValueError(f"PCPFM {name} changed the active sample identities.")
        if values.empty or not np.isfinite(values.to_numpy()).all():
            raise ValueError(f"PCPFM {name} returned an empty or non-finite matrix.")
        steps.append({"operation": name, "parameters": kwargs, "features": len(values),
                      "study_samples": len(study_ids), "qc_samples": len(qc_ids),
                      "blank_samples": int(meta["Sample Type"].eq("Blank").sum()),
                      "seconds": perf_counter() - started})

    stage("blank_mask", table.blank_mask, blank_value="Blank", sample_value="Sample",
          query_field="Sample Type", blank_intensity_ratio=3, by_batch="Batch", logic_mode="or")
    table.drop_samples_by_field("Blank", "Sample Type")
    table.drop_invariants()
    meta = meta.loc[meta["Sample Type"].isin(["QC", "Sample"])].copy()
    matrix = matrix.loc[:, meta.index]
    study_ids = meta.index[meta["Sample Type"].eq("Sample")]
    qc_ids = meta.index[meta["Sample Type"].eq("QC")]

    stage("TIC_normalize", table.TIC_normalize, tic_normalization_percentile=0.90,
          normalize_mode="median")
    stage("drop_missing_features", table.drop_missing_features, drop_percentile=0.25)
    stage("impute_missing_features", table.impute_missing_features, ratio=0.5, method="min")
    batch_sizes = meta.loc[table.sample_columns, "Batch"].value_counts()
    if len(batch_sizes) > 1:
        if batch_sizes.min() < 2:
            raise ValueError("PCPFM ComBat requires at least two acquisitions per batch.")
        stage("batch_correct", table.batch_correct, by_batch="Batch")

    def matrix_view():
        return table.feature_table.set_index("id_number").loc[:, table.sample_columns].rename_axis(matrix.index.name)

    corrected = matrix_view()
    stage("log_transform", table.log_transform, log_mode="log2")
    final = matrix_view()
    linear = corrected.loc[final.index, final.columns]
    if not np.allclose(final.to_numpy(), np.log2(linear.to_numpy() + 1), rtol=1e-12, atol=1e-12):
        raise ValueError("PCPFM's final output differs from its documented log2(x + 1) transform.")

    dest.parent.mkdir(parents=True, exist_ok=True)
    files = {
        "corrected.csv.gz": corrected,
        "final_linear.csv.gz": linear.loc[:, study_ids],
        "final.csv.gz": final.loc[:, study_ids],
    }
    status = {
        "status": "ok", "dataset": dataset, "scenario": scenario, "arm": "pcpfm",
        "package_version": runtime["pcpfm"], "runtime": runtime,
        "reference": "https://doi.org/10.1371/journal.pcbi.1011912",
        "input_manifest": manifest, "source_sha256": file_sha256(__file__),
        "input_study_samples": len(study_ids), "input_qc_samples": len(qc_ids),
        "n_qualified": len(final), "n_actual": len(study_ids),
        "input_blank_samples": input_blank_samples,
        "blank_samples_removed_after_native_mask": input_blank_samples,
        "blank_handling": "PCPFM blank_mask, sample/blank mean ratio >= 3 by batch, or logic, then remove Blank injections",
        "batch_correction": "native ComBat" if len(batch_sizes) > 1 else "one batch",
        "fit_roles": ["Sample", "QC"],
        "corrected_scale": "linear",
        "outer_qc": "unavailable: pooled QCs fitted jointly and no verified prediction adapter",
        "final_scale": "log2", "final_transform": "log2(x + 1)", "steps": steps,
        "final_linear_scale": "linear",
        "final_linear_method": "exact inverse of native log2(x + 1) on the Study-only delivered feature set",
    }
    with TemporaryDirectory(prefix=f".{scenario}-", dir=dest.parent) as directory:
        staging = Path(directory)
        for name, frame in files.items():
            frame.to_csv(staging / name, compression={"method": "gzip", "mtime": 0})
        status["output_sha256"] = {name: file_sha256(staging / name) for name in files}
        status["elapsed_seconds"] = perf_counter() - full_started
        (staging / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        dest.mkdir(exist_ok=True)
        for name in (*files, "status.json"):
            (staging / name).replace(dest / name)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?")
    parser.add_argument("inputs", type=Path, nargs="?")
    parser.add_argument("output_root", type=Path, nargs="?")
    parser.add_argument("--scenario", action="append")
    parser.add_argument("--check", action="store_true", help="Print validated package and source identity as JSON.")
    parser.add_argument("--allow-scipy-mismatch", action="store_true",
                        help="Run a compatibility trial with a different SciPy version.")
    arguments = parser.parse_args()
    if arguments.check:
        try:
            print(json.dumps(check_pcpfm_environment(allow_scipy_mismatch=arguments.allow_scipy_mismatch)))
        except RuntimeError as exc:
            parser.exit(2, f"{exc}\n")
    else:
        if not all((arguments.dataset, arguments.inputs, arguments.output_root)):
            parser.error("dataset, inputs and output_root are required for a fit")
        for name in arguments.scenario or ["base"]:
            run(arguments.dataset, name, inputs=arguments.inputs, output_root=arguments.output_root,
                allow_scipy_mismatch=arguments.allow_scipy_mismatch)
