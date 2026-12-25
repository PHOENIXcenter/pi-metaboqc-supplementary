"""Compute Figure 4 from verified native workflow outputs. No models are fitted here."""

from pathlib import Path

import numpy as np
import pandas as pd

from pimqc.processing.correction.oof_consistency import original_oof_support
from pimqc.processing.correction.qc_validation import (
    QCSupportPolicy, build_feature_batch_qc_support, validate_fold_manifest,
)
from pimqc.statistics.dispersion import stable_cv, stable_d_ratio
from run_native_full_workflows import ARMS, _read_matrix, _sha256
from workflow_report import verify_portable, verify_run

WORKFLOWS = {"pi_auto": "π-MetaboQC", "pmp": "pmp", "notame": "notame", "pcpfm": "PCPFM"}
METHODS = ("TIGER", "SERRF", "QC-RSC")
STATES = ("Raw", "Full fit", "Held-out")
D_RATIO = "100 × SD(QC) / sqrt(SD(QC)^2 + SD(Study)^2); sample SDs; π-MetaboQC convention"
ENDPOINTS = {
    "pmp": ("imputed.csv.gz", "After PQN and KNN imputation, before glog"),
    "notame": ("corrected.csv.gz", "Last matrix with QC, before Study-only random forest imputation"),
    "pcpfm": ("corrected.csv.gz", "After median TIC scaling, imputation and ComBat, before log2(x + 1)"),
}


def positive(matrix):
    return matrix.where(np.isfinite(matrix) & matrix.gt(0))


def rsd(matrix):
    values = pd.Series(100 * stable_cv(matrix.to_numpy(float)), index=matrix.index)
    return values.where(matrix.count(axis=1).ge(3))


def d_ratio(qc, study):
    values = pd.Series(stable_d_ratio(qc.to_numpy(float), study.to_numpy(float)), index=qc.index)
    return values.where(qc.count(axis=1).ge(3) & study.count(axis=1).ge(3))


def endpoint_metrics(qc, study, final_study):
    return {"QC-RSD": rsd(qc), "D-ratio": d_ratio(qc, study), "Sample-RSD": rsd(final_study)}


def record(root, path):
    return {"path": path.relative_to(root).as_posix(), "sha256": _sha256(path)}


def panel_a(root, raw, meta, finals, status, pi_endpoint, provenance):
    qc = meta.index[meta["Sample Type"].eq("QC")]
    study = meta.index[meta["Sample Type"].eq("Sample")]
    rows = []
    for arm, workflow in WORKFLOWS.items():
        final = positive(finals[arm])
        features = final.index
        folder = root / "workflows/demo" / arm / "base"
        if arm == "pi_auto":
            endpoint, stage = pi_endpoint
        else:
            name, stage = ENDPOINTS[arm]
            if name not in status[arm]["output_sha256"]:
                raise ValueError(f"{name} is missing a verified endpoint checksum for {arm}.")
            path = folder / name
            endpoint = _read_matrix(path)
            provenance[arm]["qc_endpoint_source"] = record(root, path)
        cols = qc.append(study)
        x = positive(raw.loc[features, cols])
        y = positive(endpoint.loc[features, cols])
        if arm != "notame":
            np.testing.assert_allclose(y[study], final[study], rtol=1e-10, atol=1e-10, equal_nan=True)
        final = final[study]
        provenance[arm].update(qc_endpoint=stage, retained_features=len(features),
                               final_study_source=record(root, folder / "final_linear.csv.gz"))
        paired = x.notna() & y.notna()
        paired_study = x[study].notna() & final.notna()
        sides = (
            ("available", "Raw", x[qc], x[study], x[study]),
            ("available", "Workflow endpoint", y[qc], y[study], final),
            ("matched", "Raw", x[qc].where(paired[qc]), x[study].where(paired[study]),
             x[study].where(paired_study)),
            ("matched", "Workflow endpoint", y[qc].where(paired[qc]), y[study].where(paired[study]),
             final.where(paired_study)),
        )
        for support, state, q, s, f in sides:
            metrics = endpoint_metrics(q, s, f)
            for name, values in metrics.items():
                rows.append(pd.DataFrame({
                    "feature_id": features, "arm": arm, "workflow": workflow,
                    "metric": name, "state": state, "support": support, "value_pct": values.to_numpy(),
                    "qc_observations": q.count(axis=1).to_numpy() if name != "Sample-RSD" else None,
                    "study_observations": ((s if name == "D-ratio" else f).count(axis=1).to_numpy()
                                           if name != "QC-RSD" else None),
                    "stage": ("Raw" if state == "Raw" else
                              "Final Study matrix" if name == "Sample-RSD" else stage),
                }))
    return pd.concat(rows, ignore_index=True)


class HeldOutQC:
    """Reconstruct the native audit's common raw, full and held-out support."""

    def __init__(self, raw, meta, folds, policy):
        self.ids = meta.index
        self.batches = meta["Batch"].to_numpy(str)
        self.batch_ids = list(pd.unique(self.batches))
        self.qc = meta["Sample Type"].eq("QC").to_numpy()
        self.study = meta["Sample Type"].eq("Sample").to_numpy()
        self.order = meta["Inject Order"].to_numpy(float)
        self.fold_ids = validate_fold_manifest(folds, self.ids, self.batches, self.qc, self.order)
        self.policy = policy
        self.raw = raw.loc[:, self.ids]

    def pi_inputs(self, folder, method):
        projected = []
        for key in ("full", "oof"):
            frame = _read_matrix(folder / f"{method}_{key}.csv.gz")
            mask = _read_matrix(folder / f"{method}_{key}_mask.csv.gz")
            if (not frame.columns.equals(self.ids) or not mask.columns.equals(frame.columns)
                    or not mask.index.equals(frame.index) or not np.isin(mask, [0, 1]).all()):
                raise ValueError(f"Invalid alignment or mask in {method} {key}.")
            projected.append(frame.where(mask.astype(bool)))
        full, held = projected
        if not full.index.equals(held.index):
            raise ValueError(f"Feature order differs between full and held-out {method} fits.")
        evidence = pd.read_csv(folder / f"{method}_evidence.csv.gz", dtype={"feature_id": str},
                               float_precision="round_trip").set_index("feature_id", verify_integrity=True)
        return self.raw.loc[full.index], full, held, evidence

    def native_evidence(self, raw, full, held, evidence):
        policy = self.policy
        qualified = build_feature_batch_qc_support(
            raw, self.batches, self.qc, self.order, blank_mask=~(self.qc | self.study),
            fold_ids=self.fold_ids, support_policy=policy,
        )["oof_eligible"].loc[:, self.batches].to_numpy(bool)
        support = original_oof_support(
            raw, self.batches, self.qc, self.study, self.fold_ids, qualified
        ).to_numpy(bool)
        for frame in (full, held):
            values = frame.to_numpy(float)
            support &= np.isfinite(values) & (values > 0)
        for batch in self.batch_ids:
            here = self.batches == batch
            qualifies = ((support[:, here & self.qc].sum(axis=1) >= 3)
                         & (support[:, here & self.study].sum(axis=1) >= 3))
            support[:, here] &= qualifies[:, None]
        frames = {state: frame.where(support).loc[evidence.index, self.qc]
                  for state, frame in zip(STATES, (raw, full, held))}
        np.testing.assert_array_equal(frames["Raw"].count(axis=1), evidence["paired_qc_count"])
        return frames

    def pi(self, folder, method):
        raw, full, held, evidence = self.pi_inputs(folder, method)
        return self.native_evidence(raw, full, held, evidence.loc[evidence.paired])

    def pmp(self, root):
        folder = root / "workflows/demo/pmp/base"
        raw = self.raw
        full = _read_matrix(folder / "corrected.csv.gz").reindex_like(raw)
        held = _read_matrix(folder / "pmp_holdout_oof_qc.csv.gz").reindex_like(raw)
        held.loc[:, self.study] = full.loc[:, self.study]
        evidence = pd.read_csv(folder / "pmp_holdout_consistency_features.csv", dtype={"feature_id": str})
        evidence = evidence.loc[evidence.paired].set_index("feature_id", verify_integrity=True)
        return self.native_evidence(raw, full, held, evidence)

    def batch_support(self, matrix):
        batches = self.batches[self.qc]
        return pd.DataFrame({b: matrix.loc[:, batches == b].count(axis=1) for b in self.batch_ids})

    def scopes(self, include_pooled):
        batches = self.batches[self.qc]
        out = {b: batches == b for b in self.batch_ids}
        if include_pooled:
            out["Pooled"] = np.ones(len(batches), dtype=bool)
        return out

    def summarize(self, frames, *, include_pooled, **labels):
        rows = []
        for scope, subset in self.scopes(include_pooled).items():
            for state, frame in frames.items():
                part = frame.loc[:, subset]
                rows.append(pd.DataFrame(dict(feature_id=part.index, scope=scope, state=state,
                                              value_pct=rsd(part).to_numpy(),
                                              qc_observations=part.count(axis=1).to_numpy(), **labels)))
        return pd.concat(rows, ignore_index=True)


def prepare_figure_data(root, verified=None):
    root = Path(root).resolve()
    run = verify_run(root) if verified is None else verified
    raw, meta, final = run["raw"], run["meta"], run["finals"]
    info, status = run["info"], run["status"]
    folder, manifest = verify_portable(root, run)
    selected = manifest["selected"]
    if selected != status["pi_auto"]["correction_auto_profile"]["selected_label"]:
        raise ValueError("Correction selection differs from the π-MetaboQC run.")
    pi_endpoint = (_read_matrix(folder / "normalized_linear.csv.gz"),
                   f"After {manifest['normalization']} normalization")
    provenance = {arm: {"status": record(root, root / "workflows/demo" / arm / "base/status.json")}
                  for arm in ARMS}
    provenance["pi_auto"]["qc_endpoint_source"] = record(folder, folder / "normalized_linear.csv.gz")
    a = panel_a(root, raw, meta, final, status, pi_endpoint, provenance)

    evaluator = HeldOutQC(raw, meta, run["folds"], QCSupportPolicy(**info["qc_support_policy"]))
    pi_candidates = {m: evaluator.pi(folder, m) for m in dict.fromkeys([selected, *METHODS])}
    native = {"pi_auto": pi_candidates[selected], "pmp": evaluator.pmp(root)}
    b_tables, masks = [], []
    for arm, frames in native.items():
        features = final[arm].index.intersection(frames["Raw"].index, sort=False)
        eligible = evaluator.batch_support(frames["Raw"].loc[features]).ge(3).all(axis=1)
        subset = {state: x.loc[eligible[eligible].index] for state, x in frames.items()}
        label = selected if arm == "pi_auto" else "QC-RSC"
        b_tables.append(evaluator.summarize(subset, include_pooled=True, arm=arm,
                                            workflow=WORKFLOWS[arm], method=label))
        mask = subset["Raw"].notna()
        masks.append(mask.rename_axis("feature_id").reset_index().assign(panel="B", group=arm))
    b = pd.concat(b_tables, ignore_index=True)

    shared = pi_candidates[METHODS[0]]["Raw"].notna()
    for method in METHODS[1:]:
        shared = (
            shared & pi_candidates[method]["Raw"].notna().reindex(index=shared.index, columns=shared.columns,
                                                                   fill_value=False))
    eligible = evaluator.batch_support(shared.where(shared)).ge(3).all(axis=1)
    shared = shared.loc[eligible]
    c = pd.concat([evaluator.summarize(
        {state: frame.loc[shared.index].where(shared) for state, frame in pi_candidates[method].items()},
        include_pooled=True, method=method,
    ) for method in METHODS], ignore_index=True)
    if c.value_pct.isna().any() or b.value_pct.isna().any():
        raise ValueError("Undefined QC-RSD on the matched Figure 4 support.")
    counts = c.loc[
        c.method.eq(METHODS[0]) & c.state.eq("Raw") & c.scope.ne("Pooled")]
    masks.append(shared.rename_axis("feature_id").reset_index().assign(panel="C", group="common"))
    support = pd.concat(masks, ignore_index=True).melt(
        id_vars=["feature_id", "panel", "group"], var_name="sample_id", value_name="paired")
    support = support.loc[support.paired, ["panel", "group", "feature_id", "sample_id"]]
    details = dict(input_records=run["sources"], batch_role_counts=info["batch_role_counts"],
                   qc_folds=info["qc_fold_options"], workflows=provenance,
                   portable_inputs=manifest, pmp_holdout=run["diagnostic"],
                   d_ratio=D_RATIO, pi_selected_method=selected, candidate_methods=list(METHODS),
                   matched_candidate_features=len(shared), matched_candidate_qc_cells=int(counts.qc_observations.sum()),
                   pooled_candidate_qc_cells=int(c.loc[
                       c.method.eq(METHODS[0]) & c.state.eq("Raw") & c.scope.eq("Pooled"),
                       "qc_observations"].sum()),
                   refit_for_figure=False)
    return a, b, c, support, details
