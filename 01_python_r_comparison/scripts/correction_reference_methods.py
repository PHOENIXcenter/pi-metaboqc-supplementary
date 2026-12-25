"""Measure full-fit agreement on the current, registered three-batch input."""
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[2] / "06_workflow_comparison")
import os
import numpy as np
import pandas as pd

from fit_pi_auto_workflow import save_json
import pimqc
from pimqc.processing.correction.regression import RegressionCorrector
from pimqc.processing.correction.serrf import SERRFCorrector
from pimqc.processing.correction.serrf_r import SERRFRCorrector, SERRF_UPSTREAM_COMMIT
from importlib.metadata import version
import platform
from pimqc.processing.correction.metanorm import MetanormRLOESSCorrector
from pimqc.processing.correction.rloess import NativeMetaNormRLOESSCorrector
from pimqc.processing.correction.cubic_spline import CUBIC_SPLINE, NOTAME_COMMIT, CubicSplineCorrector
from pimqc.processing.correction.qc_validation import build_feature_batch_qc_support, serialize_inject_order
from pimqc.processing.correction.qcrsc import QC_RSC, QCRSCCorrector
from pimqc.processing.r_backend import check_r_environment


def notame_reference(frame, qc, order, blank):
    """Run the installed notame 1.4.0 correction kernel independently, feature by feature."""
    import rpy2.robjects as ro

    fit = ro.r("""
        function(values, features, samples, qc, order) {
            stopifnot(as.character(packageVersion("notame")) == "1.4.0")
            x <- matrix(values, nrow=length(features), dimnames=list(features, samples))
            x[!is.finite(x) | x <= 0] <- NA_real_
            metadata <- data.frame(QC=ifelse(qc, "QC", "Sample"), Injection_order=order)
            spline <- getFromNamespace(".calc_cubic_spline", "notame")
            corrected <- t(vapply(seq_len(nrow(x)), function(i) {
                exp(spline(log(x[i, ]), metadata, TRUE, NULL, .5, 1.5))
            }, numeric(ncol(x))))
            dimnames(corrected) <- dimnames(x)
            corrected
        }
    """)
    active = frame.loc[:, ~blank]
    matrix = fit(ro.FloatVector(active.to_numpy().ravel(order="F")), ro.StrVector(active.index),
                 ro.StrVector(active.columns), ro.BoolVector(qc[~blank]), ro.FloatVector(order[~blank]))
    delivered = frame.copy()
    delivered.loc[:, ~blank] = pd.DataFrame(
        np.asarray(matrix), index=list(matrix.rownames), columns=list(matrix.colnames)
    )
    return delivered


def compare_correction_method(method, dataset, *, output_dir, n_jobs):
    if method == "notame-spline":  # Accept method names from previously saved study files.
        method = CUBIC_SPLINE
    out = os.fspath(output_dir)
    os.makedirs(out, exist_ok=True)
    frame = dataset.intensity
    meta = dataset.sample_metadata.loc[frame.columns]
    batch = meta["Batch"].to_numpy()
    types = meta["Sample Type"].to_numpy()
    qc = types == "QC"
    blank = types == "Blank"
    # Identical acquisition coordinates for the two independently fitted providers.
    order = meta["Inject Order"].to_numpy(dtype=float, copy=True)
    if method == CUBIC_SPLINE:
        offsets = dataset.context.extra_attrs.get("injection_order_offsets", {})
        order -= np.array([offsets.get(str(name), 0.) for name in batch])
    coordinate = "global observed"
    if method != CUBIC_SPLINE:
        order = serialize_inject_order(order, None if method == "QC-RFSC" else batch)
        coordinate = "global serial" if method == "QC-RFSC" else "batch-local serial"
    if method == QC_RSC:
        qc_counts = pd.Series(qc & ~blank).groupby(pd.Series(batch), sort=False).sum()
        if qc_counts.empty or int(qc_counts.min()) < 5:
            observed = qc_counts.to_dict()
            raise ValueError(
                "QC-RSC requires at least five QC samples in every Batch; "
                f"observed {observed}."
            )
    reference_package = {"QC-SVR":"masscleaner","MetaNorm-rLOESS":"metanorm","QC-RFSC":"statTarget",
                         CUBIC_SPLINE:"notame","SERRF":"ranger","QC-RLSC":"qcrlscR",
                         QC_RSC:"pmp"}[method]
    if method == CUBIC_SPLINE:
        import rpy2.robjects as ro

        configure_library = ro.r('function(section)  { source(file.path(section, "environment", "use_notame_library.R"), local = TRUE); use_notame_library(section) }')
        configure_library(ROOT)
    env = check_r_environment((reference_package,))
    if not env["available"]:
        raise RuntimeError(f"R reference unavailable: {reference_package}")
    save_json(os.path.join(out, method + "_R_environment.json"), env)
    matrices = []
    observed = np.isfinite(frame.to_numpy()) & (frame.to_numpy() > 0) & ~blank[None, :]
    model_support = np.ones(frame.shape, dtype=bool)
    manifest = None
    if method == "MetaNorm-rLOESS":
        manifest = build_feature_batch_qc_support(frame, batch, qc, order, blank_mask=blank)
        model_support = manifest["full_eligible"].loc[:, batch].to_numpy()
        pd.DataFrame(manifest["records"]).to_csv(os.path.join(out, "MetaNorm_support.csv"), index=False)
    elif method in {"SERRF", "QC-RLSC"}:
        support = build_feature_batch_qc_support(frame, batch, qc, order, blank_mask=blank)
        model_support = support["full_eligible"].loc[:, batch].to_numpy()
    elif method == QC_RSC:
        support = build_feature_batch_qc_support(
            frame, batch, qc, order, blank_mask=blank,
            min_qc_for_correction=5, min_distinct_orders=4,
        )
        model_support = support["full_eligible"].loc[:, batch].to_numpy()
    elif method == CUBIC_SPLINE:
        whole_series = np.full(len(qc), "global")
        support = build_feature_batch_qc_support(frame, whole_series, qc, order, blank_mask=blank)
        model_support = support["full_eligible"].loc[:, whole_series].to_numpy()
    for impl in ("python","r"):
        if method == CUBIC_SPLINE and impl == "r":
            label = "Cubic spline corrected"
            full = notame_reference(frame, qc, order, blank)
        else:
            if method == QC_RSC:
                estimator = QCRSCCorrector(implementation=impl)
                if impl == "python":
                    python_provenance = estimator.provenance
            elif method == "MetaNorm-rLOESS":
                estimator = (NativeMetaNormRLOESSCorrector(cv_folds=0) if impl == "python"
                             else MetanormRLOESSCorrector(random_state=123))
            elif method == "SERRF" and impl == "python":
                estimator = SERRFCorrector(n_estimators=500, n_corr_features=5, random_state=123, cv_folds=0, n_jobs=n_jobs)
            elif method == "SERRF":
                estimator = SERRFRCorrector(
                    source_path=os.path.join(ROOT, "environment", "Shiny-SERRF-fb19f2a-app.R"),
                    random_state=123, n_estimators=500, n_correlated_features=5, cv_folds=0, n_jobs=n_jobs,
                    source_mode="adapted",
                )
            elif method == CUBIC_SPLINE:
                estimator = CubicSplineCorrector(scope="global")
            else:
                estimator = RegressionCorrector(method, implementation=impl, n_jobs=n_jobs,
                                               rfsc_mode="statTarget-global", rf_n_tree=500,
                                               global_seed=123, model_seed=123)
            options = (
                {"support_manifest": manifest, "sample_type_array": types}
                if method == "MetaNorm-rLOESS" and impl == "r"
                else {"blank_mask": blank}
            )
            stages = estimator.fit_transform(frame, batch, qc, order, fold_ids=np.full(len(qc), -1), **options)
            label, result = next(iter(stages.items()))
            full = result[0]
        if not frame.index.equals(full.index) or not full.columns.equals(frame.columns):
            raise ValueError(f"{method}/{impl} output identity mismatch")
        full.to_csv(os.path.join(out, f"{method}_{impl}.csv.gz"), compression={"method":"gzip","compresslevel":1})
        matrices.append(full.to_numpy(dtype=float))
    a,b = matrices
    tested = observed & model_support
    eligible = tested & np.isfinite(a) & (a>0) & np.isfinite(b) & (b>0)
    if not eligible.any():
        raise ValueError("Empty comparison support")
    absolute = np.abs(a[eligible]-b[eligible])
    relative = absolute/np.abs(b[eligible])
    logerr = np.log2(a[eligible])-np.log2(b[eligible])
    # Reuse reference test tolerances only where the corresponding fixture specifies one.
    tolerances = {"QC-SVR":(1e-5,1e-5), "MetaNorm-rLOESS":(.01,1e-10), CUBIC_SPLINE:(2e-5,0)}
    rows = dict(method=method,reference=reference_package,stage=label,
                coordinate=coordinate,
                input_features=len(frame),
                injections=frame.shape[1],input_measured=int(observed.sum()),common=int(eligible.sum()),
                support_input_measured=int(tested.sum()),
                python_measured=int((tested & (a>0) & np.isfinite(a)).sum()),
                r_measured=int((tested & (b>0) & np.isfinite(b)).sum()),
                median_abs_error=float(np.median(absolute)), median_relative_error=float(np.median(relative)),
                p95_relative_error=float(np.quantile(relative,.95)),max_relative_error=float(np.max(relative)),
                rmse_log2=float(np.sqrt(np.mean(logerr**2))),seed=None if method == CUBIC_SPLINE else 123)
    if method == QC_RSC:
        rows.update(
            reference_function="pmp::QCRSC",
            spar=0,
            log=True,
            minQC=5,
            qc_label="QC",
            spar_lim="(-1.5, 1.5)",
            python_function=python_provenance["function"],
            python_selector=python_provenance["selector"],
            reference_selector=python_provenance["reference_selector"],
        )
    if method == CUBIC_SPLINE:
        rows.update(reference_function="notame:::.calc_cubic_spline", reference_commit=NOTAME_COMMIT,
                    scope="global", spar_selection="GCV", spar_range=[0.5, 1.5])
    if method in tolerances:
        rtol, atol = tolerances[method]
        rows.update(rtol=rtol,atol=atol,
                    within_tolerance=int(np.isclose(a[eligible],b[eligible],rtol=rtol,atol=atol).sum()))
    for provider, x in zip(("python","r"), matrices):
        common_qc = np.where(eligible[:,qc],x[:,qc],np.nan)
        common_qc = common_qc[np.isfinite(common_qc).sum(axis=1) >= 2]
        rsd = np.nanstd(common_qc,axis=1,ddof=1)/np.nanmean(common_qc,axis=1)
        rows[provider+"_median_qc_rsd"] = float(np.nanmedian(rsd)) if rsd.size else None
    rows.update(core_version=pimqc.__version__, package_version=env["packages"][reference_package]["version"],
                R=env["r_version"], python=platform.python_version(),
                sklearn=version("scikit-learn"), numpy=version("numpy"))
    if method == "SERRF":
        rows.update(reference_function="serrfR", reference_commit=SERRF_UPSTREAM_COMMIT,
                    trees=500, correlated_predictors=5, source_mode="adapted")
    save_json(os.path.join(out, method + "_agreement.json"), rows)
    return rows

