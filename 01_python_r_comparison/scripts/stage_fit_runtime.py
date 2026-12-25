"""Shared Full-fit estimators and portable R package discovery for stage comparisons."""
import importlib.metadata
import os
from pathlib import Path
import sys

SECTION = Path(__file__).resolve().parents[1]
ROOT = SECTION.parent

R_PACKAGES = (
    "qcrlscR",
    "pmp",
    "statTarget",
    "masscleaner",
    "metanorm",
    "ranger",
    "WaveICA2.0",
    "ruv",
    "pcaMethods",
    "imputeLCMD",
    "missForest",
    "vsn",
)


def stage(method):
    return (
        "imputation"
        if method in ("BPCA", "QRILC", "RF")
        else "normalization"
        if method == "VSN"
        else "correction"
    )


def processor(method, backend, seed, data, params, workers):
    from copy import deepcopy
    from pimqc import SignalCorrector, MissingValueImputer, DataNormalizer

    cfg = deepcopy(params)
    cfg["Dataset"]["global_seed"] = seed
    common = {
        "pipeline_params": cfg,
        "implementation": backend,
        "global_seed": seed,
    }
    if stage(method) == "correction":
        options = dict(base_est=method, n_jobs=workers, model_seed=seed, fold_seed=123)
        if method == "QC-RSC":
            # pmp requires five measured QCs. Its smooth.spline fit needs
            # at least four distinct injection positions.
            options.update(
                min_qc_for_correction=5,
                min_distinct_orders=4,
                # The shared configuration requires a spare QC even for a
                # Full-fit-only call. fit_full() does not construct OOF fits.
                min_qc_for_oof=max(6, cfg["SignalCorrector"]["min_qc_for_oof"]),
            )
        if method == "SERRF" and backend == "r":
            options["serrf_r_source"] = str(
                ROOT
                / "06_workflow_comparison/environment/Shiny-SERRF-fb19f2a-app.R"
            )
        return SignalCorrector(data.copy(), **common, **options)
    if stage(method) == "normalization":
        return DataNormalizer(
            data.copy(), norm_method="VSN", n_jobs=workers, **common
        )
    data = data.copy()
    return MissingValueImputer(
        data,
        **common,
        r_route_method=method,
        **({"rf_n_jobs": workers} if method == "RF" else {}),
        mask_seed=seed,
        mask_sensitivity=False,
    )


def extra_libraries(cli_paths):
    """Resolve explicit library roots; no user-specific fallback is injected."""
    values = [*cli_paths, *os.environ.get("PIMQC_R_LIBS", "").split(os.pathsep)]
    resolved = []
    for value in values:
        if not str(value).strip():
            continue
        path = Path(value).expanduser().resolve()
        if not path.is_dir():
            raise ValueError(
                f"Extra R library directory does not exist: {path}"
            )
        name = path.as_posix()
        if name not in resolved:
            resolved.append(name)
    return resolved


def runtime_callback(extras, packages=R_PACKAGES):
    """Build the runtime record used by the paired Full-fit benchmark."""

    def runtime_environment():
        from pimqc.processing.r_backend import (
            _load_r,
            check_r_environment,
            require_r_functions,
        )

        ro = _load_r()
        initial = [str(value) for value in ro.r(".libPaths()")]
        candidate_roots = list(dict.fromkeys([*extras, *initial]))
        # R's package_version supplies the same ordering as package management.
        # Only discover installed metadata here; never source package/app scripts.
        selection = ro.r(r"""function(libs) {
            found <- lapply(libs, function(lib) {
                packages <- installed.packages(lib.loc=lib, noCache=TRUE)
                hit <- packages[packages[, "Package"] == "statTarget", , drop=FALSE]
                if (nrow(hit) == 0L) return(NULL)
                data.frame(lib=lib, version=hit[1L, "Version"], stringsAsFactors=FALSE)
            })
            found <- do.call(rbind, found)
            if (is.null(found) || nrow(found) == 0L)
                stop("Install a REGfit-capable statTarget in initial .libPaths() or an explicit R library")
            chosen <- order(package_version(found$version), decreasing=TRUE)[1L]
            c(library=found$lib[chosen], version=found$version[chosen])
        }""")(ro.StrVector(candidate_roots))
        selected_library, selected_version = (
            str(selection[0]),
            str(selection[1]),
        )
        # Explicit roots may contain dependencies of statTarget. They precede
        # the initial paths only when supplied; default local order is unchanged.
        if extras:
            ro.r[".libPaths"](ro.StrVector(candidate_roots))
        ro.r('function(lib) loadNamespace("statTarget", lib.loc=lib)')(
            selected_library
        )
        require_r_functions({"statTarget": ("REGfit",)})
        ro.r[".libPaths"](
            ro.StrVector(
                [
                    *extras,
                    str(
                        ROOT / "06_workflow_comparison/environment/Rlib"
                    ),
                    *initial,
                ]
            )
        )
        environment = check_r_environment(packages)
        if not environment["available"]:
            raise RuntimeError(environment)
        if (
            str(environment["packages"]["statTarget"]["version"])
            != selected_version
        ):
            raise RuntimeError(
                "Loaded statTarget differs from the selected installed version"
            )
        return {
            "R": environment,
            "python": sys.version,
            "packages": {
                name: importlib.metadata.version(name)
                for name in ("numpy", "pandas", "scipy", "scikit-learn", "rpy2")
            },
            "warmup": "packages preloaded; no discarded full-model warmup; first-pair sensitivity reported",
        }

    return runtime_environment

