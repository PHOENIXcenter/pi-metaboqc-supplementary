"""Check a complete independent benchmark against the twelve deposited publication tables."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"
ATOL, RTOL = 1e-10, 1e-8
PAIR = "stage method comparison first_backend second_backend first_seed second_seed"
KEYS = {
    "benchmark_sources": "stage",
    "correction_agreement": "method",
    "downstream_input_checks": "stage",
    "full_fit_runtime": "stage method",
    "imputation_agreement": "method position_set fit_phase",
    "imputation_output_agreement_runs": "method seed position_set fit_phase",
    "imputation_output_agreement_summary": "method position_set fit_phase",
    "imputation_recovery_accuracy": "method backend",
    "imputation_seed_pair_rmse": PAIR,
    "normalization_agreement": "method population",
    "seed_pair_distances": PAIR,
    "seed_variability": "stage method comparison",
}
RUNTIME = ("python_mean_seconds", "r_mean_seconds", "geometric_python_over_r",
           "python_over_r_ci95_lower", "python_over_r_ci95_upper", "workers")
IDENTITY = ("run_id", "input_manifest_sha256", "result_manifest_sha256")
SKIP = {"full_fit_runtime": RUNTIME, "benchmark_sources": IDENTITY}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        fields = rows.fieldnames
        data = list(rows)
    if (not fields or len(fields) != len(set(fields)) or not data
            or any(None in row or None in row.values() for row in data)):
        raise ValueError(f"Empty or malformed table: {path}")
    return fields, data


def indexed(path, keys):
    fields, rows = read(path)
    result = {tuple(row[k] for k in keys): row for row in rows}
    if len(result) != len(rows) or any("" in key for key in result):
        raise ValueError(f"Missing or duplicate row identifiers: {path}")
    return fields, result


def equivalent(a, b):
    if a == b:
        return True
    try:
        left, right = float(a), float(b)
    except ValueError:
        return False
    if left.is_integer() and right.is_integer():
        return left == right
    return isclose(left, right, rel_tol=RTOL, abs_tol=ATOL)


def compare_table(name, old, new):
    keys = KEYS[name].split()
    fields, before = indexed(old, keys)
    updated, after = indexed(new, keys)
    skip = SKIP.get(name, ())
    changes = []
    if set(fields) != set(updated):
        changes.append({"missing_columns": sorted(set(fields) - set(updated)),
                        "extra_columns": sorted(set(updated) - set(fields))})
    for key in sorted(before.keys() | after.keys()):
        left, right = before.get(key), after.get(key)
        if left is None or right is None:
            changes.append({"key": key, "issue": "added row" if left is None else "missing row"})
            continue
        for col in fields:
            if col not in right or col in skip or equivalent(left[col], right[col]):
                continue
            changes.append({"key": key, "field": col, "released": left[col], "refit": right[col]})
    result = {"rows": len(after), "row_key": keys, "excluded_fields": list(skip),
              "differences": len(changes), "examples": changes[:30]}
    if name == "full_fit_runtime":
        for row in after.values():
            if any(not isfinite(float(row[k])) or float(row[k]) <= 0 for k in RUNTIME):
                raise ValueError(f"Invalid runtime or worker count for {row['method']}")
        result["timing_for_review"] = [
            {"stage": key[0], "method": key[1],
             "released": {k: before[key][k] for k in RUNTIME},
             "refit": {k: after[key][k] for k in RUNTIME}}
            for key in sorted(before.keys() & after.keys())
        ]
    return result


def verify_fits(folder, release, state):
    completed = state["completed"]
    tasks = {row["task"]: row["manifest_sha256"] for row in completed}
    stage = "stage_backend_comparison"
    expected = {stage, "upstream_kernel_agreement"}
    records = []
    for name in ("correction", "imputation", "normalization"):
        filename = f"{name}_timing.csv"
        def pairs(where):
            rows = read(where / stage / filename)[1]
            return Counter((r["method"], r["seed"], r["phase"], r["backend"]) for r in rows)
        available = pairs(folder)
        if available != pairs(release):
            raise ValueError(f"Method, seed, phase or backend coverage changed in {filename}")
        for method, seed, phase, backend in available:
            records.append((name, method, seed, phase, backend))
            expected.add(f"{name}-{method.replace(' ', '_')}-{seed}-{phase}")
    if (len(records) != 190 or len(expected) != 97 or len(completed) != 97
            or set(tasks) != expected):
        raise ValueError("Expected 95 paired fits, upstream checks and a stage summary.")
    for task in sorted(expected):
        marker = folder / task / "experiment_manifest.json"
        if digest(marker) != tasks[task]:
            raise ValueError(f"Manifest hash changed: {task}")
        manifest = json.loads(marker.read_text(encoding="utf-8"))
        if manifest["run_id"] != folder.name or manifest["task"] != task:
            raise ValueError(f"Wrong run or task in {marker}")
    ref = "correction_reference_agreement.csv"
    def upstream(where):
        return Counter((r["cohort"], r["method"], r["status"])
                       for r in read(where / stage / ref)[1])
    if upstream(folder) != upstream(release) or sum(upstream(folder).values()) != 14:
        raise ValueError("Upstream coverage or availability changed. Inspect " + ref)
    inputs = digest(folder / "inputs/input_manifest.json")
    if inputs != state["input_manifest_sha256"]:
        raise ValueError("Input manifest hash changed.")
    origin = read(folder / "publication/benchmark_sources.csv")[1]
    if len(origin) != 3 or any((r["run_id"], r["input_manifest_sha256"],
                               r["result_manifest_sha256"]) != (folder.name, inputs, tasks[stage])
                              for r in origin):
        raise ValueError("A publication table is linked to another experiment.")
    return {"pairs": 95, "backend_records": 190, "upstream_checks": 14}


def check(outputs, run_id):
    if (not re.fullmatch(r"[\w-][\w.-]*", run_id) or run_id.endswith(".")
            or run_id.casefold() == "current"):
        raise ValueError("Supply a separate run ID, without path separators.")
    folder, release = outputs / run_id, outputs / "current"
    if folder.resolve() != folder.absolute():
        raise ValueError("A run ID must identify its own results directory.")
    state = json.loads((folder / "run_status.json").read_text(encoding="utf-8"))
    if (state["run_id"] != run_id or state["mode"] != "full" or state["status"] == "running"):
        raise ValueError("Expected a finished independent full run. No report was written.")
    report = {"run_id": run_id, "reference": "current", "status": "incomplete",
              "atol": ATOL, "rtol": RTOL, "tables": {}, "errors": []}
    errors = report["errors"]
    if state["status"] != "ok":
        errors.append(state.get("error") or "Independent computation did not finish.")
    else:
        try:
            report["checks"] = verify_fits(folder, release, state)
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append(str(error))
        for name in KEYS:
            filename = name + ".csv"
            fresh = folder / "publication" / filename
            try:
                if digest(fresh) != state["publication_sha256"][filename]:
                    raise ValueError("Checksum differs from the completed run.")
                report["tables"][name] = compare_table(name, release / "publication" / filename, fresh)
            except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
                errors.append(f"{name}: {error}")
    report["differences"] = sum(t["differences"] for t in report["tables"].values())
    if not errors:
        report["status"] = "review" if report["differences"] else "ok"
    output = folder / "refit_comparison.json"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder, delete=False) as temp:
        json.dump(report, temp, ensure_ascii=False, indent=2, allow_nan=False)
    Path(temp.name).replace(output)
    print(f"{report['status']}: {len(report['tables'])} tables, {report['differences']} differences. {output}")
    for message in errors:
        print(message)
    return {"ok": 0, "review": 1, "incomplete": 2}[report["status"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    try:
        raise SystemExit(check(OUTPUTS, parser.parse_args().run_id))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
