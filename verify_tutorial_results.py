"""Compare tutorial exports against a separate reference directory without fitting any model."""
import argparse
from collections import Counter
import csv
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


STAGES = {
    "Correction": "03_Corrected_Data",
    "Imputation": "05_Imputation",
    "Normalization": "06_Normalized_Data",
}
MASK = "05_Imputation/Mask_Sensitivity/Imputation_Mask_Sensitivity_"
MATRIX = "06_Normalized_Data/Normalized_Data_PQN_Log2.csv"
FILES = [
    "02_MV_Filtered/Filtering_Tracking_High-MV_Samples.csv",
    "02_MV_Filtered/Filtering_Tracking_MV_Features.csv",
    "02_MV_Filtered/Filtered_Data_MV_Features.csv",
    "03_Corrected_Data/Correction_Heldout_QC_Gain.csv",
    "03_Corrected_Data/Correction_Heldout_QC_Gain_FeatureBatchFold.csv",
    "03_Corrected_Data/Correction_OOF_Consistency.csv",
    "03_Corrected_Data/Correction_OOF_Features.csv",
    "03_Corrected_Data/TIGER.csv",
    "04_Quality_Filtered/Feature_Filtering_Decisions.csv",
    "04_Quality_Filtered/Filtering_Tracking_Low-quality_Features.csv",
    "04_Quality_Filtered/Filtered_Data_Low-quality_Features.csv",
    "05_Imputation/Imputation_Cell_Routes.csv",
    "05_Imputation/Imputed_Data_KNN.csv",
    MATRIX,
    *(MASK + suffix + ".csv" for suffix in
      ("Candidates", "LLS_Support", "Mask_Allocation", "Recovery", "Scenarios", "Summary")),
]
for name, folder in STAGES.items():
    stem = f"{folder}/Weight_Sensitivity/{name}_Weight_Sensitivity_"
    FILES.extend([f"{folder}/{name}_Auto_Summary.csv", stem + "Rank_Frequency.csv",
                  stem + "Scorecard.json"])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def scorecard(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    removed = {}
    for row in data["candidates"]:
        tie = row.get("tie_break_values", {})
        if "runtime_seconds" in tie:
            removed[row["method"]] = tie.pop("runtime_seconds")
    return data, removed


def compare(new, reference):
    a, b = digest(new), digest(reference)
    report = {"tutorial_sha256": a, "reference_sha256": b, "byte_identical": a == b}
    if new.suffix == ".json":
        fresh, times = scorecard(new)
        old, old_times = scorecard(reference)
        report["equal"] = fresh == old
        report["runtime_differences"] = sum(
            times.get(k) != old_times.get(k) for k in times.keys() | old_times.keys()
        )
        if fresh != old:
            report["changed_top_level_fields"] = [
                k for k in sorted(fresh.keys() | old.keys()) if fresh.get(k) != old.get(k)
            ]
        return report
    report["equal"] = a == b
    if a != b:
        examples = []
        changed = 0
        with new.open(encoding="utf-8-sig", newline="") as f, reference.open(
            encoding="utf-8-sig", newline=""
        ) as g:
            for i, (left, right) in enumerate(zip_longest(csv.reader(f), csv.reader(g), fillvalue=[]), 1):
                if left == right:
                    continue
                for j, (x, y) in enumerate(zip_longest(left, right), 1):
                    if x != y:
                        changed += 1
                        if len(examples) < 10:
                            examples.append({"row": i, "column": j, "tutorial": x, "reference": y})
        report.update(equal=changed == 0, differing_cells=changed, examples=examples)
    return report


def endpoints(root):
    summary = {}
    for name, directory in STAGES.items():
        auto = table(root / directory / f"{name}_Auto_Summary.csv")
        winner, = [r for r in auto if r["selected"].lower() == "true"]
        if int(winner["rank"]) != 1:
            raise ValueError(f"{name}: selected method is not rank 1")
        ranks = table(root / directory / "Weight_Sensitivity" /
                      f"{name}_Weight_Sensitivity_Rank_Frequency.csv")
        wins = {r["method"]: int(r["count"]) for r in ranks if int(r["rank"]) == 1}
        totals = {int(r["scored_point_count"]) for r in ranks}
        if totals != {sum(wins.values())}:
            raise ValueError(f"Inconsistent weight totals for {name}")
        entry = {"selected": winner["method"], "auto_score": float(winner["auto_score"]),
                 "weight_wins": wins, "scored_weight_points": sum(wins.values())}
        if name == "Correction":
            ninth, = [r for r in auto if int(r["rank"]) == 9]
            entry["rank_9"] = {"method": ninth["method"], "auto_score": float(ninth["auto_score"])}
        summary[name] = entry
    summary["mask_selections"] = dict(Counter(r["selected_method"] for r in
                                             table(root / (MASK + "Scenarios.csv"))))
    summary["feature_decisions"] = dict(Counter(
        r["final_decision"] for r in table(root / "04_Quality_Filtered/Feature_Filtering_Decisions.csv")
    ))
    with (root / MATRIX).open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f)
        meta = {}
        for row in rows:
            if row[0] == "Metabolite":
                break
            meta[row[0]] = row[1:]
        else:
            raise ValueError("Feature header missing from final matrix")
        summary["final_matrix"] = {"features": sum(1 for row in rows if row),
                                   "injections": dict(Counter(meta["Sample Type"]))}
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("tutorial-root", "reference-root", "report"):
        p.add_argument("--" + option, type=Path, required=True)
    args = p.parse_args()
    run, ref, output = (value.resolve() for value in
                        (args.tutorial_root, args.reference_root, args.report))
    if run == ref or output.is_relative_to(run) or output.is_relative_to(ref):
        p.error("Supply two different inputs and an output outside both directories.")
    if output.suffix.lower() != ".json":
        p.error("Provide a JSON report path.")
    report = {"files": {}, "errors": [], "excluded_field": "candidates[*].tie_break_values.runtime_seconds"}
    for name in FILES:
        try:
            report["files"][name] = compare(run / name, ref / name)
        except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
            report["errors"].append(f"{name}: {exc}")
    for label, root in (("tutorial", run), ("reference", ref)):
        try:
            report[label] = endpoints(root)
        except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
            report["errors"].append(f"{label}: {exc}")
    checks = report["files"]
    report["byte_identical"] = sum(r["byte_identical"] for r in checks.values())
    report["equal"] = sum(r["equal"] for r in checks.values())
    report["expected_files"] = len(FILES)
    report["status"] = ("incomplete" if report["errors"] else
                        "ok" if report["equal"] == len(FILES) else "review")
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=output.parent, encoding="utf-8", delete=False) as temp:
        json.dump(report, temp, indent=2, ensure_ascii=False, allow_nan=False)
    Path(temp.name).replace(output)
    print(report["status"], report["equal"], "/", len(FILES), output)
    for message in report["errors"]:
        print(message)
    return {"ok": 0, "review": 1, "incomplete": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
