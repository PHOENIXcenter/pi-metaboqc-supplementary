"""Resume independent validation after an existing tutorial and backend run.

Each scientific comparison is separate from the submitted results. A failed
process stops the queue. Numeric changes remain visible for scientific review.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from contextlib import contextmanager
from replay_supplementary import ROOT, BOOKS, check_book, replay, save

B = ROOT / "01_python_r_comparison"
E = ROOT / "02_case_studies"
F = ROOT / "04_st002251_reanalysis"
G = ROOT / "06_workflow_comparison"
CASES = ("notame", "MetNormalizer", "SERRF", "WaveICA")
ORDER = ("backend", "backend_tables", "anchors", "workflows", "workflow_tables",
         "downstream", "study_tables", "conversion", *CASES, "seven_inputs", "inline_check")


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, obj):
    save(path, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))


def rows(file):
    with file.open(encoding="utf-8-sig", newline="") as handle:
        data = list(csv.DictReader(handle))
    if not data:
        raise ValueError(f"Empty table {file}")
    return data


def same(x, y):
    if x == y:
        return True
    try:
        a, b = float(x), float(y)
        return math.isclose(a, b, abs_tol=1e-10, rel_tol=1e-8) or (math.isnan(a) and math.isnan(b))
    except (ValueError, TypeError):
        return False


def compare(old, new, skip=()):
    a, b = rows(old), rows(new)
    if set(a[0]) != set(b[0]):
        raise ValueError(f"Different columns in {new}")
    changes, examples = 0, []
    for i, (x, y) in enumerate(zip(a, b), 1):
        for k in x:
            if k not in skip and not same(x[k], y[k]):
                changes += 1
                if len(examples) < 5:
                    examples.append([i, k, x[k], y[k]])
    return dict(reference=len(a), refit=len(b), different_cells=changes, examples=examples,
                matches=len(a) == len(b) and not changes)


def replace_setting(old, new):
    def setup(book):
        cells = [c for c in book.cells if c.cell_type == "code" and old in c.source]
        if len(cells) != 1 or cells[0].source.count(old) != 1:
            raise RuntimeError("Notebook input selector has changed: " + old)
        cells[0].source = cells[0].source.replace(old, new)
    return setup


def validate_id(value):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", value) or value.lower() in {
            "current", "archive", "portable", "con", "prn", "aux", "nul"}:
        raise argparse.ArgumentTypeError("Use a distinct local run ID.")
    return value


@contextmanager
def exclusive(file):
    # Advisory lock is automatically released when a Python process quits.
    with file.open("a+b") as handle:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class Queue:
    def __init__(self, args):
        self.args = args
        self.name = args.run_id
        self.base = ROOT / ".runs" / self.name
        self.status = self.base / "status.json"
        self.backend = B / "outputs" / args.benchmark
        self.tutorial = ROOT / ".runs" / args.tutorial / "tutorial/tutorial_output"
        self.work = G / "outputs/runs" / self.name
        self.study = F / "outputs/runs" / self.name
        self.external = E / "outputs/refits" / self.name
        self.config = dict(run_id=self.name, benchmark=args.benchmark, tutorial=args.tutorial,
                           jobs=args.jobs, git_repo=str(args.git_repo.resolve()))
        self.data = dict(config=self.config, started_utc=now(), status="pending",
                         steps={k: dict(status="pending") for k in ORDER})

    def checkpoint(self):
        self.data.update(updated_utc=now(), pid=os.getpid())
        write(self.status, self.data)

    def command(self, *parts, cwd=ROOT, review_code=None, kernels=False):
        cmd = [sys.executable, "-X", "utf8", "-u", *map(str, parts)]
        env = os.environ.copy()
        if kernels:
            env.pop("PYTHONPATH", None)
            prefix = os.path.normcase(os.path.normpath(sys.prefix))
            def external(path):
                return not os.path.normcase(os.path.normpath(path)).startswith(prefix)
            env["PATH"] = os.pathsep.join(p for p in env["PATH"].split(os.pathsep) if external(p))
        log = self.base / (self.key + ".log")
        with log.open("a", encoding="utf-8") as handle:
            print(now(), cwd, cmd, file=handle, flush=True)
            code = subprocess.run(cmd, cwd=cwd, env=env, stdout=handle, stderr=subprocess.STDOUT).returncode
        if code and code != review_code:
            raise RuntimeError(f"Exit {code}. See {log}")
        return code

    def backend_wait(self):
        marker = self.backend / "run_status.json"
        while True:
            state = read(marker)
            if state["mode"] != "full" or state["run_id"] != self.args.benchmark:
                raise ValueError("Expected the independent full backend run.")
            if state["status"] == "ok":
                return dict(tasks=len(state["completed"]))
            if state["status"] != "running":
                raise RuntimeError(state.get("error") or str(state["status"]))
            self.data["steps"][self.key].update(
                completed_manifests=len(list(self.backend.glob("*/experiment_manifest.json"))))
            self.checkpoint()
            if time.time() - max(p.stat().st_mtime for p in self.backend.iterdir()) > 7200:
                raise RuntimeError("Backend run has not produced a new task in two hours.")
            time.sleep(30)

    def backend_tables(self):
        self.command(B / "scripts/compare_refit.py", self.args.benchmark, review_code=1)
        report = read(self.backend / "refit_comparison.json")
        if report["checks"]["pairs"] != 95 or len(report["tables"]) != 12:
            raise RuntimeError("Incomplete backend coverage")
        info = replay("B", True, replace_setting('results = section / "outputs" / "current"',
                      'results = section / "outputs" / ' + repr(self.args.benchmark)),
                      self.base / "notebooks/compare_stage_backends.ipynb")
        return dict(**report["checks"], figures=len(info["panels"]), differences=report["differences"],
                    review=report["status"] != "ok")

    def anchors(self):
        self.command(E / "scripts/refit_boundary_anchors.py", "--run-id", self.name,
                     "--tutorial-root", self.tutorial)
        data = rows(E / "outputs/boundary_anchors" / self.name / "boundary_qc_comparison.csv")
        if len(data) != 2:
            raise RuntimeError("Expected both fold designs")
        return dict(results=data, review=any(r["matches_submitted_ranking"] != "True" for r in data))

    def workflows(self):
        self.command("scripts/run_independent_workflows.py", "--run-name", self.name,
                     "--execute", cwd=G, kernels=True)
        import nbformat
        books = {}
        for k in "WCG":
            filename = Path(BOOKS[k][0]).name + ".ipynb"
            book = nbformat.read(self.work / "notebooks" / filename, as_version=4)
            books[k] = check_book(book, k, guard=False)
        return dict(books=books)

    def workflow_tables(self):
        destination = self.work / "tables"
        self.command("scripts/build_fig4.py", self.work, destination, cwd=G)
        baseline = G / "outputs/current/full_workflow_comparison-demo/figure4"
        files = sorted(baseline.glob("Fig4*.csv"))
        if len(files) != 5:
            raise ValueError("Expected five reference tables")
        tables = {p.name: compare(p, destination / p.name) for p in files}
        details = read(destination / "Fig4_Sources.json")
        from statistics import median
        b = rows(destination / "Fig4B_Held_Out_By_Feature.csv")
        c = rows(destination / "Fig4C_Internal_By_Feature.csv")
        for records in (b, c):
            if {r["scope"] for r in records} != {"Pooled", "B1", "B2", "B3"}:
                raise ValueError("Missing QC group")
        held = {}
        for key in ("pi_auto", "pmp"):
            values = [float(r["value_pct"]) for r in b if r["arm"] == key and
                      r["scope"] == "Pooled" and r["state"] == "Held-out"]
            held[key] = dict(n=len(values), median=median(values))
        return dict(tables=tables, pooled_held_out=held, common_features=details["matched_candidate_features"],
                    qc_cells=details["matched_candidate_qc_cells"], review=not all(t["matches"] for t in tables.values()))

    def downstream(self):
        self.command(F / "scripts/study.py", self.name)
        if not (self.study / "Table_S11.csv").is_file():
            raise FileNotFoundError("No new Table S11")
        return dict(refit="ST002251 downstream only", upstream="registered matrices")

    def study_tables(self):
        old = F / "outputs/current"
        files = [Path("Table_S11.csv"), *sorted(p.relative_to(old) for p in (old / "report").glob("*.csv"))]
        tables = {str(t): compare(old / t, self.study / t) for t in files}
        book = replay("F", True)
        return dict(tables=tables, panels=book["panels"], review=not all(t["matches"] for t in tables.values()))

    def conversion(self):
        self.command(E / "scripts/verify_conversion.py", self.name, "--git-repo", self.args.git_repo.resolve())
        check = read(self.base / "conversion/status.json")
        if check["state"] != "completed" or set(check["datasets"]) != set(CASES):
            raise RuntimeError("Missing independent dataset conversion")
        return dict(revision=check["revision"], datasets=list(check["datasets"]))

    def fit_case(self):
        case = self.key
        self.command(E / "scripts/refit_external.py", self.name, "--case", case, "--jobs", self.args.jobs)
        status = read(self.external / "cases" / case / "status.json")
        if (status["origin"], status["run_id"], status["state"]) != ("refit", self.name, "completed"):
            raise ValueError(f"Wrong origin for {case}")
        return dict(dataset=case + " dataset", evidence_files=len(status["evidence_files"]))

    def seven_inputs(self):
        replay("S", True, replace_setting("RUN_ID = None", f"RUN_ID = {self.name!r}"),
               self.base / "notebooks/summarize_case_studies.ipynb")
        files = [f"Table_S9_{x}.csv" for x in "ABCD"]
        tables = {name: compare(E / "outputs/summary" / name, self.external / name, ("origin",))
                  for name in files}
        source = rows(self.external / "Table_S9_B.csv")
        if len(source) != 7 or len({r["dataset"] for r in source}) != 7:
            raise ValueError("Incomplete input coverage")
        return dict(tables=tables, origins={r["dataset"]:r["origin"] for r in source},
                    review=not all(t["matches"] for t in tables.values()))

    def inline_check(self):
        self.command(ROOT / "replay_supplementary.py", "--check-only", "--status", self.base / "all_books.json")
        books = read(self.base / "all_books.json")["books"]
        return dict(notebooks=len(books), figures=sum(len(b["panels"]) for b in books.values()))

    def run(self):
        if self.status.exists():
            self.data = read(self.status)
            if self.data["config"] != self.config or not self.args.resume:
                raise ValueError("Existing run. Resume only with the same arguments and --resume.")
        elif self.args.resume:
            raise FileNotFoundError("No status to resume")
        self.data.update(status="running")
        for key in ORDER:
            self.key = key
            step = self.data["steps"][key]
            if step["status"] in {"ok", "review"}:
                continue
            self.data["active"] = key
            step.clear()
            step.update(status="running", started_utc=now())
            self.checkpoint()
            print(now(), "Starting", key, flush=True)
            try:
                action = self.fit_case if key in CASES else self.backend_wait if key == "backend" else getattr(self, key)
                result = action()
                step.update(status="review" if result.pop("review", False) else "ok", result=result)
            except BaseException as error:
                self.data.update(status="failed")
                step.update(status="failed", error=str(error))
                raise
            finally:
                step["finished_utc"] = now()
                self.checkpoint()
            print(now(), key, step["status"], flush=True)
        review = [k for k, s in self.data["steps"].items() if s["status"] == "review"]
        self.data.update(status="review" if review else "ok", review=review, active=None, finished_utc=now())
        self.checkpoint()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("run-id", "tutorial", "benchmark"):
        ap.add_argument("--" + key, required=True, type=validate_id)
    ap.add_argument("--git-repo", type=Path, default=ROOT)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.jobs < 1 or args.run_id in (args.tutorial, args.benchmark):
        ap.error("Use positive jobs and a new queue ID")
    q = Queue(args)
    if not q.tutorial.is_dir() or not (q.backend / "run_status.json").is_file():
        ap.error("Provide an existing tutorial and an existing full benchmark run.")
    if not args.execute:
        print(q.config, ORDER, "Dry run only. Pass --execute to run.")
        return
    q.base.mkdir(parents=True, exist_ok=True)
    with exclusive(q.base / "queue.lock"):
        q.run()


if __name__ == "__main__":
    main()
