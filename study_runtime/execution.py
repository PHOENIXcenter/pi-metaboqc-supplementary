"""Run or replay a named supplementary experiment and verify its published files."""

import errno
import hashlib
import json
import os
import re
import sys
import time
import shutil
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib import metadata, util
from pathlib import Path, PureWindowsPath

from .file_identity import file_sha256

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "experiment_manifest.json"


def resolve_workers(value=None):
    """Return a positive CPU budget. None and -1 use PIMQC_JOBS or all available CPUs."""
    from joblib import cpu_count

    def parse(raw):
        if isinstance(raw, bool) or not re.fullmatch(r"-1|[1-9][0-9]*", str(raw).strip()):
            raise ValueError(f"Worker count must be -1 or a positive integer, received {raw!r}.")
        return int(raw)

    requested = -1 if value is None else parse(value)
    if requested == -1:
        requested = parse(os.environ.get("PIMQC_JOBS", "-1"))
    from pimqc.runtime.progress import configure_joblib_cpu_limit
    configure_joblib_cpu_limit()
    available = max(1, cpu_count())
    return available if requested == -1 else min(requested, available)


def _source_digest(path):
    if path.suffix.lower() in {".py", ".r"}:
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return file_sha256(path)


def _input_keys(paths):
    """Give external study bundles the same logical paths as an in-tree installation."""
    roots = [(ROOT, "")]
    for variable, logical in (("PIMQC_CASE_OUTPUT", "data/processed"), ("PIMQC_CASE_RAW", "data/raw")):
        if os.environ.get(variable):
            roots.insert(0, ((ROOT / os.environ[variable]).resolve(), logical))
    names = {}
    external = []
    for path in paths:
        for root, logical in roots:
            if path.is_relative_to(root):
                names[path] = (Path(logical) / path.relative_to(root)).as_posix()
                break
        else:
            external.append(path)
    for path in external:
        parts = path.parts[1:]
        for depth in range(1, len(parts) + 1):
            suffix = parts[-depth:]
            if all(other == path or other.parts[-depth:] != suffix for other in external):
                names[path] = "external/" + "/".join(suffix)
                break
        if path not in names:
            raise ValueError(f"Ambiguous external input {path}. Set PIMQC_CASE_RAW or PIMQC_CASE_OUTPUT.")
    return names


def task_identity(files=(), settings=None, core=True):
    """Identify original inputs, calculation code and parameters independently of checkout path."""
    inputs = {}
    sources = []
    for item in files:
        path = Path(item).resolve()
        if path.name == "pipeline_parameters.toml":
            from pimqc.io import pipeline_config_paths
            sources.extend(pipeline_config_paths(path))
        else:
            sources.append(path)
    for path, key in _input_keys(dict.fromkeys(sources)).items():
        digest = _source_digest(path)
        if key in inputs and inputs[key] != digest:
            raise ValueError(f"Ambiguous experiment input name: {key}")
        inputs[key] = digest
    identity = {"files": inputs, "settings": settings or {}}
    if core:
        spec = util.find_spec("pimqc")
        if spec is None or not spec.origin:
            raise ImportError("Install pi-metaboqc in the metaboqc kernel.")
        from pimqc.runtime.checkpoints import stage_source_identity
        sections = {"correction": "SignalCorrector", "imputation": "MissingValueImputer",
                    "normalization": "DataNormalizer", "assessment": "QualityAssessor",
                    "filtering": "FeatureFilter"}
        section = sections.get(core, core) if isinstance(core, str) else None
        sources = stage_source_identity(section)
        identity["pimqc_source"] = hashlib.sha256(
            json.dumps(sources, sort_keys=True).encode()).hexdigest()
        identity["pimqc_numerical_sources"] = sources
        identity["python"] = list(sys.version_info[:3])
        identity["versions"] = {name: metadata.version(name) for name in
                                ("pi-metaboqc", "numpy", "pandas", "scipy", "scikit-learn")}
    return json.loads(json.dumps(identity, sort_keys=True, allow_nan=False))


def _component(value):
    if (not isinstance(value, str) or not re.fullmatch(r"[\w-][\w.-]*", value) or value.endswith(".")
            or re.fullmatch(r"(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])", value.split(".", 1)[0], re.I)):
        raise ValueError(f"Expected a run or task name without path separators, received {value!r}.")
    return value


def _result_files(folder):
    files = {}
    for path in sorted(folder.rglob("*")):
        if (not path.is_file() or path == folder / MANIFEST or path.suffix in {".log", ".tmp", ".lock", ".pkl"}
                or any(part in {"__pycache__", ".active"} for part in path.relative_to(folder).parts)):
            continue
        if not path.resolve().is_relative_to(folder.resolve()):
            raise ValueError(f"Published file points outside the experiment: {path}")
        files[path.relative_to(folder).as_posix()] = file_sha256(path)
    return files


def _output_name(name):
    path = PureWindowsPath(name)
    if path.anchor or not path.parts or ".." in path.parts or any(":" in part for part in path.parts):
        raise ValueError(f"Expected a relative task output path, received {name!r}.")
    return path.as_posix()


def matches_identity(record, identity):
    if record["identity"] == identity:
        return True
    for item in record.get("reuse_verifications", []):
        if item.get("identity") != identity or not item.get("checks"):
            continue
        bound = {key: record[key] for key in ("identity", "files", "stage_files", "evidence_files") if key in record}
        digest = hashlib.sha256(json.dumps(bound, sort_keys=True).encode()).hexdigest()
        if item.get("source_digest") == digest:
            return True
    return False


def _valid(folder, identity, required, *, pinned=False):
    mark = folder / MANIFEST
    if not mark.is_file():
        return False
    try:
        data = json.loads(mark.read_text(encoding="utf-8"))
        files = data["files"]
        matches = matches_identity(data, identity)
        return (matches and isinstance(files, dict) and bool(files)
                and data.get("section", folder.parents[2].name) == folder.parents[2].name
                and data.get("task", folder.name) == folder.name
                and data.get("run_id", folder.parent.name) == folder.parent.name
                and all(name in files for name in required)
                and all(name == _output_name(name)
                        and (folder / name).resolve().is_relative_to(folder.resolve())
                        and (folder / name).is_file() and file_sha256(folder / name) == digest
                        for name, digest in files.items()))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


@contextmanager
def _lock(path):
    """Serialize writers. OS locks are released if a kernel exits during a fit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            if stream.tell() == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            while True:
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EDEADLK) and getattr(exc, "winerror", None) != 33:
                        raise
                    time.sleep(.5)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


class StudyRun:
    """Share validated products across notebook sections and dependencies."""

    def __init__(self, mode="prefer_saved", run_id=None):
        if mode not in ("prefer_saved", "recompute"):
            raise ValueError("RUN_MODE must be 'prefer_saved' or 'recompute'.")
        self.mode = mode
        self.requested_id = None if run_id is None else _component(run_id)
        self.root = ROOT
        self.run_id = self.requested_id or "current"
        self._completed = {}

    def task(self, section, name, *, identity, produce, required=()):
        section, name = _component(section), _component(name)
        folder = self.root / section / "outputs" / self.run_id / name
        required = tuple(_output_name(item) for item in required)
        key = (section, name, json.dumps(identity, sort_keys=True))

        def replay():
            if (key in self._completed or self.mode == "prefer_saved") and _valid(folder, identity, required):
                print(f"Reading {folder.relative_to(self.root)}", flush=True)
                self._completed[key] = folder
                return folder
            return None

        saved = replay()
        if saved is not None:
            return saved
        workspace = self.root / ".codex" / "runtime" / section / self.run_id / name
        with _lock(workspace / "writer.lock"):
            saved = replay()
            if saved is not None:
                return saved
            previous = workspace / "previous"
            failed = workspace / "failed"

            def discard(path):
                target = path.resolve()
                if not target.is_relative_to((self.root / ".codex").resolve()):
                    raise ValueError(f"Refusing to remove outside the private workspace: {target}")
                if target.exists():
                    shutil.rmtree(target)

            # Recover the last interrupted transaction before starting this task.
            if previous.exists():
                folder.parent.mkdir(parents=True, exist_ok=True)
                if folder.exists() and _valid(folder, identity, required):
                    discard(previous)
                else:
                    discard(failed)
                    if folder.exists():
                        folder.replace(failed)
                    discard(previous)
            discard(previous)
            resume_marker = workspace / "resume_identity.json"
            try:
                resumable = json.loads(resume_marker.read_text(encoding="utf-8")) == identity
            except (OSError, ValueError):
                resumable = False
            resumable = resumable and self.mode == "prefer_saved"
            if not resumable:
                discard(failed)
            if (resumable and folder.exists() and not failed.exists()
                    and not (folder / MANIFEST).is_file()):
                folder.replace(failed)
            if folder.exists():
                folder.replace(previous)
            if resumable and failed.exists():
                failed.replace(folder)
                (folder / MANIFEST).unlink(missing_ok=True)
            folder.mkdir(parents=True, exist_ok=True)
            temporary = resume_marker.with_suffix(".tmp")
            temporary.write_text(json.dumps(identity, sort_keys=True), encoding="utf-8")
            temporary.replace(resume_marker)
            print(f"Computing {folder.relative_to(self.root)}", flush=True)
            try:
                produce(folder)
                files = _result_files(folder)
                missing = sorted(set(required) - files.keys())
                if missing or not files:
                    raise FileNotFoundError(f"Incomplete experiment at {folder}. Missing outputs: {missing}")
                marker = folder / MANIFEST
                tmp = marker.with_suffix(".tmp")
                tmp.write_text(json.dumps({"section": section, "task": name, "run_id": self.run_id,
                                           "requested_id": self.requested_id, "identity": identity, "files": files,
                                           "created_utc": datetime.now(timezone.utc).isoformat(),
                                           "required": list(required)}, indent=2, ensure_ascii=False),
                               encoding="utf-8")
                tmp.replace(marker)
            except BaseException:
                if folder.exists():
                    folder.replace(failed)
                # An invalidated publication stays private while its replacement
                # is incomplete. A later call resumes the failed transaction.
                discard(previous)
                raise
            discard(previous)
            self._completed[key] = folder
        return folder
