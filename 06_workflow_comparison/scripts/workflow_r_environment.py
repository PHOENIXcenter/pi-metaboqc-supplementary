"""Identify the same Rscript runtime and libraries used by the notame workers."""
from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import subprocess

SECTION = Path(__file__).resolve().parents[1]
R_HELPER = SECTION / "environment/workflow_runtime.R"


def rscript():
    explicit = os.environ.get("RSCRIPT")
    if explicit:
        return explicit
    found = shutil.which("Rscript")
    if found:
        return found
    if os.environ.get("R_HOME"):
        for directory in ("bin", "bin/x64"):
            for name in ("Rscript", "Rscript.exe"):
                candidate = Path(os.environ["R_HOME"]) / directory / name
                if candidate.is_file():
                    return str(candidate)
    raise FileNotFoundError("Install R with the registered notame dependencies and set RSCRIPT or R_HOME.")


@lru_cache(maxsize=1)
def runtime_environment():
    """Load dependency metadata before task lookup, without fitting a model."""
    expression = (
        f"source({json.dumps(R_HELPER.as_posix())}); "
        f"runtime <- workflow_runtime({json.dumps(SECTION.as_posix())}); "
        'cat("PIMQC_RUNTIME\\t", jsonlite::toJSON(runtime, auto_unbox=TRUE), "\\n", sep="")'
    )
    result = subprocess.run([rscript(), "--vanilla", "-e", expression],
                            check=False, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"Cannot inspect the workflow R runtime: {result.stderr.strip()}")
    for line in result.stdout.splitlines():
        if line.startswith("PIMQC_RUNTIME\t"):
            return json.loads(line.split("\t", 1)[1])
    raise RuntimeError("Rscript returned no workflow runtime record.")
