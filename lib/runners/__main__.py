"""
    Entry point del processo runner: `python -m lib.runners <run_dir>`.
    Legge spec.json, esegue il runner della fase e scrive lo stato finale in
    status.json — anche in caso di errore, così il backend non deve
    indovinarlo dal solo exit code.
"""
import sys
import traceback
from pathlib import Path

from lib.backends.errors import RunRejected
from lib.models import JobErrorCode
from lib.runners.context import RunContext
from lib.runners.files import OUTPUTS_FILE, SPEC_FILE, STATUS_FILE, read_json, spec_from_dict, write_json_atomic
from lib.runners.registry import load_runner


def main(run_dir: Path) -> int:
    status_path = run_dir / STATUS_FILE
    try:
        spec = spec_from_dict(read_json(run_dir / SPEC_FILE))
        ctx = RunContext(run_dir, spec)
        ctx.report_progress(0, "avvio")
        load_runner(spec.phase_type)(ctx)
        if read_json(run_dir / OUTPUTS_FILE) is None:
            ctx.set_outputs()
        write_json_atomic(status_path, {"state": "completed", "progress": 100})
        return 0
    except Exception as exc:
        traceback.print_exc()
        write_json_atomic(
            status_path, {"state": "failed", "error": f"{type(exc).__name__}: {exc}", "code": _error_code(exc).value}
        )
        return 1


def _error_code(exc: Exception) -> JobErrorCode:
    if isinstance(exc, RunRejected):
        return exc.code
    # Tipicamente torch/transformers/peft non installati (gruppo opzionale
    # delle dipendenze) sulla macchina del worker.
    if isinstance(exc, ImportError):
        return JobErrorCode.dependency_missing
    return JobErrorCode.run_failed


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
