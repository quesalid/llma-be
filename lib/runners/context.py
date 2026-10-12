from pathlib import Path

from lib.backends.base import RunSpec
from lib.runners.files import CHECKPOINTS_DIR, OUTPUTS_FILE, STATUS_FILE, write_json_atomic


class RunContext:
    """Ciò che un runner vede del mondo esterno: la spec da eseguire e i
    file con cui riporta avanzamento e risultati a LocalGpuBackend."""

    def __init__(self, run_dir: Path, spec: RunSpec):
        self.run_dir = run_dir
        self.spec = spec
        self.checkpoint_dir = run_dir / CHECKPOINTS_DIR
        self.checkpoint_dir.mkdir(exist_ok=True)

    def report_progress(self, percent: int, message: str | None = None) -> None:
        # 100 lo scrive solo la harness (lib.runners.__main__) a run concluso:
        # un runner che arriva a 100 ma poi fallisce non deve sembrare finito.
        progress = max(0, min(99, int(percent)))
        write_json_atomic(self.run_dir / STATUS_FILE, {"state": "running", "progress": progress, "message": message})

    def set_outputs(
        self,
        metrics: list[dict] | None = None,
        artifacts: list[dict] | None = None,
        model: dict | None = None,
        index: dict | None = None,
        cost: float | None = None,
        report: dict | None = None,
    ) -> None:
        write_json_atomic(
            self.run_dir / OUTPUTS_FILE,
            {
                "metrics": metrics or [],
                "artifacts": artifacts or [],
                "model": model,
                "index": index,
                "cost": cost,
                "report": report,
            },
        )
