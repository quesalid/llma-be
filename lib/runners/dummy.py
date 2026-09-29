import os
import time

from lib.backends.fake_metrics import generate_deployment_artifacts, generate_fake_metrics
from lib.models import PipelinePhaseType
from lib.runners.context import RunContext

RUN_SECONDS = float(os.environ.get("LLMA_DUMMY_RUN_SECONDS", "20"))
STEPS = 10


def run(ctx: RunContext) -> None:
    """Runner finto per provare LocalGpuBackend senza GPU: avanza a tempo e
    salva un checkpoint a ogni passo, così una ripresa dopo la pausa riparte
    dal passo raggiunto come farebbe un training vero."""
    checkpoint = ctx.checkpoint_dir / "step.txt"
    start_step = int(checkpoint.read_text()) if checkpoint.exists() else 0

    for step in range(start_step, STEPS):
        ctx.report_progress(step * 100 // STEPS, f"passo {step + 1}/{STEPS}")
        time.sleep(RUN_SECONDS / STEPS)
        checkpoint.write_text(str(step + 1))

    if ctx.spec.phase_type == PipelinePhaseType.deployment:
        ctx.set_outputs(artifacts=generate_deployment_artifacts(ctx.spec.deployment_format))
    else:
        ctx.set_outputs(metrics=generate_fake_metrics(ctx.spec.phase_type))
