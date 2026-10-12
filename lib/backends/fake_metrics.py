import random
from uuid import uuid4

from lib.models import ArtifactType, DeploymentFormat, MetricType, PipelinePhaseType, ThresholdStatus

# Quali metriche mostrare per ciascun tipo di fase (vedi PHASE_METRIC_TYPES nel
# mock frontend). variants_used/variants_discarded (fase Popolazione) non sono
# qui: vengono generate a parte da _finalize_merge() in lib.population, non da
# questo modulo.
PHASE_METRIC_TYPES: dict[PipelinePhaseType, list[MetricType]] = {
    PipelinePhaseType.distillation: [
        MetricType.model_compression,
        MetricType.accuracy_loss,
        MetricType.inference_latency,
    ],
    PipelinePhaseType.fine_tuning: [
        MetricType.win_rate_vs_baseline_sft,
        MetricType.expected_calibration_error,
        MetricType.correct_abstention_rate,
    ],
    PipelinePhaseType.rag: [MetricType.recall_at_10, MetricType.faithfulness_rag],
    PipelinePhaseType.rlhf_dpo: [MetricType.win_rate_vs_human_reference],
    PipelinePhaseType.tool_use: [MetricType.test_scenario_coverage],
    PipelinePhaseType.evaluation: [MetricType.test_scenario_coverage],
    PipelinePhaseType.guardrails: [MetricType.test_scenario_coverage],
    PipelinePhaseType.population: [MetricType.test_scenario_coverage],
    PipelinePhaseType.deployment: [MetricType.test_scenario_coverage],
}


def _random_between(lo: float, hi: float) -> float:
    return lo + random.random() * (hi - lo)


def _fake_metric_value(metric_type: MetricType) -> tuple[str, ThresholdStatus]:
    if metric_type == MetricType.model_compression:
        x = _random_between(3, 5)
        return f"{x:.1f}x", ThresholdStatus.above

    if metric_type == MetricType.accuracy_loss:
        x = _random_between(1, 3)
        return f"{x:.1f}%", ThresholdStatus.above if x < 2.5 else ThresholdStatus.at_limit

    if metric_type == MetricType.inference_latency:
        x = round(_random_between(80, 160))
        return f"{x}ms", ThresholdStatus.above if x < 130 else ThresholdStatus.at_limit

    if metric_type == MetricType.win_rate_vs_baseline_sft:
        x = round(_random_between(60, 85))
        return f"{x}%", ThresholdStatus.above if x >= 70 else ThresholdStatus.at_limit

    if metric_type == MetricType.expected_calibration_error:
        x = _random_between(0.01, 0.08)
        return f"{x:.2f}", ThresholdStatus.above if x < 0.05 else ThresholdStatus.at_limit

    if metric_type == MetricType.correct_abstention_rate:
        x = round(_random_between(75, 95))
        return f"{x}%", ThresholdStatus.above if x >= 90 else ThresholdStatus.at_limit

    if metric_type == MetricType.recall_at_10:
        x = _random_between(0.75, 0.95)
        return f"{x:.2f}", ThresholdStatus.above if x >= 0.85 else ThresholdStatus.at_limit

    if metric_type == MetricType.faithfulness_rag:
        x = _random_between(0.8, 0.97)
        return f"{x:.2f}", ThresholdStatus.above if x >= 0.9 else ThresholdStatus.at_limit

    if metric_type == MetricType.win_rate_vs_human_reference:
        x = round(_random_between(45, 75))
        if x >= 60:
            return f"{x}%", ThresholdStatus.above
        if x >= 50:
            return f"{x}%", ThresholdStatus.at_limit
        return f"{x}%", ThresholdStatus.below

    if metric_type == MetricType.test_scenario_coverage:
        x = round(_random_between(60, 95))
        if x >= 85:
            return f"{x}%", ThresholdStatus.above
        if x >= 70:
            return f"{x}%", ThresholdStatus.at_limit
        return f"{x}%", ThresholdStatus.below

    x = _random_between(0, 100)
    return f"{x:.2f}", ThresholdStatus.at_limit


def generate_fake_metrics(phase_type: PipelinePhaseType) -> list[dict]:
    metrics = []
    for metric_type in PHASE_METRIC_TYPES.get(phase_type, []):
        value, threshold_status = _fake_metric_value(metric_type)
        metrics.append({"type": metric_type.value, "value": value, "thresholdStatus": threshold_status.value})
    return metrics


def generate_deployment_artifacts(deployment_format: DeploymentFormat | None) -> list[dict]:
    size_mb = round(_random_between(400, 900))

    if deployment_format == DeploymentFormat.docker_container:
        package_value = f"registry.internal/agents/model:{uuid4().hex[:12]}"
    elif deployment_format == DeploymentFormat.weights_only:
        package_value = f"model-weights.safetensors ({size_mb} MB)"
    else:
        package_value = f"https://api.example.com/v1/deploy/endpoint-{uuid4().hex[:6]}"

    return [
        {"type": ArtifactType.quantized_model.value, "value": f"model-int8-quantized.safetensors ({size_mb} MB)"},
        {"type": ArtifactType.package.value, "value": package_value},
        {"type": ArtifactType.certificate.value, "value": f"CERT-{uuid4().hex[:8].upper()}"},
    ]


def generate_fake_trial_report(candidates: list[dict]) -> dict:
    """Rapporto finto della prova degli student (lib.runners.student_trial),
    nello stesso formato: i più piccoli falliscono l'astensione, come nelle
    misure vere, e si consiglia il più piccolo che supera le soglie."""
    ordered = sorted(candidates, key=lambda c: c.get("params_billion", 0))
    results = []
    for position, candidate in enumerate(ordered):
        abstention = round(min(1.0, 0.3 + 0.35 * position + _random_between(0, 0.1)), 3)
        failed = [] if abstention >= 0.9 else ["abstention"]
        results.append(
            {
                "id": candidate["id"],
                "paramsBillion": candidate.get("params_billion", 0),
                "strategy": "inference_16bit",
                "accuracy": round(_random_between(0.9, 0.98), 3),
                "faithfulness": round(_random_between(0.9, 1.0), 3),
                "abstention": abstention,
                "falseAbstention": 0.0,
                "ece": round(_random_between(0.02, 0.08), 3),
                "failed": failed,
                "seconds": round(_random_between(200, 600), 1),
                "passed": not failed,
            }
        )
    passing = [r for r in results if r["passed"]]
    recommended = (passing or results[-1:])[0]["id"] if results else None
    return {
        "candidates": results,
        "recommended": recommended,
        "reason": "Simulazione: il più piccolo che supera tutte le soglie." if passing else "Simulazione: nessun candidato supera le soglie.",
        "thresholds": {"accuracy": 0.9, "faithfulness": 0.9, "abstention": 0.9, "falseAbstention": 0.1},
        "questions": {"answerable": 26, "unanswerable": 20},
        "judged": True,
    }
