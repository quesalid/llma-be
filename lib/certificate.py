"""
    Library for handling deployment certificates for pipelines.
    Provides functionality for generating and signing certificates based on the verifiable history of a pipeline.
"""

import hashlib
import hmac
import io
import json
import os
import secrets
from datetime import datetime, timezone

from dotenv import load_dotenv
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from lib.models import (
    ArtifactType,
    Pipeline,
    PipelinePhase,
    PipelinePhaseStatus,
    PipelinePhaseType,
    User,
)
from lib.pipelines import PipelineNotFoundError, PipelineNotOwnedError

load_dotenv()

CERTIFICATE_SIGNING_KEY = os.environ.get("CERTIFICATE_SIGNING_KEY")
if CERTIFICATE_SIGNING_KEY is None:
    print(
        "CERTIFICATE_SIGNING_KEY not set, using a random one-off key "
        "(certificates already issued won't be verifiable after a restart)"
    )
    CERTIFICATE_SIGNING_KEY = secrets.token_hex(32)

_SIGNING_KEY_BYTES = CERTIFICATE_SIGNING_KEY.encode()


class DeploymentNotReadyError(Exception):
    pass


PHASE_LABELS: dict[PipelinePhaseType, str] = {
    PipelinePhaseType.distillation: "Distillation",
    PipelinePhaseType.fine_tuning: "Fine-tuning",
    PipelinePhaseType.rag: "RAG",
    PipelinePhaseType.rlhf_dpo: "RLHF/DPO",
    PipelinePhaseType.tool_use: "Tool use",
    PipelinePhaseType.evaluation: "Evaluation",
    PipelinePhaseType.guardrails: "Guardrails",
    PipelinePhaseType.population: "Population",
    PipelinePhaseType.deployment: "Deployment",
}

METRIC_LABELS: dict[str, str] = {
    "model_compression": "Model size compression",
    "accuracy_loss": "Accuracy loss",
    "inference_latency": "Inference latency",
    "win_rate_vs_baseline_sft": "Win rate vs baseline SFT",
    "expected_calibration_error": "Expected calibration error",
    "correct_abstention_rate": "Correct abstention rate",
    "recall_at_10": "Recall@10",
    "win_rate_vs_human_reference": "Win rate vs human reference",
    "test_scenario_coverage": "Test scenario coverage",
    "variants_used": "Variants used",
    "variants_discarded": "Variants discarded",
    "faithfulness_rag": "RAG faithfulness",
}

# Vedi home_status_* in messages/en.json del frontend — stessa terminologia.
STATUS_LABELS: dict[PipelinePhaseStatus, str] = {
    PipelinePhaseStatus.invalidated: "Invalidated",
    PipelinePhaseStatus.in_progress: "In progress",
    PipelinePhaseStatus.errored: "Stopped by an error",
    PipelinePhaseStatus.todo: "To do",
    PipelinePhaseStatus.completed: "Completed",
    PipelinePhaseStatus.in_review_queue: "In review queue",
    PipelinePhaseStatus.gate_passed: "Gate passed",
    PipelinePhaseStatus.to_rerun: "To rerun",
    PipelinePhaseStatus.skipped: "Skipped",
    PipelinePhaseStatus.cancelled: "Cancelled",
    PipelinePhaseStatus.paused: "Paused",
}


def _canonical_payload(pipeline: Pipeline, phases: list[PipelinePhase]) -> dict:
    """Rappresentazione stabile (ordine di chiavi fisso) dell'intera storia
    verificabile della pipeline: modelli usati e, per ogni fase, tipo, stato,
    metriche e timestamp di completamento. È l'unico input della firma."""
    return {
        "pipelineId": pipeline.id,
        "pipelineName": pipeline.name,
        "agentModel": pipeline.agentModel,
        "teacherModel": pipeline.teacherModel,
        "criticality": pipeline.criticality.value,
        "phases": [
            {
                "phaseType": phase.phaseType.value,
                "status": phase.status.value,
                "completedAt": phase.completedAt.isoformat() if phase.completedAt else None,
                "metrics": phase.metrics or [],
            }
            for phase in phases
        ],
    }


def sign_model(pipeline: Pipeline, phases: list[PipelinePhase]) -> str:
    """Firma HMAC-SHA256 calcolata sulla storia verificabile della pipeline
    (_canonical_payload): deterministica, quindi la stessa pipeline nello
    stesso stato produce sempre la stessa firma — è un'impronta del modello
    creato, non un timestamp di emissione. Cambia se cambia anche un solo
    valore firmato (una metrica, un timestamp di completamento, il modello
    student/teacher...), il che la rende un modo per rilevare manomissioni:
    chi verifica ricalcola la firma sugli stessi dati e la confronta con
    quella stampata sul certificato. La chiave (CERTIFICATE_SIGNING_KEY) è
    nota solo al backend, quindi nessuno può produrre una firma valida per
    dati alterati senza di essa."""
    canonical_json = json.dumps(_canonical_payload(pipeline, phases), sort_keys=True, separators=(",", ":"))
    return hmac.new(_SIGNING_KEY_BYTES, canonical_json.encode(), hashlib.sha256).hexdigest()


def _format_datetime(value: datetime | None) -> str:
    if value is None:
        return "—"
    return value.strftime("%Y-%m-%d %H:%M UTC")


def _format_metrics(phase: PipelinePhase) -> str:
    if not phase.metrics:
        return "—"
    parts = [f"{METRIC_LABELS.get(m['type'], m['type'])}: {m['value']}" for m in phase.metrics]
    return "\n".join(parts)


def _build_pdf(pipeline: Pipeline, phases: list[PipelinePhase], signature: str) -> bytes:
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("CertTitle", parent=styles["Title"], fontSize=20, spaceAfter=2)
    subtitle_style = ParagraphStyle("CertSubtitle", parent=styles["Normal"], fontSize=13, textColor=colors.HexColor("#555555"))
    brand_style = ParagraphStyle(
        "CertBrand", parent=styles["Normal"], fontSize=11, textColor=colors.HexColor("#8a6d1f"), fontName="Helvetica-Bold", spaceAfter=6
    )
    heading_style = ParagraphStyle("CertHeading", parent=styles["Heading2"], spaceBefore=16, spaceAfter=6)
    body_style = ParagraphStyle("CertBody", parent=styles["Normal"], fontSize=9, leading=13)
    mono_style = ParagraphStyle("CertMono", parent=styles["Normal"], fontName="Courier", fontSize=9, leading=13)
    cell_style = ParagraphStyle("CertCell", parent=styles["Normal"], fontSize=8, leading=11)

    story = [
        Paragraph("LLM Accademy", brand_style),
        Paragraph("Deployment Certificate", title_style),
        Paragraph(pipeline.name, subtitle_style),
        Spacer(1, 14),
    ]

    info_rows = [
        ["Student model", pipeline.agentModel],
        ["Teacher model", pipeline.teacherModel],
        ["Criticality", pipeline.criticality.value],
        ["Issued on", _format_datetime(datetime.now(timezone.utc))],
    ]
    info_table = Table(info_rows, colWidths=[4.5 * cm, 11 * cm])
    info_table.setStyle(
        TableStyle(
            [
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#dddddd")),
            ]
        )
    )
    story.append(info_table)

    story.append(Paragraph("Phases", heading_style))
    phase_rows = [["Phase", "Status", "Completed on", "Metrics"]]
    for phase in phases:
        phase_rows.append(
            [
                PHASE_LABELS[phase.phaseType],
                STATUS_LABELS.get(phase.status, phase.status.value),
                _format_datetime(phase.completedAt),
                Paragraph(_format_metrics(phase).replace("\n", "<br/>"), cell_style),
            ]
        )
    phase_table = Table(phase_rows, colWidths=[3.2 * cm, 2.8 * cm, 3.5 * cm, 6 * cm], repeatRows=1)
    phase_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2328")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f5ef")]),
            ]
        )
    )
    story.append(phase_table)

    story.append(Paragraph("Digital signature of the model", heading_style))
    story.append(
        Paragraph(
            "The signature below is a cryptographic fingerprint (HMAC-SHA256) computed over the "
            "entire verifiable history of this pipeline: the student and teacher models, and for "
            "each phase its type, status, resulting metrics, and completion date/time. It uniquely "
            "identifies the model produced — any change, however small, to the data listed above "
            "would result in a different signature.",
            body_style,
        )
    )
    story.append(Spacer(1, 8))
    grouped_signature = " ".join(signature[i : i + 8] for i in range(0, len(signature), 8))
    story.append(Paragraph(f"<b>Signature (HMAC-SHA256):</b><br/>{grouped_signature}", mono_style))

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        title=f"Deployment Certificate - {pipeline.name}",
    )
    doc.build(story)
    return buffer.getvalue()


async def build_deployment_certificate(db: AsyncSession, user: User, pipeline_id: str) -> bytes:
    pipeline = await db.get(Pipeline, pipeline_id)
    if pipeline is None:
        raise PipelineNotFoundError(pipeline_id)
    if pipeline_id not in user.ownedPipelines:
        raise PipelineNotOwnedError(pipeline_id)

    phases_result = await db.execute(
        select(PipelinePhase).where(PipelinePhase.pipeline == pipeline_id).order_by(PipelinePhase.index)
    )
    phases = list(phases_result.scalars().all())

    deploy_phase = next((p for p in phases if p.phaseType == PipelinePhaseType.deployment), None)
    has_certificate_artifact = deploy_phase is not None and any(
        artifact.get("type") == ArtifactType.certificate.value for artifact in (deploy_phase.artifacts or [])
    )
    if (
        deploy_phase is None
        or deploy_phase.status != PipelinePhaseStatus.completed
        or not has_certificate_artifact
    ):
        raise DeploymentNotReadyError(pipeline_id)

    signature = sign_model(pipeline, phases)
    return _build_pdf(pipeline, phases, signature)
