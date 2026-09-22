from lib.models import PipelinePhaseType, PluginType
from lib.plugins.base import ComputeEstimate, Plugin, ValidationResult
from lib.plugins.simulated import SimulatedPlugin

# Mappa PipelinePhaseType -> PluginType per sapere quale plugin lanciare per
# ogni fase (vedi PHASE_TO_PLUGIN in $lib/domain/job.ts del frontend).
PHASE_TO_PLUGIN: dict[PipelinePhaseType, PluginType] = {
    PipelinePhaseType.distillation: PluginType.distillation,
    PipelinePhaseType.fine_tuning: PluginType.finetune_lora,
    PipelinePhaseType.rag: PluginType.rag,
    PipelinePhaseType.rlhf_dpo: PluginType.dpo,
    PipelinePhaseType.tool_use: PluginType.tool_use,
    PipelinePhaseType.evaluation: PluginType.evaluation,
    PipelinePhaseType.guardrails: PluginType.guardrails,
    PipelinePhaseType.population: PluginType.population,
    PipelinePhaseType.deployment: PluginType.deployment,
}

# Un'istanza SimulatedPlugin per fase, con metadati e stime dal documento
# plugindef (tabella fasi) — le stime di calcolo coincidono con
# PHASE_COMPUTE_ESTIMATES/estimateForPhase del mock frontend.
PLUGIN_REGISTRY: dict[PluginType, Plugin] = {
    PluginType.distillation: SimulatedPlugin(
        plugin_id="distillation",
        display_name="Distillazione",
        description="Self-instruct + SFT dello student.",
        local_minutes=90,
        cloud_minutes=10,
        cloud_cost=3.0,
    ),
    PluginType.rag: SimulatedPlugin(
        plugin_id="rag",
        display_name="RAG",
        description="Ingestion, embedding, indicizzazione, retrieval + reranking.",
        local_minutes=90,
        cloud_minutes=10,
        cloud_cost=3.0,
    ),
    PluginType.finetune_lora: SimulatedPlugin(
        plugin_id="finetune_lora",
        display_name="Fine-tuning casi reali",
        description="Fine-tuning parametro-efficiente.",
        local_minutes=130,
        cloud_minutes=8,
        cloud_cost=4.2,
    ),
    PluginType.dpo: SimulatedPlugin(
        plugin_id="dpo",
        display_name="RLHF / DPO",
        description="Ottimizzazione su dataset di preferenza.",
        local_minutes=100,
        cloud_minutes=6,
        cloud_cost=3.5,
    ),
    PluginType.tool_use: SimulatedPlugin(
        plugin_id="tool_use",
        display_name="Tool use",
        description="Definizione ed esecuzione di tool esterni.",
        local_minutes=90,
        cloud_minutes=10,
        cloud_cost=3.0,
    ),
    PluginType.evaluation: SimulatedPlugin(
        plugin_id="evaluation",
        display_name="Valutazione",
        description="Harness di valutazione e gate qualità.",
        local_minutes=90,
        cloud_minutes=10,
        cloud_cost=3.0,
    ),
    PluginType.guardrails: SimulatedPlugin(
        plugin_id="guardrails",
        display_name="Guardrail",
        description="Controlli semantici, confidenza, astensione.",
        local_minutes=90,
        cloud_minutes=10,
        cloud_cost=3.0,
    ),
    PluginType.population: SimulatedPlugin(
        plugin_id="population",
        display_name="Popolazione/selezione",
        description="Espansione a N pipeline sorelle in parallelo + merge.",
        local_minutes=90,
        cloud_minutes=10,
        cloud_cost=3.0,
    ),
    PluginType.deployment: SimulatedPlugin(
        plugin_id="deployment",
        display_name="Deployment",
        description="Produzione degli artefatti finali di rilascio.",
        local_minutes=90,
        cloud_minutes=10,
        cloud_cost=3.0,
        has_gate=False,
    ),
}


def get_plugin(plugin_type: PluginType) -> Plugin:
    return PLUGIN_REGISTRY[plugin_type]


def get_plugin_for_phase(phase_type: PipelinePhaseType) -> Plugin:
    return PLUGIN_REGISTRY[PHASE_TO_PLUGIN[phase_type]]


__all__ = [
    "ComputeEstimate",
    "Plugin",
    "ValidationResult",
    "PHASE_TO_PLUGIN",
    "PLUGIN_REGISTRY",
    "get_plugin",
    "get_plugin_for_phase",
]
