"""
    Può questa fase, con questo modello student, girare sulla GPU locale? E
    con quale strategia (precisione/quantizzazione)? Funzioni pure, senza I/O:
    le usano sia FastAPI prima dell'avvio (lib.preflight, con le capacità
    pubblicate dal worker) sia il worker al submit (con quelle rilevate in
    quell'istante).

    Le stime di VRAM sono euristiche volutamente prudenti (pesi + margine per
    attivazioni, stati dell'ottimizzatore degli adapter, contesto CUDA): la
    verifica definitiva resta il runner, che riporta gpu_oom se sbagliano.
"""
from dataclasses import dataclass

from lib.capabilities import LocalCapabilities
from lib.model_catalog import StudentModel
from lib.models import JobErrorCode, PipelinePhaseType

# Fasi che addestrano il modello (adapter LoRA): servono memoria per
# gradienti e ottimizzatore oltre ai pesi. Le altre lo usano solo in
# inferenza (generazione, valutazione, export).
TRAINING_PHASES = {
    PipelinePhaseType.distillation,
    PipelinePhaseType.fine_tuning,
    PipelinePhaseType.rlhf_dpo,
    PipelinePhaseType.population,
}

# Fasi che non usano la GPU: il RAG usa solo un piccolo modello di
# embedding, il deployment fonde e salva i pesi in RAM. Girano anche su CPU.
PHASES_WITHOUT_GPU = {PipelinePhaseType.rag, PipelinePhaseType.deployment}

# VRAM della più grande GPU singola di uso comune (A100/H100 da 80 GB).
LARGEST_SINGLE_GPU_GB = 80


@dataclass(frozen=True)
class Strategy:
    name: str
    bytes_per_param: float
    overhead_ratio: float
    fixed_overhead_gb: float


# In ordine di preferenza: la prima che entra in VRAM vince (più precisione
# = risultato migliore, la quantizzazione 4 bit è il ripiego).
TRAINING_STRATEGIES = (
    Strategy("lora_16bit", bytes_per_param=2.0, overhead_ratio=0.15, fixed_overhead_gb=2.0),
    Strategy("qlora_4bit", bytes_per_param=0.55, overhead_ratio=0.15, fixed_overhead_gb=2.0),
)
INFERENCE_STRATEGIES = (
    Strategy("inference_16bit", bytes_per_param=2.0, overhead_ratio=0.10, fixed_overhead_gb=1.0),
    Strategy("inference_4bit", bytes_per_param=0.55, overhead_ratio=0.10, fixed_overhead_gb=1.0),
)


@dataclass
class Feasibility:
    ok: bool
    strategy: str | None = None
    estimated_vram_gb: float | None = None
    code: JobErrorCode | None = None
    message: str | None = None

    @classmethod
    def rejected(cls, code: JobErrorCode, message: str) -> "Feasibility":
        return cls(ok=False, code=code, message=message)


def strategies_for(phase_type: PipelinePhaseType) -> tuple[Strategy, ...]:
    return TRAINING_STRATEGIES if phase_type in TRAINING_PHASES else INFERENCE_STRATEGIES


def estimate_vram_gb(model: StudentModel, strategy: Strategy) -> float:
    weights_gb = model.params_billion * strategy.bytes_per_param
    return round(weights_gb * (1 + strategy.overhead_ratio) + strategy.fixed_overhead_gb, 1)


def _no_local_worker() -> Feasibility:
    return Feasibility.rejected(
        JobErrorCode.no_local_worker,
        "Nessun worker locale attivo: avvia il worker Celery sulla coda 'local' oppure usa il cloud.",
    )


def fits_any_single_gpu(model: StudentModel, phase_type: PipelinePhaseType) -> bool:
    """Il modello entra, almeno con la strategia più leggera, nella più
    grande GPU singola in commercio? Se no, nessuna macchina locale potrà
    mai eseguirlo (niente model parallelism): è da cloud a prescindere da
    quale GPU abbia il worker."""
    lightest = strategies_for(phase_type)[-1]
    return estimate_vram_gb(model, lightest) <= LARGEST_SINGLE_GPU_GB


def check_local_feasibility(
    model: StudentModel, phase_type: PipelinePhaseType, capabilities: LocalCapabilities | None
) -> Feasibility:
    """Verifica contro la VRAM *totale*: dice se il run è possibile su questa
    macchina, non se lo è adesso (vedi fits_in_free_vram). capabilities None
    = nessun worker locale attivo."""
    if phase_type in PHASES_WITHOUT_GPU:
        if capabilities is None:
            return _no_local_worker()
        return Feasibility(ok=True)
    if not fits_any_single_gpu(model, phase_type):
        return Feasibility.rejected(
            JobErrorCode.model_not_supported_locally,
            f"Il modello {model.id} ({model.params_billion:g}B parametri) non può essere eseguito su una "
            "GPU locale: usa l'esecuzione in cloud.",
        )
    if capabilities is None:
        return _no_local_worker()
    gpu = capabilities.best_gpu
    if gpu is None:
        return Feasibility.rejected(
            JobErrorCode.no_gpu, "Nessuna GPU NVIDIA rilevata sulla macchina del worker locale: usa il cloud."
        )

    required_gb = 0.0
    for strategy in strategies_for(phase_type):
        required_gb = estimate_vram_gb(model, strategy)
        if required_gb <= gpu.vramTotalGb:
            return Feasibility(ok=True, strategy=strategy.name, estimated_vram_gb=required_gb)

    return Feasibility.rejected(
        JobErrorCode.insufficient_vram,
        f"Il modello {model.id} richiede almeno ~{required_gb:g} GB di VRAM anche quantizzato a 4 bit, "
        f"la GPU {gpu.name} ne ha {gpu.vramTotalGb:g}: usa il cloud o un modello più piccolo.",
    )


def fits_in_free_vram(feasibility: Feasibility, capabilities: LocalCapabilities) -> bool:
    """La strategia scelta entra nella VRAM libera in questo istante? Se no
    (GPU occupata da un altro processo) il run va solo rimandato."""
    if feasibility.estimated_vram_gb is None:
        return True  # la fase non usa la GPU (PHASES_WITHOUT_GPU)
    gpu = capabilities.best_gpu
    return gpu is not None and feasibility.estimated_vram_gb is not None and (
        gpu.vramFreeGb >= feasibility.estimated_vram_gb
    )
