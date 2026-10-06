import os

from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError

from lib.backends.errors import RunRejected
from lib.models import JobErrorCode

# File che servono per usare un modello: pesi safetensors, configurazione,
# tokenizer e chat template. Si saltano i pesi in altri formati
# (pytorch_model.bin, GGUF, ONNX) che alcuni repo pubblicano in aggiunta.
MODEL_FILE_PATTERNS = ["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model", "*.tiktoken"]


def download_model(repo: str) -> str:
    """Scarica (o ritrova nella cache di HF) un modello e ne ritorna la
    cartella locale. Passo separato dal caricamento: se il download fallisce,
    transformers riporta solo un fuorviante "Can't load the model ... make
    sure ... pytorch_model.bin", nascondendo la causa vera (rete, accesso)."""
    try:
        return snapshot_download(repo, token=os.environ.get("HF_TOKEN") or None, allow_patterns=MODEL_FILE_PATTERNS)
    except GatedRepoError as exc:
        raise RunRejected(
            JobErrorCode.model_download_failed,
            f"Accesso negato a {repo}: accetta la licenza su huggingface.co e verifica che HF_TOKEN abbia "
            "accesso ai repo gated.",
        ) from exc
    except Exception as exc:
        raise RunRejected(
            JobErrorCode.model_download_failed,
            f"Download di {repo} da Hugging Face non riuscito ({type(exc).__name__}: {str(exc)[:300]}). "
            "Riprova; se la rete blocca il trasferimento Xet di Hugging Face, imposta HF_HUB_DISABLE_XET=1 "
            "nel .env del worker.",
        ) from exc
