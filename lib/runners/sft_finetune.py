"""
    Runner della fase Fine-tuning: addestramento supervisionato (SFT) del
    modello student con adapter LoRA, sugli esempi JSONL del corpus (vedi
    lib.runners.sft_data).

    - Strategia (scelta dal worker in base alla GPU, RunSpec.strategy):
      "lora_16bit" = pesi del modello in bf16/fp16, "qlora_4bit" = pesi
      quantizzati a 4 bit con bitsandbytes (serve CUDA).
    - Parametri dalla configurazione della fase: lora_rank, lora_alpha,
      learning_rate, epochs, target_layers ("attention_only"/"attention_mlp").
    - Pausa/ripresa: il Trainer salva checkpoint periodici in
      checkpoint_dir/trainer e alla ripresa riparte dall'ultimo.
    - Risultato: l'adapter in run_dir/adapter e due metriche provvisorie (loss
      sugli esempi tenuti da parte, miglioramento della perplexity rispetto
      al modello base) al posto di quelle della specifica, che richiedono una
      valutazione con giudice non ancora disponibile.

    Richiede il gruppo opzionale di dipendenze "gpu" (torch, transformers,
    peft, accelerate; bitsandbytes per QLoRA): senza, la harness riporta
    dependency_missing.
"""
import json
import math
import os

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)
from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError
from transformers.trainer_utils import get_last_checkpoint

from lib.backends.errors import RunRejected
from lib.corpus_storage import get_corpus_storage
from lib.models import JobErrorCode, MetricType, ThresholdStatus
from lib.runners.context import RunContext
from lib.runners.sft_data import load_sft_dataset

SEED = 42
# Token per esempio: le conversazioni più lunghe vengono troncate.
MAX_LENGTH = int(os.environ.get("LLMA_SFT_MAX_LENGTH", "2048"))
# Batch effettivo = 1 esempio per passo x accumulo: con una sola GPU è il modo
# di avere batch ragionevoli senza moltiplicare la memoria.
GRADIENT_ACCUMULATION_STEPS = int(os.environ.get("LLMA_SFT_GRADIENT_ACCUMULATION", "8"))
# Miglioramento della perplexity oltre il quale la metrica è "sopra soglia".
PERPLEXITY_IMPROVEMENT_TARGET_PCT = 10.0
CHECKPOINTS_PER_RUN = 10
# File che servono per addestrare: pesi safetensors, configurazione,
# tokenizer e chat template. Si saltano i pesi in altri formati
# (pytorch_model.bin, GGUF, ONNX) che alcuni repo pubblicano in aggiunta.
MODEL_FILE_PATTERNS = ["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model", "*.tiktoken"]

ATTENTION_MARKERS = ("attn", "attention")
MLP_MARKERS = ("mlp", "feed_forward", "ffn")

# Avanzamento complessivo: caricamento e valutazione iniziale occupano i
# primi punti, l'addestramento la parte centrale.
PROGRESS_TRAIN_START = 10
PROGRESS_TRAIN_END = 90


def run(ctx: RunContext) -> None:
    try:
        _run(ctx)
    except torch.cuda.OutOfMemoryError as exc:
        raise RunRejected(
            JobErrorCode.gpu_oom,
            f"Memoria GPU esaurita durante il fine-tuning ({exc}). Riduci LLMA_SFT_MAX_LENGTH o usa il cloud.",
        ) from exc


def _run(ctx: RunContext) -> None:
    spec = ctx.spec
    config = spec.config
    set_seed(SEED)

    use_cuda = torch.cuda.is_available()
    if not use_cuda and os.environ.get("LLMA_ALLOW_CPU_TRAINING") != "1":
        raise RunRejected(
            JobErrorCode.no_gpu,
            "CUDA non disponibile sul worker: il fine-tuning richiede una GPU NVIDIA con driver e torch CUDA.",
        )

    ctx.report_progress(1, "lettura degli esempi dal corpus")
    corpus_files = [p for p in get_corpus_storage().local_files(spec.pipeline_id) if p.suffix.lower() == ".jsonl"]
    dataset = load_sft_dataset(corpus_files, seed=SEED)

    ctx.report_progress(2, f"download di {spec.model.hf_repo}")
    token = os.environ.get("HF_TOKEN") or None
    model_dir = download_model(spec.model.hf_repo, token)

    ctx.report_progress(4, f"caricamento di {spec.model.hf_repo}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.chat_template is None:
        raise RunRejected(
            JobErrorCode.run_failed,
            f"Il modello {spec.model.hf_repo} non ha un chat template: non è un modello instruct/chat.",
        )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_examples = _tokenize_all(tokenizer, dataset.train)
    eval_examples = _tokenize_all(tokenizer, dataset.eval)
    if not train_examples or not eval_examples:
        raise RunRejected(
            JobErrorCode.missing_training_data,
            f"Nessuna risposta da imparare entro {MAX_LENGTH} token: esempi troppo lunghi (LLMA_SFT_MAX_LENGTH).",
        )

    model = _load_model(model_dir, spec.strategy or "lora_16bit", use_cuda)
    lora_config = LoraConfig(
        r=int(config.get("lora_rank", 16)),
        lora_alpha=int(config.get("lora_alpha", 32)),
        lora_dropout=0.05,
        target_modules=target_modules(model, str(config.get("target_layers", "attention_only"))),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    epochs = float(config.get("epochs", 3))
    steps_per_epoch = math.ceil(len(train_examples) / GRADIENT_ACCUMULATION_STEPS)
    total_steps = max(1, math.ceil(steps_per_epoch * epochs))
    bf16 = use_cuda and torch.cuda.is_bf16_supported()
    trainer_dir = ctx.checkpoint_dir / "trainer"
    args = TrainingArguments(
        output_dir=str(trainer_dir),
        num_train_epochs=epochs,
        learning_rate=float(config.get("learning_rate", 1e-4)),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,  # < 1 = frazione dei passi totali (transformers 5)
        logging_steps=10,
        save_strategy="steps",
        save_steps=max(1, total_steps // CHECKPOINTS_PER_RUN),
        save_total_limit=2,
        eval_strategy="no",
        report_to=[],
        bf16=bf16,
        fp16=use_cuda and not bf16,
        gradient_checkpointing=use_cuda,
        gradient_checkpointing_kwargs={"use_reentrant": False} if use_cuda else None,
        remove_unused_columns=False,
        disable_tqdm=True,
        seed=SEED,
        use_cpu=not use_cuda,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_examples,
        eval_dataset=eval_examples,
        data_collator=PaddingCollator(tokenizer.pad_token_id),
        callbacks=[ProgressCallback(ctx)],
    )

    # Loss del modello base sugli esempi di valutazione: gli adapter LoRA
    # appena creati non cambiano ancora l'output, quindi valutare ora equivale
    # a valutare il modello base. Si salva: alla ripresa i pesi non sono più
    # quelli di partenza e la misura non si potrebbe ripetere.
    base_eval_path = ctx.checkpoint_dir / "base_eval.json"
    if base_eval_path.exists():
        base_loss = json.loads(base_eval_path.read_text())["eval_loss"]
    else:
        ctx.report_progress(5, "valutazione del modello base")
        base_loss = trainer.evaluate()["eval_loss"]
        base_eval_path.write_text(json.dumps({"eval_loss": base_loss}))

    last_checkpoint = get_last_checkpoint(str(trainer_dir)) if trainer_dir.is_dir() else None
    ctx.report_progress(PROGRESS_TRAIN_START, "ripresa dall'ultimo checkpoint" if last_checkpoint else "addestramento")
    trainer.train(resume_from_checkpoint=last_checkpoint)

    ctx.report_progress(PROGRESS_TRAIN_END, "valutazione del modello addestrato")
    final_loss = trainer.evaluate()["eval_loss"]

    ctx.report_progress(95, "salvataggio dell'adapter")
    adapter_dir = ctx.run_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    ctx.set_outputs(metrics=sft_metrics(base_loss, final_loss))


def download_model(repo: str, token: str | None) -> str:
    """Scarica (o ritrova nella cache di HF) pesi e tokenizer e ne ritorna la
    cartella locale. Passo separato dal caricamento: se il download fallisce,
    transformers riporta solo un fuorviante "Can't load the model ... make
    sure ... pytorch_model.bin", nascondendo la causa vera (rete, accesso)."""
    try:
        return snapshot_download(repo, token=token, allow_patterns=MODEL_FILE_PATTERNS)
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


def _load_model(model_dir: str, strategy: str, use_cuda: bool):
    compute_dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else torch.float16
    if strategy == "qlora_4bit":
        if not use_cuda:
            raise RunRejected(JobErrorCode.no_gpu, "QLoRA 4 bit richiede una GPU CUDA.")
        from transformers import BitsAndBytesConfig

        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            dtype=compute_dtype,
            device_map={"": 0},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            ),
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        # Su CPU (solo per prove, LLMA_ALLOW_CPU_TRAINING) i 16 bit non servono.
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=compute_dtype if use_cuda else torch.float32)
        if use_cuda:
            model.to("cuda")
            # Con il gradient checkpointing gli input devono richiedere il
            # gradiente, altrimenti gli adapter LoRA non ne ricevono.
            model.enable_input_require_grads()
    model.config.use_cache = False
    return model


def target_modules(model, target_layers: str) -> list[str]:
    """Nomi dei layer lineari su cui applicare LoRA. Si cercano per posizione
    (dentro l'attenzione, ed eventualmente l'MLP) e non per nome fisso:
    le famiglie di modelli li chiamano in modi diversi (q_proj/k_proj/v_proj
    in Llama e Qwen, qkv_proj in Phi-3, ...)."""
    include_mlp = target_layers == "attention_mlp"
    names = set()
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        parents = name.lower().split(".")[:-1]
        in_attention = any(marker in part for part in parents for marker in ATTENTION_MARKERS)
        in_mlp = any(marker in part for part in parents for marker in MLP_MARKERS)
        if in_attention or (include_mlp and in_mlp):
            names.add(name.split(".")[-1])
    if not names:
        raise RunRejected(
            JobErrorCode.run_failed, "Nessun layer di attenzione riconosciuto nel modello per applicare LoRA."
        )
    return sorted(names)


def tokenize_conversation(tokenizer, messages: list[dict], max_length: int) -> dict | None:
    """input_ids della conversazione con le label solo sulle risposte
    "assistant": il resto (system, domande, marcatori del template) vale -100
    e non contribuisce alla loss. None se il troncamento elimina ogni risposta."""
    input_ids = _chat_ids(tokenizer, messages)
    labels = [-100] * len(input_ids)
    for index, message in enumerate(messages):
        if message["role"] != "assistant" or index == 0:
            continue
        start = len(_chat_ids(tokenizer, messages[:index], add_generation_prompt=True))
        end = len(_chat_ids(tokenizer, messages[: index + 1]))
        labels[start:end] = input_ids[start:end]
    input_ids, labels = input_ids[:max_length], labels[:max_length]
    if all(label == -100 for label in labels):
        return None
    return {"input_ids": input_ids, "labels": labels}


def _chat_ids(tokenizer, messages: list[dict], add_generation_prompt: bool = False) -> list[int]:
    return list(
        tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=add_generation_prompt, return_dict=False
        )
    )


def _tokenize_all(tokenizer, conversations: list[list[dict]]) -> list[dict]:
    examples = (tokenize_conversation(tokenizer, messages, MAX_LENGTH) for messages in conversations)
    return [example for example in examples if example is not None]


def sft_metrics(base_loss: float, final_loss: float) -> list[dict]:
    # exp() limitato: una loss enorme (modello base molto lontano dal
    # dominio) non deve andare in overflow.
    base_perplexity = math.exp(min(base_loss, 50))
    final_perplexity = math.exp(min(final_loss, 50))
    improvement = (base_perplexity - final_perplexity) / base_perplexity * 100
    if improvement >= PERPLEXITY_IMPROVEMENT_TARGET_PCT:
        improvement_status = ThresholdStatus.above
    elif improvement > 0:
        improvement_status = ThresholdStatus.at_limit
    else:
        improvement_status = ThresholdStatus.below
    return [
        {
            "type": MetricType.eval_loss.value,
            "value": f"{final_loss:.3f}",
            "thresholdStatus": (ThresholdStatus.above if final_loss < base_loss else ThresholdStatus.below).value,
        },
        {
            "type": MetricType.perplexity_improvement.value,
            "value": f"{improvement:.1f}%",
            "thresholdStatus": improvement_status.value,
        },
    ]


class PaddingCollator:
    """Batch di lunghezza uniforme: pad a destra, label di padding a -100."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, examples: list[dict]) -> dict:
        length = max(len(example["input_ids"]) for example in examples)
        input_ids, labels, attention_mask = [], [], []
        for example in examples:
            padding = length - len(example["input_ids"])
            input_ids.append(example["input_ids"] + [self.pad_token_id] * padding)
            labels.append(example["labels"] + [-100] * padding)
            attention_mask.append([1] * len(example["input_ids"]) + [0] * padding)
        return {
            "input_ids": torch.tensor(input_ids),
            "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(attention_mask),
        }


class ProgressCallback(TrainerCallback):
    def __init__(self, ctx: RunContext):
        self.ctx = ctx

    def on_step_end(self, args, state, control, **kwargs):
        if state.max_steps:
            share = state.global_step / state.max_steps
            self.ctx.report_progress(
                PROGRESS_TRAIN_START + (PROGRESS_TRAIN_END - PROGRESS_TRAIN_START) * share,
                f"addestramento: passo {state.global_step}/{state.max_steps}",
            )
