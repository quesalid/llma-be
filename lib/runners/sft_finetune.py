"""
    Runner della fase Fine-tuning: addestramento supervisionato (SFT) del
    modello student con adapter LoRA, sugli esempi JSONL del corpus (vedi
    lib.runners.sft_data).

    - Strategia (scelta dal worker in base alla GPU, RunSpec.strategy):
      "lora_16bit" = pesi del modello in bf16/fp16, "qlora_4bit" = pesi
      quantizzati a 4 bit con bitsandbytes (serve CUDA).
    - Parametri dalla configurazione della fase: lora_rank, lora_alpha,
      learning_rate, epochs, target_layers ("attention_only"/"attention_mlp").
    - Modello di partenza: se una fase precedente ha prodotto un adapter
      (RunSpec.input_model, vedi lib.model_lineage) lo si riprende e si
      continua ad addestrarlo; altrimenti se ne crea uno nuovo. In un adapter
      ripreso rank, alpha e layer sono quelli con cui è nato: i valori della
      configurazione di questa fase per quei parametri vengono ignorati.
    - Astensione: gli esempi di domande senza risposta delle fasi precedenti
      (input_model["abstentionQuestions"], lib.runners.abstention) si
      aggiungono agli esempi del corpus, al massimo ABSTENTION_SHARE_MAX.
    - Contesto: ogni caso del corpus si addestra anche nel formato del RAG,
      con i brani dei documenti più simili a domanda e risposta, se tra
      questi c'è quello con i dati della risposta (add_case_context). Senza,
      gli unici esempi con brani sarebbero le astensioni e il modello
      imparerebbe "brani presenti, quindi non lo so" (accuratezza dall'88%
      al 35% sul corpus esteso).
    - Risposte dei casi con i brani (case_answers, predefinito "complete"):
      il teacher le riscrive concise ma complete a partire da quella del caso
      e dai brani, perché i casi reali hanno spesso risposte brevi e il
      modello ne copiava lo stile, perdendo dati (risposte dimezzate sul
      corpus tecnico). Una riscrittura che perde un dato della risposta
      originale si scarta. "originali": le risposte dei casi così come sono.
      La versione senza brani resta sempre quella originale.
    - Pausa/ripresa: il Trainer salva checkpoint periodici in
      checkpoint_dir/trainer e alla ripresa riparte dall'ultimo.
    - Risultato: l'adapter in run_dir/adapter (PipelinePhase.outputModel, da
      cui partono le fasi successive) e due metriche provvisorie (loss sugli
      esempi tenuti da parte, miglioramento della perplexity rispetto al
      modello di partenza della fase) al posto di quelle della specifica, che
      richiedono una valutazione con giudice non ancora disponibile.

    Richiede il gruppo opzionale di dipendenze "gpu" (torch, transformers,
    peft, accelerate; bitsandbytes per QLoRA): senza, la harness riporta
    dependency_missing.
"""
import json
import math
import random
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

from lib.backends.errors import RunRejected
from lib.corpus_storage import get_corpus_storage
from lib.models import JobErrorCode, MetricType, ThresholdStatus
from lib.runners.context import RunContext
from lib.runners.hf_download import download_model
from lib.runners.abstention import CONTEXT_PASSAGES, similar_passages, write_abstention_examples
from lib.runners.answer_scoring import critical_tokens, normalize_tokens
from lib.runners.rag_prompt import with_context
from lib.teacher import teacher_budget_eur, teacher_client_from_spec
from lib.runners.sft_data import SftDataset, load_conversations, load_sft_dataset, training_files

SEED = 42
# Token per esempio: le conversazioni più lunghe vengono troncate.
MAX_LENGTH = int(os.environ.get("LLMA_SFT_MAX_LENGTH", "2048"))
# Batch effettivo = 1 esempio per passo x accumulo: con una sola GPU è il modo
# di avere batch ragionevoli senza moltiplicare la memoria.
# Quota massima di esempi di astensione nel fine-tuning (vedi _capped_abstention).
ABSTENTION_SHARE_MAX = 0.2
CASE_CONTEXT_FILE = "casi-con-contesto.jsonl"
COMPLETED_ANSWERS_FILE = "risposte-complete.jsonl"
COMPLETION_SYSTEM = (
    "Prepari dati di addestramento per un assistente AI che risponde usando una documentazione. "
    "Rispondi solo con un oggetto JSON, senza testo prima o dopo."
)
# Sezioni dei documenti per i brani dei casi, come nella distillazione.
CASE_SECTION_TOKENS = 600
GRADIENT_ACCUMULATION_STEPS = int(os.environ.get("LLMA_SFT_GRADIENT_ACCUMULATION", "8"))
# Miglioramento della perplexity oltre il quale la metrica è "sopra soglia".
PERPLEXITY_IMPROVEMENT_TARGET_PCT = 10.0
CHECKPOINTS_PER_RUN = 10

ATTENTION_MARKERS = ("attn", "attention")
MLP_MARKERS = ("mlp", "feed_forward", "ffn")

# Avanzamento all'interno dell'intervallo assegnato a train_sft (in
# percentuale di quell'intervallo): caricamento e valutazione iniziale
# occupano i primi punti, l'addestramento la parte centrale.
PROGRESS_TRAIN_START = 10
PROGRESS_TRAIN_END = 90


@dataclass
class SftResult:
    start_loss: float
    final_loss: float
    # Riferimento all'adapter salvato, per PipelinePhase.outputModel.
    model: dict


def run(ctx: RunContext) -> None:
    try:
        _run(ctx)
    except torch.cuda.OutOfMemoryError as exc:
        raise RunRejected(
            JobErrorCode.gpu_oom,
            f"Memoria GPU esaurita durante l'addestramento ({exc}). Riduci LLMA_SFT_MAX_LENGTH o usa il cloud.",
        ) from exc


def _run(ctx: RunContext) -> None:
    ensure_training_device()
    ctx.report_progress(1, "lettura degli esempi dal corpus")
    corpus_files = training_files(get_corpus_storage().local_files(ctx.spec.pipeline_id))
    # Gli esempi di astensione delle fasi precedenti si ripassano: addestrando
    # solo su domande con risposta il modello disimparerebbe ad astenersi.
    # Si riusano i file così come sono (con i loro brani di contesto); se una
    # fase precedente non li ha più, bastano le domande, senza contesto.
    input_model = ctx.spec.input_model or {}
    inherited = [Path(p) for p in input_model.get("abstentionFiles", []) if Path(p).exists()]
    if not inherited and input_model.get("abstentionQuestions"):
        questions = [(q, None) for q in input_model["abstentionQuestions"]]
        inherited = [write_abstention_examples(questions, ctx.run_dir / "abstention.jsonl")]
    teacher = None
    if ctx.spec.teacher is not None and str(ctx.spec.config.get("case_answers", "complete")) == "complete":
        teacher = teacher_client_from_spec(ctx.spec.teacher)
    contextual = add_case_context(ctx, corpus_files, ctx.run_dir / CASE_CONTEXT_FILE, teacher)
    if contextual is not None:
        corpus_files.append(contextual)
    if inherited:
        corpus_files.append(_capped_abstention(inherited, corpus_files, ctx.run_dir / "abstention-ripasso.jsonl"))
    dataset = load_sft_dataset(corpus_files, seed=SEED)
    result = train_sft(ctx, dataset, ctx.spec.config, progress_start=2, progress_end=99)
    cost = teacher.usage.cost_eur(teacher.option) if teacher is not None else None
    ctx.set_outputs(metrics=sft_metrics(result.start_loss, result.final_loss), model=result.model, cost=cost)


def add_case_context(ctx: RunContext, corpus_files: list[Path], output: Path, teacher=None,
                     budget_eur: float | None = None) -> Path | None:
    """I casi del corpus nel formato del RAG, in output: per ogni
    conversazione, all'ultima domanda si danno i CONTEXT_PASSAGES brani dei
    documenti (sezioni) più simili a domanda e risposta. Si tengono solo i
    casi in cui i brani contengono i dati della risposta: insegnare a
    rispondere senza prove nei brani insegnerebbe a inventare. None se il
    corpus non ha documenti o nessun caso ha brani adatti. budget_eur: spesa
    massima del teacher per le risposte complete (default: quella della
    pipeline)."""
    from transformers import AutoTokenizer

    from lib.runners.rag_build import build_chunks
    from lib.runners.rag_documents import TEXT_SUFFIXES, extract_documents

    sources = [p for p in get_corpus_storage().local_files(ctx.spec.pipeline_id)
               if p.suffix.lower() in (".pdf", *TEXT_SUFFIXES)]
    documents, _ = extract_documents(sources)
    if not documents:
        return None
    tokenizer = AutoTokenizer.from_pretrained(download_model(ctx.spec.model.hf_repo))
    chunks = build_chunks(tokenizer, documents, CASE_SECTION_TOKENS, 0, mode="sezioni")
    conversations, _ = load_conversations(corpus_files)
    rows = context_cases(conversations, chunks)
    print(f"Casi con i brani del RAG: {len(rows)} su {len(conversations)}", flush=True)
    if not rows:
        return None
    if teacher is not None:
        ctx.report_progress(2, "risposte complete dei casi")
        rows, rewritten = complete_answers(teacher, rows, ctx.run_dir / COMPLETED_ANSWERS_FILE,
                                           budget_eur if budget_eur is not None else teacher_budget_eur(ctx.spec.teacher))
        print(f"Risposte dei casi riscritte complete dal teacher: {rewritten} su {len(rows)} "
              f"(circa {teacher.usage.cost_eur(teacher.option):.2f} €)", flush=True)
    with open(output, "w", encoding="utf-8") as file:
        for messages in rows:
            file.write(json.dumps({"messages": messages, "withContext": True}, ensure_ascii=False) + "\n")
    return output


def complete_answers(teacher, rows: list[list[dict]], cache: Path, budget_eur: float | None) -> tuple[list[list[dict]], int]:
    """Le conversazioni con l'ultima risposta riscritta dal teacher, concisa
    ma completa, dai brani del messaggio di sistema. Si tiene la riscrittura
    solo se conserva i dati della risposta originale. Le riscritture si
    salvano in cache (per domanda) per la ripresa del run."""
    from lib.runners.judge import parse_verdict

    saved: dict[str, str] = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                saved[row["question"]] = row["answer"]
    out, rewritten = [], 0
    with open(cache, "a", encoding="utf-8") as file:
        for messages in rows:
            question, original = messages[-2]["content"], messages[-1]["content"]
            if question not in saved:
                if budget_eur is not None and teacher.usage.cost_eur(teacher.option) >= budget_eur:
                    out.append(messages)
                    continue
                reply = teacher.chat(
                    [{"role": "user", "content": _completion_prompt(messages[0]["content"], question, original)}],
                    system=COMPLETION_SYSTEM, max_tokens=800, json_mode=True,
                )
                saved[question] = str((parse_verdict(reply) or {}).get("risposta") or "").strip()
                file.write(json.dumps({"question": question, "answer": saved[question]}, ensure_ascii=False) + "\n")
                file.flush()
            answer = saved[question]
            needed = critical_tokens(original) - set(normalize_tokens(question))
            if answer and needed <= set(normalize_tokens(answer)):
                out.append([*messages[:-1], {"role": "assistant", "content": answer}])
                rewritten += 1
            else:
                out.append(messages)
    return out, rewritten


def _completion_prompt(context: str, question: str, original: str) -> str:
    return (
        f"Informazioni date all'assistente:\n\"\"\"\n{context}\n\"\"\"\n\nDomanda dell'utente: {question}\n"
        f"Risposta scritta da una persona: {original}\n\n"
        "Riscrivi la risposta come dovrebbe darla l'assistente: concisa ma completa, con tutti i dati che la domanda "
        "chiede e, per una procedura, tutti i passaggi e le condizioni presenti nelle informazioni. Tieni tutti i "
        "dati della risposta della persona; aggiungi solo ciò che le informazioni dicono e la domanda chiede, senza "
        "inventare. Nella stessa lingua della domanda, senza ripeterla e senza citare \"le informazioni\". "
        'Rispondi con un JSON: {"risposta": "..."}'
    )


def context_cases(conversations: list[list[dict]], chunks) -> list[list[dict]]:
    """Le conversazioni con i brani più simili come contesto dell'ultima
    domanda, solo se i brani contengono i dati della risposta."""
    out = []
    for messages in conversations:
        last = max((i for i, m in enumerate(messages) if m["role"] == "assistant"), default=None)
        if last is None or last == 0:
            continue
        question, answer = messages[last - 1]["content"], messages[last]["content"]
        passages = similar_passages(f"{question} {answer}", chunks, CONTEXT_PASSAGES)
        needed = critical_tokens(answer) - set(normalize_tokens(question))
        if not needed or not needed <= set(normalize_tokens(" ".join(passages))):
            continue
        out.append([*with_context(messages[:last], passages), messages[last], *messages[last + 1:]])
    return out


def _capped_abstention(files: list[Path], corpus_files: list[Path], output: Path) -> Path:
    """Gli esempi di astensione ereditati, al massimo ABSTENTION_SHARE_MAX
    del totale: se superano i casi del corpus il modello impara ad astenersi
    sempre (successo con 77 astensioni contro 52 casi: accuratezza all'1%)."""
    conversations, _ = load_conversations(files)
    corpus, _ = load_conversations(corpus_files)
    limit = int(len(corpus) * ABSTENTION_SHARE_MAX / (1 - ABSTENTION_SHARE_MAX))
    if len(conversations) > limit:
        random.Random(SEED).shuffle(conversations)
        conversations = conversations[:limit]
    with open(output, "w", encoding="utf-8") as file:
        for messages in conversations:
            file.write(json.dumps({"messages": messages, "abstention": True}, ensure_ascii=False) + "\n")
    print(f"Esempi di astensione ripassati: {len(conversations)} (casi del corpus: {len(corpus)})", flush=True)
    return output


def planned_hyperparameters(train_examples: int, params_billion: float) -> tuple[float, float]:
    """(epoche massime, learning rate) per gli adapter LoRA, in base alla
    quantità di esempi e alla taglia del modello: con pochi esempi servono più
    passate; i modelli più grandi vogliono un learning rate più basso.
    L'arresto anticipato toglie le epoche che non migliorano la verifica."""
    if train_examples < 200:
        epochs = 5.0
    elif train_examples < 1000:
        epochs = 3.0
    else:
        epochs = 2.0
    if params_billion <= 3:
        learning_rate = 2e-4
    elif params_billion <= 8:
        learning_rate = 1e-4
    else:
        learning_rate = 5e-5
    return epochs, learning_rate


def ensure_training_device() -> bool:
    """True se c'è CUDA. Senza GPU l'addestramento si rifiuta, salvo
    LLMA_ALLOW_CPU_TRAINING=1 (solo per prove con modelli minuscoli)."""
    use_cuda = torch.cuda.is_available()
    if not use_cuda and os.environ.get("LLMA_ALLOW_CPU_TRAINING") != "1":
        raise RunRejected(
            JobErrorCode.no_gpu,
            "CUDA non disponibile sul worker: l'addestramento richiede una GPU NVIDIA con driver e torch CUDA.",
        )
    return use_cuda


def train_sft(
    ctx: RunContext,
    dataset: SftDataset,
    config: dict,
    *,
    progress_start: float,
    progress_end: float,
    gradient_accumulation: int = GRADIENT_ACCUMULATION_STEPS,
    seed: int = SEED,
    tools: list[dict] | None = None,
) -> SftResult:
    """Addestra l'adapter LoRA dello student (nuovo, o ripreso dalla fase
    precedente) sugli esempi di dataset e lo salva in run_dir/adapter.
    L'avanzamento riportato va da progress_start a progress_end."""
    spec = ctx.spec
    set_seed(seed)
    use_cuda = torch.cuda.is_available()

    def progress(share: float, message: str) -> None:
        ctx.report_progress(progress_start + (progress_end - progress_start) * share / 100, message)

    progress(0, f"download di {spec.model.hf_repo}")
    model_dir = download_model(spec.model.hf_repo)

    progress(2, f"caricamento di {spec.model.hf_repo}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.chat_template is None:
        raise RunRejected(
            JobErrorCode.run_failed,
            f"Il modello {spec.model.hf_repo} non ha un chat template: non è un modello instruct/chat.",
        )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_examples = _tokenize_all(tokenizer, dataset.train, tools)
    eval_examples = _tokenize_all(tokenizer, dataset.eval, tools)
    if not train_examples or not eval_examples:
        raise RunRejected(
            JobErrorCode.missing_training_data,
            f"Nessuna risposta da imparare entro {MAX_LENGTH} token: esempi troppo lunghi (LLMA_SFT_MAX_LENGTH).",
        )

    model = _load_model(model_dir, spec.strategy or "lora_16bit", use_cuda)
    model = attach_adapter(model, spec.input_model, spec.model.hf_repo, config)

    epochs = float(config.get("epochs", 3))
    learning_rate = float(config.get("learning_rate", 1e-4))
    early_stopping = False
    if str(config.get("hyperparameters", "manual")) == "auto":
        epochs, learning_rate = planned_hyperparameters(len(train_examples), spec.model.params_billion)
        early_stopping = True
        print(f"Iperparametri dal piano: {epochs:g} epoche (al massimo), learning rate {learning_rate:g}, "
              "arresto anticipato sulla loss di verifica", flush=True)
    steps_per_epoch = math.ceil(len(train_examples) / gradient_accumulation)
    total_steps = max(1, math.ceil(steps_per_epoch * epochs))
    bf16 = use_cuda and torch.cuda.is_bf16_supported()
    trainer_dir = ctx.checkpoint_dir / "trainer"
    args = TrainingArguments(
        output_dir=str(trainer_dir),
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=gradient_accumulation,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,  # < 1 = frazione dei passi totali (transformers 5)
        logging_steps=10,
        # Con l'arresto anticipato si valuta e si salva a ogni epoca e si tiene
        # l'adapter con la loss di verifica migliore.
        save_strategy="epoch" if early_stopping else "steps",
        save_steps=max(1, total_steps // CHECKPOINTS_PER_RUN),
        save_total_limit=2,
        eval_strategy="epoch" if early_stopping else "no",
        load_best_model_at_end=early_stopping,
        metric_for_best_model="eval_loss" if early_stopping else None,
        greater_is_better=False if early_stopping else None,
        report_to=[],
        bf16=bf16,
        fp16=use_cuda and not bf16,
        gradient_checkpointing=use_cuda,
        gradient_checkpointing_kwargs={"use_reentrant": False} if use_cuda else None,
        remove_unused_columns=False,
        disable_tqdm=True,
        seed=seed,
        use_cpu=not use_cuda,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_examples,
        eval_dataset=eval_examples,
        data_collator=PaddingCollator(tokenizer.pad_token_id),
        callbacks=[ProgressCallback(progress), *([EarlyStoppingCallback(early_stopping_patience=1)] if early_stopping else [])],
    )

    # Loss del modello di partenza della fase sugli esempi di valutazione:
    # prima di addestrare, il modello è esattamente quello da cui la fase
    # parte (il modello base con un adapter nuovo, che non cambia ancora
    # l'output, oppure l'adapter della fase precedente). Si salva: alla
    # ripresa i pesi non sono più quelli di partenza e la misura non si
    # potrebbe ripetere.
    start_eval_path = ctx.checkpoint_dir / "start_eval.json"
    if start_eval_path.exists():
        start_loss = json.loads(start_eval_path.read_text())["eval_loss"]
    else:
        progress(5, "valutazione del modello di partenza")
        start_loss = trainer.evaluate()["eval_loss"]
        start_eval_path.write_text(json.dumps({"eval_loss": start_loss}))

    last_checkpoint = get_last_checkpoint(str(trainer_dir)) if trainer_dir.is_dir() else None
    progress(PROGRESS_TRAIN_START, "ripresa dall'ultimo checkpoint" if last_checkpoint else "addestramento")
    trainer.train(resume_from_checkpoint=last_checkpoint)

    progress(PROGRESS_TRAIN_END, "valutazione del modello addestrato")
    final_loss = trainer.evaluate()["eval_loss"]

    progress(95, "salvataggio dell'adapter")
    adapter_dir = ctx.run_dir / "adapter"
    # Il modello è stato caricato dalla cache locale di HF: senza questo,
    # adapter_config.json indicherebbe come base quel percorso, valido solo
    # su questa macchina, invece del repo (che serve all'export e al cloud).
    model.peft_config["default"].base_model_name_or_path = spec.model.hf_repo
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    return SftResult(
        start_loss=start_loss,
        final_loss=final_loss,
        model={
            "kind": "lora_adapter",
            "path": str(adapter_dir.resolve()),
            "baseModel": spec.model.hf_repo,
            "jobId": spec.job_id,
            # Le domande di astensione viste in addestramento lungo tutta la
            # catena: la valutazione non deve misurare l'astensione su quelle.
            "abstentionQuestions": list((spec.input_model or {}).get("abstentionQuestions", [])),
            "abstentionFiles": list((spec.input_model or {}).get("abstentionFiles", [])),
            # L'adapter da cui questa fase è ripartita (es. quello della
            # distillazione): la valutazione lo confronta con questo e tiene
            # il migliore (lib.runners.evaluate.adapter_choice).
            "previousAdapter": _adapter_reference(spec.input_model),
        },
    )


def _adapter_reference(input_model: dict | None) -> dict | None:
    if not input_model or not input_model.get("path"):
        return None
    return {key: input_model[key] for key in ("kind", "path", "baseModel", "jobId") if key in input_model}


def attach_adapter(model, input_model: dict | None, base_repo: str, config: dict):
    """Il modello con l'adapter LoRA da addestrare: quello prodotto dalla
    fase precedente, ripreso così com'è, oppure uno nuovo con i parametri
    della configurazione di questa fase."""
    if input_model is None:
        lora_config = LoraConfig(
            r=int(config.get("lora_rank", 16)),
            lora_alpha=int(config.get("lora_alpha", 32)),
            lora_dropout=0.05,
            target_modules=target_modules(model, str(config.get("target_layers", "attention_only"))),
            task_type="CAUSAL_LM",
        )
        return get_peft_model(model, lora_config)

    if input_model.get("kind") != "lora_adapter":
        raise RunRejected(
            JobErrorCode.run_failed, f"Modello della fase precedente di tipo non supportato: {input_model.get('kind')}"
        )
    if input_model.get("baseModel") != base_repo:
        raise RunRejected(
            JobErrorCode.run_failed,
            f"L'adapter della fase precedente è stato addestrato su {input_model.get('baseModel')}, "
            f"non su {base_repo}.",
        )
    adapter_path = Path(input_model["path"])
    if not adapter_path.is_dir():
        raise RunRejected(
            JobErrorCode.run_failed,
            f"Adapter della fase precedente non trovato in {adapter_path}: riesegui la fase che l'ha prodotto.",
        )
    model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=True)

    inherited = model.peft_config["default"]
    requested = (int(config.get("lora_rank", inherited.r)), int(config.get("lora_alpha", inherited.lora_alpha)))
    if requested != (inherited.r, inherited.lora_alpha):
        # Nel log del runner: l'adapter non si può ridimensionare senza
        # perdere quanto imparato nelle fasi precedenti.
        print(
            f"lora_rank/lora_alpha della fase ({requested[0]}/{requested[1]}) ignorati: l'adapter ripreso "
            f"dalla fase precedente ha rank {inherited.r} e alpha {inherited.lora_alpha}.",
            flush=True,
        )
    return model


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


def tokenize_conversation(tokenizer, messages: list[dict], max_length: int, tools: list[dict] | None = None) -> dict | None:
    """input_ids della conversazione con le label solo sulle risposte
    "assistant" (anche le chiamate agli strumenti): il resto (system, domande,
    risultati degli strumenti, marcatori del template) vale -100 e non
    contribuisce alla loss. tools: gli strumenti nel formato "function", che
    il chat template mette nel prompt di sistema. None se il troncamento
    elimina ogni risposta."""
    input_ids = _chat_ids(tokenizer, messages, tools=tools)
    labels = [-100] * len(input_ids)
    for index, message in enumerate(messages):
        if message["role"] != "assistant" or index == 0:
            continue
        start = len(_chat_ids(tokenizer, messages[:index], add_generation_prompt=True, tools=tools))
        end = len(_chat_ids(tokenizer, messages[: index + 1], tools=tools))
        labels[start:end] = input_ids[start:end]
    input_ids, labels = input_ids[:max_length], labels[:max_length]
    if all(label == -100 for label in labels):
        return None
    return {"input_ids": input_ids, "labels": labels}


def _chat_ids(tokenizer, messages: list[dict], add_generation_prompt: bool = False, tools: list[dict] | None = None) -> list[int]:
    return list(
        tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=True, add_generation_prompt=add_generation_prompt, return_dict=False
        )
    )


def _tokenize_all(tokenizer, conversations: list[list[dict]], tools: list[dict] | None = None) -> list[dict]:
    """Gli strumenti vanno solo nelle conversazioni con l'istruzione degli
    strumenti: gli esempi di ripasso nel formato del RAG (fase Tool use) si
    addestrano come li vedono la valutazione e il server senza strumenti."""
    examples = (tokenize_conversation(tokenizer, messages, MAX_LENGTH, tools if uses_tools(messages) else None)
                for messages in conversations)
    return [example for example in examples if example is not None]


def uses_tools(messages: list[dict]) -> bool:
    from lib.runners.tool_prompt import TOOL_INSTRUCTION

    return bool(messages) and messages[0]["role"] == "system" and messages[0]["content"].startswith(TOOL_INSTRUCTION)


def sft_metrics(start_loss: float, final_loss: float) -> list[dict]:
    """start_loss = loss del modello all'inizio della fase: il miglioramento
    misura il contributo di questa fase, non quello cumulativo."""
    # exp() limitato: una loss enorme (modello molto lontano dal dominio)
    # non deve andare in overflow.
    start_perplexity = math.exp(min(start_loss, 50))
    final_perplexity = math.exp(min(final_loss, 50))
    improvement = (start_perplexity - final_perplexity) / start_perplexity * 100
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
            "thresholdStatus": (ThresholdStatus.above if final_loss < start_loss else ThresholdStatus.below).value,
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
    """progress(quota 0-100 dell'intervallo di train_sft, messaggio)."""

    def __init__(self, progress):
        self.progress = progress

    def on_step_end(self, args, state, control, **kwargs):
        if state.max_steps:
            share = state.global_step / state.max_steps
            self.progress(
                PROGRESS_TRAIN_START + (PROGRESS_TRAIN_END - PROGRESS_TRAIN_START) * share,
                f"addestramento: passo {state.global_step}/{state.max_steps}",
            )
