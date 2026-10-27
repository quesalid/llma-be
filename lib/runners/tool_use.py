"""
    Runner della fase Tool use (piano "Agente con strumenti", passo C):
    lo student impara a usare gli strumenti della pipeline (RunSpec.tools).

    1. Ambiente: database di prova per ogni query_sql (copia d'esempio
       dell'utente; senza, schema proposto dal teacher; tabelle vuote
       riempite dal teacher: lib.tools.sim.sql) e ricerca nell'indice RAG
       della pipeline per cerca_documenti.
    2. Scenari (lib.runners.tool_scenarios): test_prompts_per_tool richieste
       per strumento, divise tra i tipi applicabili; ognuna eseguita dal
       teacher in un ambiente nuovo (con un errore forzato per gli scenari
       "errore dello strumento").
    3. Verifica: controlli per tipo e punteggio del teacher; gli esempi sotto
       review_confidence_threshold vanno in da_rivedere.jsonl e non in
       addestramento (la revisione è facoltativa: senza, si scartano).
    4. Addestramento: LoRA sull'adapter delle fasi precedenti, con gli
       strumenti nel chat template (lib.runners.tool_prompt.functions);
       iperparametri dal piano con arresto anticipato. Verifica su scenari
       tenuti da parte. Agli esempi con strumenti si aggiungono, come
       ripasso, i casi del corpus nel formato del RAG (senza strumenti, al
       più REHEARSAL_SHARE del totale): addestrato solo sugli strumenti,
       l'adapter perdeva 12 punti sulle risposte dai documenti.

    Il lavoro si salva man mano (scenari.jsonl, esempi.jsonl, database di
    prova): alla ripresa il teacher non si ripaga. Budget: il teacher si
    ferma a teacher_budget_eur (o prima, al budget della pipeline); si
    addestra comunque sugli esempi fatti. I giri di integrazione saltano i
    tipi per cui l'ultimo giro non ha dato nessun esempio valido: il teacher
    non riesce a produrli e insistere costa senza risultato.
"""
import hashlib
import json
import math
import random
from pathlib import Path

from lib.backends.errors import RunRejected
from lib.models import JobErrorCode, MetricType, ThresholdStatus
from lib.runners.context import RunContext
from lib.runners.sft_data import MIN_EXAMPLES, SftDataset
from lib.runners.tool_prompt import functions
from lib.runners.tool_scenarios import (
    Trajectory,
    check_trajectory,
    generate_requests,
    judge_trajectory,
    plan_counts,
    reclassify,
    run_scenario,
)
from lib.task_profile import profile_prompt
from lib.teacher import teacher_budget_eur, teacher_client_from_spec
from lib.tools.sim.environment import Environment
from lib.tools.sim.sql import SqlDatabase, empty_tables, fill_with_teacher, invent_schema, prepare_database

DEFAULT_PER_TOOL = 30
DEFAULT_THRESHOLD = 0.7
DEFAULT_TEACHER_BUDGET_EUR = 2.5
EVAL_SHARE = 0.15
SEARCH_LIMIT_CHARS = 1200
SCENARIOS_FILE = "scenari.jsonl"
EXAMPLES_FILE = "esempi.jsonl"
REVIEW_FILE = "da_rivedere.jsonl"
GENERATION_END = 70
REHEARSAL_FILE = "ripasso-documenti.jsonl"
REHEARSAL_SHARE = 0.35
TOP_UP_ROUNDS = 2
TOP_UP_FACTOR = 1.5
HINT_ROWS = 3
HINT_TITLES = 40


def run(ctx: RunContext) -> None:
    from lib.runners.sft_finetune import ensure_training_device, sft_metrics, train_sft

    spec, config = ctx.spec, ctx.spec.config
    tools = spec.tools or []
    if not tools:
        raise RunRejected(JobErrorCode.missing_training_data,
                          "La pipeline non ha strumenti: sceglili nella pagina della pipeline prima della fase Tool use.")
    if spec.teacher is None:
        raise RunRejected(JobErrorCode.missing_training_data, "La fase Tool use richiede il teacher della pipeline.")
    ensure_training_device()
    teacher = teacher_client_from_spec(spec.teacher)
    budget = phase_budget(teacher_budget_eur(spec.teacher), config)
    context = profile_prompt(spec.task_profile)

    ctx.report_progress(2, "preparazione degli strumenti simulati")
    databases = prepare_databases(teacher, tools, ctx.run_dir / "database", context)
    tools = with_schemas(tools, databases)
    search, titles = _search(spec.input_index)
    hints = data_hints(databases, titles)
    # Prima degli scenari: costa poco al teacher e non deve restare senza budget.
    ctx.report_progress(4, "casi del corpus da ripassare")
    rehearsal = rehearsal_cases(ctx, teacher, budget)

    per_tool = int(config.get("test_prompts_per_tool", DEFAULT_PER_TOOL))
    seed = int(hashlib.sha256(spec.pipeline_id.encode()).hexdigest()[:8], 16)
    targets = plan_counts(tools, per_tool * len(tools), seed)
    print(f"Strumenti: {', '.join(t['name'] for t in tools)}; esempi da ottenere per tipo: {targets}", flush=True)
    threshold = float(config.get("review_confidence_threshold", DEFAULT_THRESHOLD))
    # Bilanciamento: i tipi che restano sotto la quota di esempi accettati
    # (es. conferma prima di scrivere) ricevono nuove richieste, per al più
    # TOP_UP_ROUNDS giri; senza, l'addestramento impara soprattutto ad agire.
    requests, before = dict(targets), {t: 0 for t in targets}
    for round_number in range(TOP_UP_ROUNDS + 1):
        scenarios = _scenarios(ctx, teacher, tools, requests, context, budget, hints)
        accepted, review, rejected = _examples(ctx, teacher, tools, scenarios, databases, search, context, threshold,
                                               budget)
        have = {t: sum(r["type"] == t for r in accepted) for t in targets}
        missing = {t: targets[t] - have[t] for t in targets if have[t] < targets[t]}
        if _exhausted(teacher, budget):
            break
        # Al primo giro ogni tipo ha la sua occasione; dopo, solo chi è cresciuto.
        unproductive = {t for t in missing if round_number > 0 and have[t] == before[t]}
        missing = {t: n for t, n in missing.items() if t not in unproductive}
        if unproductive:
            print(f"Nessun esempio valido in più per {sorted(unproductive)}: niente altri giri per questi tipi", flush=True)
        if not missing or round_number == TOP_UP_ROUNDS:
            break
        made = {t: sum(s["tipo"] == t for s in scenarios) for t in targets}
        requests = {t: made[t] + math.ceil(n * TOP_UP_FACTOR) for t, n in missing.items()}
        before = have
        print(f"Giro {round_number + 2}: altre richieste per i tipi sotto quota {missing}", flush=True)
    cost = teacher.usage.cost_eur(teacher.option)
    print(f"Esempi: {len(accepted)} accettati, {len(review)} da rivedere (sotto {threshold}), {len(rejected)} scartati "
          f"dai controlli; teacher {teacher.usage.requests} richieste, circa {cost:.2f} €", flush=True)
    if len(accepted) < MIN_EXAMPLES:
        raise RunRejected(JobErrorCode.missing_training_data,
                          f"Solo {len(accepted)} esempi validi di uso degli strumenti: ne servono almeno {MIN_EXAMPLES}.")

    train, held_out = _split(accepted)
    rehearsal = capped_rehearsal(rehearsal, len(accepted))
    print(f"Ripasso: {len(rehearsal)} casi del corpus nel formato del RAG, insieme a {len(train)} esempi con strumenti",
          flush=True)
    dataset = SftDataset(train=[r["messages"] for r in train] + rehearsal,
                         eval=[r["messages"] for r in held_out] or [train[0]["messages"]])
    result = train_sft(ctx, dataset, {**config, "hyperparameters": config.get("hyperparameters", "auto")},
                       progress_start=GENERATION_END, progress_end=99, tools=functions(tools))
    by_type: dict[str, int] = {}
    for record in accepted:
        by_type[record["type"]] = by_type.get(record["type"], 0) + 1
    share = len(accepted) / max(1, len(accepted) + len(review) + len(rejected))
    ctx.set_outputs(
        metrics=[
            {"type": MetricType.synthetic_pairs.value, "value": f"{len(accepted)} esempi con strumenti ({share:.0%} dei generati)",
             "thresholdStatus": (ThresholdStatus.above if share >= 0.6 else ThresholdStatus.at_limit).value},
            {"type": MetricType.teacher_cost.value, "value": f"{cost:.2f} €", "thresholdStatus": ThresholdStatus.above.value},
            *sft_metrics(result.start_loss, result.final_loss),
        ],
        # Gli strumenti come li ha visti il modello (con lo schema dei database di prova).
        model={**result.model, "toolVersions": {t["name"]: t.get("version") for t in tools},
               "toolFunctions": functions(tools)},
        cost=cost,
        report={"examples": len(accepted), "review": len(review), "rejected": len(rejected), "byType": by_type,
                "rehearsal": len(rehearsal), "tools": [t["name"] for t in tools]},
    )


def rehearsal_cases(ctx: RunContext, teacher, budget: float | None) -> list[list[dict]]:
    """I casi del corpus nel formato del RAG, con le risposte complete del
    teacher, come nel Fine-tuning (lib.runners.sft_finetune.add_case_context)."""
    from lib.corpus_storage import get_corpus_storage
    from lib.runners.sft_data import load_conversations, training_files
    from lib.runners.sft_finetune import add_case_context

    corpus_files = training_files(get_corpus_storage().local_files(ctx.spec.pipeline_id))
    if not corpus_files:
        return []
    path = add_case_context(ctx, corpus_files, ctx.run_dir / REHEARSAL_FILE, teacher, budget)
    return load_conversations([path])[0] if path is not None else []


def capped_rehearsal(cases: list[list[dict]], tool_examples: int) -> list[list[dict]]:
    """Al più REHEARSAL_SHARE degli esempi di addestramento: il ripasso non
    deve prevalere sugli strumenti, che sono lo scopo della fase."""
    limit = int(tool_examples * REHEARSAL_SHARE / (1 - REHEARSAL_SHARE))
    if len(cases) <= limit:
        return cases
    cases = list(cases)
    random.Random(17).shuffle(cases)
    return cases[:limit]


def prepare_databases(teacher, tools: list[dict], folder: Path, context: str) -> dict[str, SqlDatabase]:
    """Un database di prova per ogni strumento query_sql (riusato se c'è già)."""
    databases = {}
    for tool in tools:
        executor = tool.get("executor") or {}
        if executor.get("catalogId") != "query_sql":
            continue
        config = executor.get("config") or {}
        path = folder / f"{tool['name']}.sqlite"
        if not path.exists():
            sample = Path(tool["samplePath"]) if tool.get("samplePath") else None
            schema = None if sample else invent_schema(teacher, config["allowed_tables"], config.get("dialect", "sql"), context)
            prepare_database(sample, schema, path)
            if empty_tables(path):
                rows = fill_with_teacher(path, teacher, context)
                print(f"Database di prova per {tool['name']}: {rows} righe generate dal teacher", flush=True)
        databases[tool["name"]] = SqlDatabase(path, config["allowed_tables"], int(config.get("max_rows", 100)),
                                              config.get("dialect", "postgresql"))
    return databases


def with_schemas(tools: list[dict], databases: dict[str, SqlDatabase]) -> list[dict]:
    """La descrizione di ogni query_sql riporta tabelle e colonne, come in
    esercizio dal database vero: il modello impara a leggerle invece di
    indovinarle."""
    return [{**t, "description": f"{t['description']} Schema: {databases[t['name']].schema()}."}
            if t["name"] in databases else t for t in tools]


def data_hints(databases: dict[str, SqlDatabase], titles: list[str]) -> str:
    """Dati veri per le richieste: alcune righe di ogni tabella e i titoli
    delle sezioni dei documenti."""
    lines = []
    for name, database in databases.items():
        for table in sorted(database.allowed):
            try:
                rows = database.query(f'SELECT * FROM "{table}" LIMIT {HINT_ROWS}')
            except Exception:  # noqa: BLE001 - un indizio in meno, non un errore
                continue
            lines.append(f"{name}, tabella {table}: colonne {rows['colonne']}; righe {rows['righe']}")
    if titles:
        lines.append("Sezioni dei documenti: " + "; ".join(titles[:HINT_TITLES]))
    return "\n".join(lines)


def _search(input_index: dict | None):
    """(funzione di ricerca per cerca_documenti, titoli delle sezioni)."""
    if not input_index or not input_index.get("path"):
        return None, []
    from lib.runners.rag_index import Retriever, VectorIndex

    retriever = Retriever(VectorIndex.load(Path(input_index["path"])))

    def search(query: str, limit: int) -> list[dict]:
        chunks = retriever.index.chunks
        return [{"documento": chunks[i].source, "sezione": chunks[i].section, "testo": chunks[i].text[:SEARCH_LIMIT_CHARS]}
                for i, _ in retriever.retrieve(query, limit)]

    titles = list(dict.fromkeys(c.section for c in retriever.index.chunks if c.section))
    return search, titles


def _scenarios(ctx: RunContext, teacher, tools, counts: dict[str, int], context: str, budget, hints: str = "") -> list[dict]:
    path = ctx.run_dir / SCENARIOS_FILE
    saved = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []
    with open(path, "a", encoding="utf-8") as file:
        for scenario_type, count in counts.items():
            have = [s for s in saved if s["tipo"] == scenario_type]
            if len(have) >= count or _exhausted(teacher, budget):
                continue
            ctx.report_progress(4, f"richieste di tipo {scenario_type}")
            new = generate_requests(teacher, tools, scenario_type, count - len(have), context,
                                    [s["richiesta"] for s in saved], hints)
            for scenario in new:
                file.write(json.dumps(scenario, ensure_ascii=False) + "\n")
            saved += new
    return saved


def _examples(ctx, teacher, tools, scenarios, databases, search, context, threshold, budget):
    path = ctx.run_dir / EXAMPLES_FILE
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                done[record["request"]] = record
    with open(path, "a", encoding="utf-8") as file:
        for number, scenario in enumerate(scenarios, start=1):
            if scenario["richiesta"] in done:
                continue
            if _exhausted(teacher, budget):
                print("Budget del teacher esaurito: si addestra sugli esempi già fatti", flush=True)
                break
            ctx.report_progress(6 + (GENERATION_END - 6) * number / len(scenarios), f"scenario {number}/{len(scenarios)}")
            env = Environment(tools, teacher=teacher, search=search, databases=databases, context=context,
                              forced_errors=1 if scenario["tipo"] == "errore_strumento" else 0, seed=number)
            trajectory: Trajectory = run_scenario(teacher, env, scenario, context)
            reclassify(trajectory, tools)
            trajectory.problems = check_trajectory(trajectory, tools)
            if not trajectory.problems:
                trajectory.score, trajectory.reason = judge_trajectory(teacher, trajectory, tools, context)
            record = trajectory.record()
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()
            done[scenario["richiesta"]] = record
    accepted, review, rejected = [], [], []
    for record in done.values():
        if record["problems"]:
            rejected.append(record)
        elif (record["score"] or 0) < threshold:
            review.append(record)
        else:
            accepted.append(record)
    with open(ctx.run_dir / REVIEW_FILE, "w", encoding="utf-8") as file:
        for record in review:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    return accepted, review, rejected


def _split(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """Verifica su richieste che l'addestramento non vede (hash stabile)."""
    def held_out(record: dict) -> bool:
        return hashlib.sha256(record["request"].encode()).digest()[0] / 256 < EVAL_SHARE

    train = [r for r in records if not held_out(r)]
    evaluation = [r for r in records if held_out(r)]
    if not evaluation and len(train) > 10:
        evaluation, train = train[-max(1, len(train) // 10):], train[: -max(1, len(train) // 10)]
    return train, evaluation


def phase_budget(pipeline_budget: float | None, config: dict) -> float | None:
    """La spesa massima del teacher per la fase: teacher_budget_eur, ma mai
    oltre il budget della pipeline."""
    own = config.get("teacher_budget_eur", DEFAULT_TEACHER_BUDGET_EUR)
    limits = [float(b) for b in (pipeline_budget, own) if b is not None]
    return min(limits) if limits else None


def _exhausted(teacher, budget) -> bool:
    return budget is not None and teacher.usage.cost_eur(teacher.option) >= budget
