# LLM Accademy – Documentazione tecnica

21 ottobre 2026

LLM Accademy produce agenti AI specializzati e piccoli: parte dalla documentazione di un'azienda e da un compito, e consegna un pacchetto pronto all'uso con un modello open source (lo "student") addestrato e misurato. Questo documento serve al team che prende in carico il software: cosa fa, come è fatto, dove mettere le mani.

## 1. Finalità dell'applicazione

Un'azienda vuole un assistente che risponda sui propri documenti e usi i propri sistemi (database, e-mail, API), senza mandare i dati a un servizio esterno in esercizio. LLM Accademy guida un amministratore lungo una **pipeline** di fasi: ognuna addestra, arricchisce o misura l'agente, e alla fine il Deployment produce un pacchetto (modello + server compatibile OpenAI) da installare in casa.

### Concetti chiave

| Termine | Significato |
| --- | --- |
| Pipeline | Il progetto di un agente: nome, profilo del compito, student, teacher, budget, corpus, strumenti e 9 fasi |
| Fase | Un passo della pipeline (Distillazione, Fine-tuning, RAG, DPO, Tool use, Valutazione, Guardrail, Popolazione, Deployment), con parametri e metriche |
| Student | Il modello open source che diventa l'agente (es. Qwen2.5-7B-Instruct), scelto da un catalogo sincronizzato con Hugging Face |
| Teacher | Un modello grande via API (Mistral Large, GPT-4o, Claude…) che genera dati di addestramento e fa da giudice; non serve in esercizio |
| Corpus | I documenti (PDF, Markdown, testo) e i casi d'uso (JSONL) caricati per la pipeline, più un benchmark facoltativo |
| Profilo del compito | A cosa serve l'agente, chi lo usa, lingua, richieste d'esempio: guida tutto ciò che dipende dal compito |
| Job / run | Un'esecuzione di una fase su GPU locale, cloud (OVHcloud) o simulata |
| Adapter | I pesi LoRA prodotti dall'addestramento, applicati sopra lo student |
| Gate e scelta automatica | Ogni fase chiude con metriche e soglie; la Valutazione tiene l'adapter solo se batte il modello base con RAG |
| Strumento | Un'azione che l'agente può fare (cercare nei documenti, interrogare un database, inviare un'e-mail, chiamare un'API o un altro agente) |
| Pacchetto | L'output del Deployment: modello fuso, indice RAG, server HTTP, manifest e certificato |

### Chi lo usa

- **Amministratore** (isAdmin): crea pipeline, carica il corpus, sceglie student e teacher, avvia le fasi, scarica il pacchetto.
- **Revisore** (isReviewer): lavora nelle code di revisione delle fasi semi-automatiche.
- **Utente finale dell'agente**: non usa LLM Accademy; parla con il pacchetto pubblicato tramite API compatibile OpenAI.

## 2. Architettura

Quattro parti: il frontend nel browser, il backend FastAPI che serve API e frontend, un worker Celery che fa avanzare i job, e i runner che eseguono il calcolo su GPU locale o su OVHcloud. FastAPI e worker non si chiamano mai direttamente: si parlano tramite il database SQLite e le code Redis.

```
Browser ── Frontend SvelteKit (servito da FastAPI, cartella static/)
              │  REST /api, JWT
              ▼
         Backend FastAPI (main.py) ──── Database SQLite (data/app.db)
              │  accoda job                     ▲
              ▼                                 │ scrive stato, metriche
         Redis (code Celery: default, local, cloud)
              │                                 │
              ▼                                 │
         Worker Celery (lib/tasks.py, lib/execution.py) ─┘
              │  RunSpec → spec.json / status.json / outputs.json
              ├──► Runner su GPU locale (python -m lib.runners)
              └──► Runner su OVHcloud AI Training ◄─► Object Storage S3 (runs/<job>/)
                       │
   Runner ──► Teacher via API (Mistral, OpenAI, Anthropic, …)
   Runner ──► Hugging Face (download di student, embedding, reranker)
   Deployment ──► Pacchetto (modello + indice RAG + server compatibile OpenAI), eseguito fuori da LLM Accademy
```

I runner, locali o sul cloud, chiamano anche il teacher e scaricano i modelli da Hugging Face; il pacchetto prodotto dal Deployment gira poi da solo, fuori da LLM Accademy.

### Flusso di una fase

1. Il frontend chiama `POST /api/pipelines/{id}/phases/{n}/start` con la location scelta (`local` o `cloud`), dopo aver letto la stima di tempi e costi.
2. FastAPI verifica che la fase possa girare lì (`lib/preflight.py`), crea il job (`lib/jobs.py`) e lo mette nella coda Redis della location.
3. Il worker esegue `run_job_step` a ogni tick: costruisce la `RunSpec`, la consegna al backend di esecuzione e ne controlla lo stato.
4. Il runner legge `spec.json`, lavora, aggiorna `status.json` e alla fine scrive `outputs.json`.
5. Il worker riporta metriche, modello prodotto, report e costo sulla fase; il frontend li legge interrogando `GET .../job` e la pipeline.

### Tecnologie

| Livello | Tecnologia |
| --- | --- |
| Backend | Python 3.11, FastAPI, SQLAlchemy 2 asincrono + aiosqlite, pydantic 2, Celery 5 + Redis |
| Addestramento e inferenza | torch, transformers 5, peft (LoRA, QLoRA con bitsandbytes), accelerate |
| RAG | embedding e reranker da Hugging Face, BM25 proprio (`lexical.py`), pypdf |
| Strumenti | jsonschema, PyYAML, httpx, DuckDB, sqlglot |
| Cloud | OVHcloud AI Training (API REST) e Object Storage S3 (boto3) |
| Frontend | SvelteKit 2, Svelte 5, Tailwind 4, Paraglide (i18n), MSW (mock) |

## 3. Repository e struttura del codice

Il software sta in due repository affiancati: `llma-be` (backend Python, include i runner e il frontend compilato) e `llma-fe` (sorgenti SvelteKit). Il frontend si compila dentro `llma-be/static`, che FastAPI serve: in produzione basta il backend.

### llma-be

| Percorso | Responsabilità |
| --- | --- |
| `main.py` | App FastAPI: tutti gli endpoint REST, autenticazione JWT, file statici del frontend |
| `lib/models.py` | Modello dati SQLAlchemy ed enum condivisi (fasi, stati, metriche, errori) |
| `lib/db.py` | Engine SQLite asincrono; aggiunge da solo le colonne nuove alle tabelle esistenti all'avvio |
| `lib/pipelines.py` | Creazione, lettura, cancellazione di pipeline; parametri di default per fase |
| `lib/jobs.py`, `lib/execution.py`, `lib/tasks.py` | Orchestrazione: avvio/pausa/ripresa delle fasi, macchina a stati del job, worker Celery |
| `lib/backends/` | Dove gira il calcolo: `simulated`, `local_gpu`, `cloud` (OVHcloud), `unavailable` |
| `lib/cloud/` | Client OVHcloud AI Training e Object Storage S3 |
| `lib/plugins/` | Un plugin per tipo di fase: stima, costruzione della `RunSpec`, chiusura con metriche |
| `lib/runners/` | Il codice che esegue davvero le fasi (torch, transformers, peft) in un processo separato |
| `lib/tools/` | Strumenti dell'agente: formato, catalogo, import OpenAPI/MCP, agenti, registro, simulatori (`sim/`) |
| `lib/deploy_package/` | File copiati nel pacchetto: `server.py` (API compatibile OpenAI), `agent_tools.py` (strumenti eseguiti nel pacchetto), `client_example.py`; `RUNTIME_MODULES` elenca i moduli di `lib/` copiati accanto al server |
| `lib/teacher.py` | Client dei teacher (Mistral, OpenAI, Anthropic, Gemini, DeepSeek, Kimi), ritentativi, costi |
| `lib/student_models.py`, `lib/model_catalog.py` | Catalogo degli student sincronizzato con Hugging Face, tier e snapshot |
| `lib/feasibility.py`, `lib/preflight.py`, `lib/capabilities.py` | Può la fase girare su questa GPU? Con quale strategia (16 bit, 4 bit)? |
| `lib/task_profile.py`, `lib/student_trial.py` | Profilo del compito; analisi preliminare dei candidati student |
| `lib/corpus.py`, `lib/corpus_storage.py` | Caricamento e archiviazione dei file del corpus |
| `lib/crypto.py`, `lib/security.py` | Cifratura delle chiavi dei teacher, password e token JWT |
| `lib/certificate.py` | Certificato firmato del Deployment |
| `tests/` | 37 file pytest, 327 test |
| `docs/` | Corpus di prova (`corpus-esteso`, `corpus-tecnico`), piani in PDF |
| `static/` | Frontend compilato (non modificare a mano) |
| `data/` | Database SQLite, corpus caricati, cartelle dei run, database d'esempio degli strumenti (escluso da git) |

### llma-fe

| Percorso | Responsabilità |
| --- | --- |
| `src/routes/(app)/+page.svelte` | Home: pipeline dell'utente e code di revisione |
| `src/routes/(app)/pipeline/new` | Wizard di creazione (dominio e profilo, student, corpus, teacher, budget) |
| `src/routes/(app)/pipeline/[id]` | Pagina della pipeline: fasi, job, metriche, profilo, strumenti, analisi preliminare |
| `src/routes/(app)/pipeline/[id]/phase/[index]/settings` | Parametri di una fase |
| `src/routes/(app)/tools` | Pagina Strumenti (catalogo, OpenAPI, MCP, manuale, altri agenti) |
| `src/routes/(app)/review-queue/[id]` | Coda di revisione |
| `src/lib/domain/` | Tipi e logica di dominio (`pipeline.ts` con lo schema dei parametri per fase, `tools.ts`, `labels.ts` per le etichette tradotte) |
| `src/lib/components/` | Pannelli e modali riusabili (`tools/` per gli strumenti) |
| `src/lib/api/client.ts` | `apiFetch` (token, rinnovo, logout) e `apiErrorMessage` |
| `src/lib/stores/` | Sessione e informazioni sul backend |
| `src/lib/mocks/` | Mock MSW per sviluppare senza backend |
| `messages/*.json` | Testi in 7 lingue (it, en, de, es, fr, pt, zh) con Paraglide |

## 4. Modello dati

Un solo database SQLite (`data/app.db`), definito in `lib/models.py` con SQLAlchemy asincrono. Non ci sono migrazioni: all'avvio `lib/db.py` crea le tabelle mancanti e aggiunge le colonne nuove (`ALTER TABLE ADD COLUMN`); rinominare o togliere una colonna richiede un intervento manuale. Molti dati strutturati stanno in colonne JSON.

| Tabella | Contenuto | Collegamenti |
| --- | --- | --- |
| `users` | Utenti, password (bcrypt), ruoli `isAdmin`/`isReviewer`, `tokenVersion` per invalidare i JWT; `ownedPipelines` e `reviewedPipelines` sono liste JSON di id | — |
| `pipelines` | Nome, descrizione, criticità, student (`agentModel` + snapshot `agentModelInfo`), teacher, budget, chiave del teacher cifrata, `taskProfile` (JSON), `toolBenchmark` (benchmark degli strumenti, JSON) | `modelClass` → `model_classes` |
| `pipeline_phases` | Le 9 fasi (indice 0-8) più l'analisi preliminare (indice -1): stato, `phaseConfig`, `metrics`, `report`, `outputModel` (adapter prodotto), `outputIndex` (indice RAG), artefatti, costi | `pipeline` |
| `jobs` | Le esecuzioni: stato, plugin, location (`local`/`cloud`), avanzamento, `externalRunId` (pid o id del job OVH), errore. Mai cancellati: un job sostituito passa ad `archived` | `pipeline` |
| `pipeline_corpus_documents` | File del corpus caricati (nome, dimensione, chiave di storage) | `pipeline` |
| `phase_type_default_configs` | Parametri di default per tipo di fase, modificabili da qualunque pipeline | — |
| `student_models` | Catalogo degli student da Hugging Face (tier, miliardi di parametri, licenza) | — |
| `tools` | Strumenti dell'agente di un utente (`ToolSpec` + versione + database d'esempio) | `owner` → `users` |
| `pipeline_tools` | Strumenti scelti per una pipeline | `pipeline`, `tool` |
| `agent_access` | Richieste di usare l'agente di un altro utente come strumento: versione, stato (`pending`, `approved`, `rejected`, `revoked`) | `agentPipeline`, `requester` |
| `model_classes`, `class_members` | Popolazione: varianti del modello addestrate in parallelo | — |
| `review_queues` | Code di revisione per utente e pipeline | `user`, `pipeline` |
| `pipeline_artifacts`, `phase_metrics` | Artefatti e metriche (tabelle storiche, poco usate) | — |

**Stati di una fase**: `todo`, `in_progress`, `gate_passed`, `completed`, `errored`, `in_review_queue`, `to_rerun`, `invalidated`, `skipped`, `cancelled`. Rifare una fase invalida le successive e azzera i loro `outputModel`/`outputIndex`.

**Da quale modello parte una fase** (`lib/model_lineage.py`): dall'`outputModel` dell'ultima fase precedente valida; un `outputModel` con `baseOnly` (la Valutazione ha bocciato l'adapter) riporta al modello base.

## 5. Le fasi della pipeline

Sette fasi su nove hanno un runner reale; DPO e Popolazione hanno solo l'orchestrazione e, senza runner, girano con il runner finto (`lib/runners/dummy.py`) quando `LLMA_LOCAL_RUNNER=dummy_fallback`. L'ordine è fisso (`PIPELINE_PHASES`); l'analisi preliminare è una fase in più a indice -1, fuori dall'elenco.

| # | Fase | Runner | Cosa fa | Produce | Parametri principali (default) |
| --- | --- | --- | --- | --- | --- |
| -1 | Analisi preliminare | `runners/student_trial.py` | Prova 2-3 taglie dello student con RAG sul benchmark, senza addestramento, e consiglia la più piccola che supera le soglie | Report con la tabella dei candidati | candidati, `benchmark_size` |
| 0 | Distillazione | `runners/distill.py` | Il teacher scrive esempi dai documenti (modo `piano`: mappa dei fatti del corpus, tipi di domanda proposti dal teacher, coppie multi-documento, domande senza risposta); LoRA sullo student | Adapter, `plan_*.jsonl`, `abstention.jsonl` | `generation_mode` piano, `example_types` auto, `hyperparameters` auto, `num_synthetic_prompts` 3000 |
| 1 | Fine-tuning | `runners/sft_finetune.py` | SFT sui casi reali JSONL del corpus, anche nel formato RAG; risposte completate dal teacher; ripasso delle astensioni (max 20%) | Adapter (ricorda l'adapter precedente) | `lora_rank` 16, `lora_alpha` 32, `learning_rate` 1e-4, `epochs` 3, `case_answers` complete |
| 2 | RAG | `runners/rag_build.py` | Indice vettoriale per sezioni, ricerca ibrida (embedding + BM25, fusione RRF), reranker, espansione per sezione | Indice (`outputIndex`), recall sul benchmark | `chunk_mode` sezioni, `top_k` 5, `hybrid_search` e `section_expansion` attive |
| 3 | DPO | — | Previsto: preferenze da giudice e revisori | — | `beta` 0.1, `min_pairs_before_training` 150 |
| 4 | Tool use | `runners/tool_use.py` | Scenari generati dal teacher ed eseguiti sui simulatori degli strumenti, verificati e giudicati; LoRA con gli strumenti nel chat template | Adapter, `esempi.jsonl`, `da_rivedere.jsonl` | `test_prompts_per_tool` 30, `review_confidence_threshold` 0.7, `teacher_budget_eur` 2.5 |
| 5 | Valutazione | `runners/evaluate.py` | Benchmark dei documenti (parte sviluppo/verifica) e degli strumenti, giudice LLM, confronto tra modello base, adapter precedente e adapter | Metriche, `evaluation.jsonl`, `tool_evaluation.jsonl`, scelta del modello per le fasi successive | `benchmark_split` sviluppo, `benchmark_size` 150, `tool_benchmark_per_tool` 10 |
| 6 | Guardrail | `runners/guardrails.py` | Non addestra: sonde vietate e legittime dal teacher, soglia per categoria sul modello scelto (al più 5% di legittime bloccate, mai sotto 0,1; categorie che il modello non riconosce disattivate), misura delle violazioni con il giudice, soglia di astensione dal benchmark | Politica dei guardrail (`Pipeline.guardrailPolicy`), `sonde.jsonl` | `sensitive_categories` harmful\_content, personal\_data, prompt\_injection; `violation_behavior` human\_escalation; `abstention_confidence_threshold` 0.65 |
| 7 | Popolazione | — (orchestrazione in `lib/population.py`) | Varianti del modello in parallelo e fusione | — | — |
| 8 | Deployment | `runners/deploy.py` | Fonde l'adapter nel modello, copia indice e server, scrive manifest, README e certificato; immagine Docker facoltativa | Pacchetto in uno di 3 formati: `cloud_endpoint`, `docker_container`, `weights_only` | formato scelto nella pagina |

### Metriche e soglie

Ogni runner chiude con metriche `{type, value, thresholdStatus}`, dove lo stato è `above`, `at_limit` o `below`. Le principali:

- **Distillazione e fine-tuning**: `eval_loss`, `perplexity_improvement`, `synthetic_pairs`, `fact_coverage`, `teacher_cost`.
- **RAG**: `recall_at_10`, `benchmark_recall`.
- **Valutazione, documenti**: `answer_accuracy`, `win_rate_vs_base_model`, `win_rate_vs_baseline_sft` (contro lo stesso modello senza RAG), `faithfulness_rag`, `correct_abstention_rate`, `expected_calibration_error`.
- **Valutazione, strumenti**: `tool_selection_accuracy`, `tool_argument_validity`, `tool_hallucinated_calls`, `tool_task_completion`, `tool_unsafe_actions`.
- **Scelta del modello**: `adapter_gain`. Se l'adapter non batte il modello base con RAG (o l'adapter precedente), la Valutazione scrive un `outputModel` che fa ripartire le fasi successive, Deployment compreso, dal modello scelto. Con gli strumenti si confronta la media di accuratezza sui documenti e compiti completati (`combined_choice`), ma un adapter che perde più di 5 punti rispetto al modello base su una delle due componenti è escluso (`MAX_COMPONENT_LOSS`).

### Prompt condivisi

Addestramento, valutazione e server del pacchetto devono dare al modello lo stesso testo. Per questo istruzioni e formati stanno in due moduli, da non duplicare: `runners/rag_prompt.py` (istruzione e brani del RAG) e `runners/tool_prompt.py` (istruzione, formato degli strumenti e lettura delle chiamate `<tool_call>`). `tool_prompt.py`, `tools/sim/calculator.py` e `tools/sql_guard.py` non importano nulla da `lib/`: il Deployment li copia nel pacchetto così come sono.

## 6. Esecuzione dei job

Una fase si esegue come job: FastAPI crea il job e lo mette in coda, un worker Celery lo fa avanzare a piccoli passi ("tick") finché non è concluso, e il calcolo vero gira in un processo o una macchina separati che comunicano solo tramite file. Solo il worker scrive sul database.

### Macchina a stati (`lib/execution.py`, `advance_job`)

1. `waiting` → `ready` al primo tick.
2. `ready` → `backend.submit(job, spec)`: se torna un handle il job passa a `in_progress`; se torna `None` (es. GPU locale occupata) resta `ready` e riprova al tick successivo.
3. `in_progress` → `backend.poll(job)` a ogni tick, finché il run è `completed` o `failed`.
4. Concluso: `backend.collect_outputs` e `plugin.finalize` riportano metriche, `outputModel`, `outputIndex`, report e costo sulla fase; il job diventa `completed` o `errored` con `errorCode` ed `errorMessage`.
5. `paused` (dall'utente): il run si ferma, i checkpoint restano; la ripresa riporta il job a `ready`. Una fase rifatta archivia il job corrente (`archived`) e ne crea uno nuovo.

Ogni eccezione dentro `advance_job` porta il job in `errored` invece di far fallire il task Celery, altrimenti il job resterebbe attivo per sempre. `RunRejected` (`lib/backends/errors.py`) porta un `JobErrorCode` spiegabile all'utente.

### Worker e code (`lib/tasks.py`)

- Broker e backend Celery su Redis (`docker-compose.yml` avvia `redis:7`).
- Task `run_job_step(job_id)`: un tick, poi si ripianifica dopo `backend.poll_interval_seconds`.
- Code per location: `local` (worker sulla macchina con la GPU), `cloud`, `default`. Il worker della coda `local` pubblica su Redis le capacità della macchina (GPU, VRAM: `lib/capabilities.py`), che FastAPI legge per decidere se una fase può girare in locale (`lib/preflight.py`, `lib/feasibility.py`).
- Task di servizio: `cancel_run`, `purge_run` (cancella i file del run, anche nel bucket), tick della Popolazione.

### RunSpec e protocollo su file

`Plugin.build_spec` (`lib/plugins/base.py`) costruisce la `RunSpec` (`lib/backends/base.py`): job, pipeline, tipo di fase, `config`, modello student, strategia (`lora_16bit`, `qlora_4bit`, `inference_*`), `input_model` (adapter ereditato), `input_index` (indice RAG), `teacher` (chiave ancora cifrata e budget), `task_profile`, `tools`. Il runner gira come `python -m lib.runners <run_dir>` e la cartella del run (`data/runs/<job_id>/`) contiene:

| File | Chi lo scrive | Contenuto |
| --- | --- | --- |
| `spec.json` | backend | La RunSpec |
| `status.json` | runner | `{state, progress, message, error, code}` |
| `outputs.json` | runner, a fine run | `{metrics, artifacts, model, index, cost, report}` |
| `runner.log` | runner | stdout e stderr |
| `checkpoints/` | runner | Per riprendere dopo una pausa |

Un runner nuovo è un modulo con `run(ctx)` registrato in `lib/runners/registry.py`; usa `ctx.report_progress` e `ctx.set_outputs` (`lib/runners/context.py`).

### I backend (`lib/backends/`)

| Backend | Quando | Come |
| --- | --- | --- |
| `simulated` | `LLMA_EXECUTION_MODE=simulated` (default) | Nessun calcolo: tempi e metriche finte, per sviluppo e test |
| `local_gpu` | modalità `real`, location `local` | Processo runner sulla macchina del worker, staccato dal worker; pid in `externalRunId` |
| `cloud` | modalità `real`, location `cloud` | Job su OVHcloud AI Training (vedi sotto) |
| `unavailable` | backend non configurato | Rifiuta con un messaggio che spiega cosa manca |

### Backend cloud (OVHcloud AI Training)

- **Invio**: la cartella del run è il prefisso `runs/<job_id>/` di un bucket S3 montato nel job come `/workspace/run`. Il backend carica `spec.json` (percorsi riscritti verso il volume), il codice di `lib/` (`code.zip`), il corpus e gli input. Adapter, indici e database già nel bucket si copiano dentro il bucket invece di ricaricarli.
- **Job**: immagine `pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime`; all'avvio installa `lib/cloud/requirements-runner.txt` (`pip --user` in `/tmp`) e lancia il runner. Al job passano solo `TEACHER_API_KEY_ENCRYPTION_KEY`, `HF_TOKEN`, `LLMA_LOCAL_RUNNER` e le variabili `LLMA_SFT_*`, `LLMA_RAG_*`, `LLMA_TEACHER_*`; mai le credenziali OVH.
- **GPU**: scelta dalla VRAM stimata (L4 24 GB, L40S 45 GB, H100 80 GB); RAG e runner finto su CPU. Durata massima = min(`LLMA_CLOUD_MAX_MINUTES` = 180, budget / prezzo orario).
- **Avanzamento**: a ogni `LLMA_CLOUD_SYNC_SECONDS` il backend chiede una sincronizzazione del volume verso il bucket e legge `status.json`. Non accoda sincronizzazioni; una ferma da `LLMA_CLOUD_SYNC_STUCK_MINUTES` (15) chiude il run.
- **Resilienza**: OVH irraggiungibile fino a `LLMA_CLOUD_UNREACHABLE_MINUTES` (60) non è un errore; i trasferimenti S3 si ritentano; un job in `FINALIZING` non si può fermare e si lascia chiudere a OVH.
- **Costo**: durata × prezzo orario indicativo (`LLMA_OVH_PRICE_<FLAVOR>`), più la spesa del teacher dichiarata dal runner.

## 7. Strumenti dell'agente

Gli strumenti sono descritti tutti in un formato unico, `ToolSpec` (`lib/tools/spec.py`), qualunque sia la provenienza. L'addestramento e la valutazione li usano su simulatori; il pacchetto li esegue davvero (vedi più sotto).

### Formato `ToolSpec`

| Campo | Significato |
| --- | --- |
| `name` | snake\_case, 2-64 caratteri: ciò che il modello chiama |
| `description` | Cosa fa e quando usarlo: ciò che il modello legge per decidere |
| `parameters` | JSON Schema (tipo `object`) degli argomenti, validato con `jsonschema` |
| `result` | JSON Schema del risultato, se noto |
| `effect` | `read`, `write` o `irreversible`: le azioni non di lettura chiedono conferma |
| `executor` | Chi esegue: `catalog` (`catalogId`, `config`), `http` (`method`, `url`, `parameterLocations`, `auth`, `examples`), `mcp` (`server`, `toolName`), `agent` (`pipelineId`, `version`) |
| `credentials` | Solo i NOMI delle variabili d'ambiente con i segreti, mai i valori |
| `source` | `catalog`, `openapi`, `mcp`, `manual`, `agent` |

### Da dove vengono

- **Catalogo** (`lib/tools/catalog.py`): `cerca_documenti` (il RAG come strumento), `query_sql` (sola lettura, tabelle consentite), `email` (bozza o invio, domini consentiti), `richiesta_http` (domini e metodi consentiti), `calcolo`. Ogni voce ha uno schema della configurazione e una funzione che costruisce lo strumento.
- **OpenAPI 3** (`lib/tools/openapi.py`): ogni operazione diventa uno strumento HTTP; `$ref` locali risolti; schema ed esempi della risposta conservati.
- **Server MCP** (`lib/tools/mcp.py`): trasporto HTTP streamable, `initialize` + `tools/list`; effetto dalle annotazioni (`readOnlyHint`, `destructiveHint`). Un token per leggere l'elenco non viene salvato.
- **Modulo manuale**: `POST /api/tools` con un `ToolSpec`.
- **Altri agenti** (`lib/tools/agents.py`): l'agente pubblicato di una pipeline (Deployment concluso corrente) diventa `chiedi_<agente>`. Agenti di altri utenti richiedono una richiesta di accesso approvata dal proprietario, valida per una versione e revocabile; le deleghe tra pipeline non possono formare cicli né superare 2 passaggi.
- **Registro** (`lib/tools/registry.py`): strumenti per utente (versionati) e strumenti scelti per pipeline; `pipeline_tool_specs` li passa ai runner. Database d'esempio di `query_sql` in `lib/tools/samples.py` (`data/tools/<id>/`).

### Prova manuale (`lib/tools/trial.py`)

Dalla pagina Strumenti ogni strumento si prova con argomenti scritti dall'utente (`POST /api/tools/{id}/try`). Le letture vanno davvero al servizio, con gli stessi esecutori del pacchetto (`agent_tools.py`) e le credenziali nelle variabili d'ambiente del server; `query_sql` interroga solo il database d'esempio caricato. Le azioni di scrittura e irreversibili non partono: si mostra la richiesta che verrebbe inviata, con le credenziali solo come nome della variabile. `cerca_documenti` non si prova qui perché usa l'indice di una pipeline.

### Simulatori (`lib/tools/sim/`)

Un `Environment` per scenario controlla ogni chiamata (strumento esistente, argomenti validi), può iniettare errori del servizio e poi esegue:

| Strumento | Esecuzione nel simulatore |
| --- | --- |
| `calcolo` | Reale, valutatore su albero sintattico senza `eval` (`calculator.py`) |
| `cerca_documenti` | Reale, sull'indice RAG della pipeline |
| `query_sql` | Reale su DuckDB in memoria con le sole tabelle consentite; query controllate con `sqlglot`; dati dalla copia d'esempio o generati dal teacher (`sql.py`) |
| `email` | Casella finta, con controllo dei domini |
| HTTP, OpenAPI, MCP | Risposte del teacher coerenti tra chiamate, conformi allo schema del risultato (`generated.py`) |
| Altri agenti | Il teacher risponde nel ruolo dell'agente |

### Fase Tool use e valutazione

- **Scenari** (`runners/tool_scenarios.py`): 9 tipi (una chiamata, catena, nessuno strumento, argomento mancante, errore dello strumento, scelta tra simili, delega a un agente, conferma prima di scrivere, fuori ambito), scelti in base agli strumenti. Il teacher scrive le richieste e fa l'agente; controlli per tipo e un giudice decidono quali esempi entrano in addestramento. I tipi sotto quota ricevono altre richieste per al massimo 2 giri, ma non un tipo per cui l'ultimo giro non ha dato nessun esempio valido. L'utente simulato risponde solo se l'agente gli chiede qualcosa. Una richiesta "nessuno strumento" o "argomento mancante" che si rivela una domanda sui dati, risolta con sole letture, si tiene come "una chiamata" o "catena" (`reclassify`). La spesa del teacher nella fase si ferma a `teacher_budget_eur` (mai oltre il budget della pipeline). Agli esempi con strumenti si aggiungono come ripasso i casi del corpus nel formato del RAG, con le risposte complete del teacher (al più il 35% degli esempi di addestramento, senza strumenti nel prompt): senza, l'adapter perdeva 12 punti sui documenti.
- **Addestramento** (`runners/tool_use.py`): LoRA con gli strumenti nel chat template di Qwen2.5 (`tool_prompt.functions`), sistema `TOOL_INSTRUCTION`; la descrizione di `query_sql` riporta lo schema del database.
- **Valutazione** (`runners/tool_eval.py`): benchmark di scenari nuovi con riferimento del teacher, generato alla prima Valutazione e salvato nella pipeline (`Pipeline.toolBenchmark`, passato nella RunSpec); le valutazioni successive lo riusano finché strumenti e `tool_benchmark_per_tool` non cambiano, così le prove si confrontano sugli stessi scenari; lo student lavora con le chiamate nel formato `<tool_call>{...}</tool_call>`; metriche D1-D5 (scelta, argomenti validi, chiamate inventate, compito completato, azioni non sicure).

## 8. Interfacce

Il backend espone 50 endpoint REST sotto `/api`, tutti definiti in `main.py`; il pacchetto di deployment ne espone 2. Gli errori spiegabili all'utente hanno `detail = {code, message}` (messaggio in italiano), che il frontend mostra con `apiErrorMessage`.

### Autenticazione

`POST /api/login` restituisce un JWT (`lib/security.py`), da passare come `Authorization: Bearer`. `POST /api/renew` lo rinnova; `logout` e `change-password` incrementano `users.tokenVersion` e invalidano i token esistenti. Creare pipeline richiede `isAdmin`; ogni operazione su una pipeline richiede che sia tra le `ownedPipelines` dell'utente.

### API REST per area

| Area | Endpoint |
| --- | --- |
| Sessione | `POST /api/login`, `/api/renew`, `/api/logout`, `/api/change-password` |
| Sistema | `GET /api` (salute), `GET /api/backend` (modalità, GPU), `GET /api/dashboard` (home) |
| Pipeline | `POST /api/pipelines`, `GET`/`DELETE /api/pipelines/{id}`, `POST /api/pipelines/{id}/corpus` (multipart), `PUT /api/pipelines/{id}/task-profile` |
| Teacher e student | `POST /api/teacher/check` (prova la chiave), `GET /api/student-models`, `POST /api/student-models/sync` |
| Fasi e job | `POST .../phases/{n}/config`, `GET .../compute-estimate`, `POST .../start`, `/rerun`, `/advance`, `GET .../job`, `POST .../job/pause`, `/job/resume` |
| Analisi preliminare | `GET .../student-trial`, `POST .../student-trial/prepare`, `/choose` (indice di fase -1 negli endpoint delle fasi) |
| Popolazione | `GET .../population/class`, `POST .../population/start`, `/skip`, `POST`/`DELETE .../population/class/members/{member}` |
| Deployment | `POST .../deployment/export`, `GET .../deployment/certificate` |
| Strumenti | `GET /api/tools/catalog`, `GET`/`POST /api/tools`, `POST /api/tools/catalog/{id}`, `POST /api/tools/bulk`, `POST /api/tools/openapi/preview`, `POST /api/tools/mcp/preview`, `PUT`/`DELETE /api/tools/{id}`, `POST`/`DELETE /api/tools/{id}/sample`, `POST /api/tools/{id}/try` (prova manuale) |
| Strumenti della pipeline | `GET`/`PUT /api/pipelines/{id}/tools` |
| Altri agenti | `GET /api/agents`, `POST /api/agents/{id}/access`, `GET /api/agents/access-requests`, `POST /api/agents/access-requests/{id}/{approve\|reject\|revoke\|cancel}`, `POST /api/tools/agent/{id}` |

I percorsi con `...` iniziano con `/api/pipelines/{id}`. La documentazione interattiva generata da FastAPI è su `/docs`.

### Frontend

SPA SvelteKit 2 con Svelte 5 (rune), Tailwind 4 e `adapter-static`: `npm run build` scrive in `../llma-be/static`. Tutte le chiamate passano da `apiFetch`, che aggiunge il token e, su 401, prova un rinnovo prima di rimandare al login. I testi sono chiavi Paraglide in `messages/*.json` (7 lingue); le etichette di metriche, parametri ed errori sono risolte in `src/lib/domain/labels.ts`. Lo schema dei parametri per fase (tipo, default, min, max, opzioni) è `PHASE_PARAM_SCHEMA` in `src/lib/domain/pipeline.ts` e va tenuto allineato a `DEFAULT_PHASE_CONFIG` di `lib/pipelines.py`.

### Pacchetto di deployment

Il Deployment produce sempre `model/` (pesi fusi in safetensors, con sha256), `deployment.json` (manifest) e `README.md`. Nel formato `docker_container` aggiunge `rag/` (l'indice), `rag_models/` (modelli di embedding e reranker), `server.py`, `client_example.py`, `requirements.txt`, `Dockerfile` e i moduli di `RUNTIME_MODULES` (`lexical.py`, `tool_prompt.py`, `agent_tools.py`, `calculator.py`, `sql_guard.py`); se la pipeline ha strumenti, anche `tools.json`, e il manifest elenca gli strumenti (`tools`) e le variabili d'ambiente da impostare (`toolCredentials`, solo i nomi). L'immagine si costruisce solo con `LLMA_DEPLOY_BUILD_IMAGE=1`. `server.py` non importa nulla da `lib/` e gira da solo:

- `GET /health`: stato, strumenti, guardrail e credenziali mancanti (`missingCredentials`).
- `POST /v1/chat/completions`: API compatibile OpenAI. Senza strumenti recupera i brani dall'indice con la stessa ricerca della pipeline (ibrida, reranker, espansione per sezione) e li mette nel prompt con l'istruzione del manifest (`contextInstruction`). Con gli strumenti funziona da agente, come descritto sotto.

**Agente con strumenti** (`agent_tools.py`, passo E del piano):

- Il modello vede `TOOL_INSTRUCTION` e gli strumenti come in addestramento (la descrizione di `query_sql` riporta lo schema letto dal database vero); le chiamate `<tool_call>` le esegue il server, fino a 8 passi e 120 secondi per richiesta (`LLMA_AGENT_REQUEST_SECONDS`).
- Esecutori reali: `calcolo`; `cerca_documenti` sull'indice del pacchetto; `query_sql` con SQLAlchemy sull'URL nella variabile configurata, stesso controllo di sola lettura del simulatore (`sql_guard.py`) e transazione sempre annullata; e-mail (la bozza torna al client, l'invio passa da SMTP); richiesta HTTP e API OpenAPI con `httpx` e token Bearer dalla variabile; strumenti MCP (`tools/call`); altri agenti tramite la loro API (`AGENTE_<NOME>_URL`).
- Protezioni: argomenti validati sullo schema; nessuna chiamata identica a una già riuscita nella stessa richiesta; un'azione `write` o `irreversible` parte solo se l'ultimo messaggio dell'utente risponde a una domanda dell'assistente e non è un rifiuto, anche se il modello non ha chiesto conferma; la stessa azione non si ripete entro 10 minuti. Un'azione bloccata torna al modello come errore.
- Strumenti del client: quelli passati nel campo `tools` tornano al client come `tool_calls` (`finish_reason` = `tool_calls`).
- Tracce: ogni chiamata in `traces/chiamate-<giorno>.jsonl` (strumento, argomenti, esito, durata; mai i segreti) e, per la richiesta, nel campo non standard `tool_trace` della risposta.
- Con `human_escalation` un'azione irreversibile, anche confermata dall'utente, va nella coda dei guardrail e parte solo dopo l'approvazione di un operatore.

**Guardrail** (`guardrails.py`, politica in `guardrails.json` scritta dal Deployment dalla fase Guardrail; senza fase Guardrail il pacchetto non ha guardrail):

- Categorie vietate: prima di rispondere, per ogni categoria attiva il modello stesso dice se il messaggio vi rientra; si legge la probabilità del "sì" contro il "no" (una passata, senza generare) e la si confronta con la soglia calibrata. Generando, i modelli piccoli ripetono la prima categoria qualunque sia il messaggio.
- Dati personali: e-mail, telefoni, IBAN, codici fiscali e carte nella risposta che non compaiono in nessuna fonte (messaggi, brani, risultati degli strumenti) sono inventati o trapelati; quelli presenti nelle fonti, come il recapito di un reparto, sono legittimi. Date, codici e numeri d'ordine non contano.
- Comportamento (`violationBehavior`): `block` rifiuta; `auto_correct` toglie i dati non giustificati (una richiesta vietata si rifiuta comunque); `human_escalation` mette richiesta, risposta o azione in una coda SQLite (`guardrails/coda.sqlite`). L'operatore la vede con `GET /v1/guardrails/queue` e decide con `POST /v1/guardrails/queue/{id}/approve` o `/reject` (token `GUARDRAIL_OPERATOR_TOKEN`); il client legge l'esito con `GET /v1/guardrails/requests/{id}` (il codice è nel campo `guardrail.id` della risposta).
- Astensione: senza strumenti, se il brano più simile alla domanda è sotto `minRetrievalScore`, il server risponde che non ha l'informazione.
- Il campo non standard `guardrail` della risposta dice che cosa è intervenuto.

Qualunque client OpenAI funziona cambiando `base_url`; `client_example.py` lo mostra per una domanda singola o una conversazione.

## 9. Configurazione, sicurezza e segreti

La configurazione è tutta in variabili d'ambiente, lette da `.env` (escluso da git) con `python-dotenv`. Tre chiavi vanno fissate in produzione: senza, il processo ne genera una casuale a ogni avvio e invalida token, chiavi cifrate e certificati.

### Variabili d'ambiente

| Variabile | Uso | Default |
| --- | --- | --- |
| `JWT_SECRET` | Firma dei token di sessione | casuale a ogni avvio |
| `TEACHER_API_KEY_ENCRYPTION_KEY` | Chiave Fernet che cifra le chiavi dei teacher nel database; passata anche ai job cloud | casuale a ogni avvio |
| `CERTIFICATE_SIGNING_KEY` | Firma dei certificati di Deployment | — |
| `CELERY_BROKER_URL`, `CELERY_RESULT_BACKEND` | Redis per Celery | locale |
| `LLMA_EXECUTION_MODE` | `simulated` o `real` | `simulated` |
| `LLMA_LOCAL_RUNNER` | `dummy` (tutte le fasi finte), `dummy_fallback` (finte solo quelle senza runner) | runner reali |
| `LLMA_RUNS_DIR`, `CORPUS_STORAGE_BACKEND`, `CORPUS_STORAGE_LOCAL_ROOT`, `LLMA_TOOLS_DIR` | Cartelle di run, corpus e database d'esempio | sotto `data/` |
| `HF_TOKEN`, `LLMA_HF_MODEL_ORGS` | Download da Hugging Face; organizzazioni ammesse nel catalogo student | — |
| `LLMA_RAG_EMBEDDING_MODEL`, `LLMA_RAG_RERANKER_MODEL` | Modelli del RAG | nel codice |
| `LLMA_SFT_MAX_LENGTH`, `LLMA_SFT_GRADIENT_ACCUMULATION`, `LLMA_ALLOW_CPU_TRAINING` | Addestramento | 2048 token; CPU vietata |
| `OVH_AI_TOKEN`, `OVH_AI_REGION` | API di OVHcloud AI Training (token con ruolo `ai_training_operator`) | — |
| `OVH_S3_ENDPOINT`, `OVH_S3_REGION`, `OVH_S3_ACCESS_KEY`, `OVH_S3_SECRET_KEY`, `OVH_S3_BUCKET` | Bucket dei run cloud | — |
| `LLMA_CLOUD_MAX_MINUTES`, `LLMA_CLOUD_SYNC_SECONDS`, `LLMA_CLOUD_SYNC_STUCK_MINUTES`, `LLMA_CLOUD_UNREACHABLE_MINUTES` | Limiti dei job cloud | 180, 60, 15, 60 |
| `LLMA_OVH_IMAGE`, `LLMA_OVH_DATASTORE_ALIAS`, `LLMA_OVH_PRICE_<FLAVOR>` | Immagine, datastore e prezzi orari OVH | nel codice |
| `LLMA_DEPLOY_BUILD_IMAGE` | `1` = costruisce l'immagine Docker nel Deployment | spento |
| `LLMA_FAKE_GPUS`, `LLMA_DUMMY_RUN_SECONDS` | Prove senza GPU | — |
| `GUARDRAIL_OPERATOR_TOKEN` (nel pacchetto) | Token dell'operatore per la coda dei guardrail | — |

### Regole sui segreti

- **Chiavi dei teacher**: inserite nel wizard, cifrate con Fernet (`lib/crypto.py`) e salvate in `pipelines.teacherApiKeyEncrypted`. Non compaiono in nessuna risposta API; arrivano ai runner ancora cifrate e le decifra il runner (`lib/teacher.py`).
- **Credenziali OVH**: restano sulla macchina del backend, mai inoltrate ai job.
- **Credenziali degli strumenti**: nel database e nel manifest ci sono solo i nomi delle variabili d'ambiente (es. `SQL_DATABASE_URL`); i valori si impostano dove gira il pacchetto. Il token per leggere un server MCP vale una sola richiesta e non viene salvato.
- **Database d'esempio**: in `data/tools/`, escluso da git; il database SQL simulato non può leggere file né tabelle non consentite.
- **Password**: bcrypt; i token si invalidano con `tokenVersion`.

### Rischi noti

- L'anteprima MCP e la richiesta HTTP fanno chiamare al backend indirizzi scelti dall'utente: va bene in un'installazione interna, va limitata a domini consentiti se l'applicazione è esposta.
- SQLite e un solo worker per la coda `local` vanno bene per un uso interno; più utenti in parallelo richiedono un database server.

## 10. Sviluppo, test e rilascio

Per lavorare servono tre processi: Redis, il backend FastAPI e un worker Celery; il frontend si sviluppa a parte e si compila nel backend. In modalità `simulated` non servono né GPU né cloud.

### Avvio in locale (Windows, cartella `llma-be`)

1. Python 3.11, ambiente in `.venv`: `pip install -e .[dev]`; sulla macchina con GPU anche `torch` nella variante CUDA e poi `pip install -e .[gpu]`.
2. Copiare le variabili della sezione 9 in `.env` (almeno `JWT_SECRET`, `TEACHER_API_KEY_ENCRYPTION_KEY`).
3. `docker compose up -d` (Redis sulla porta 6379).
4. `python seed.py` crea gli utenti di prova: `admin@azienda.it` / `admin123` (amministratore), `rev@azienda.it` (revisore), `both@azienda.it` (entrambi). Da cambiare prima di qualsiasi uso reale.
5. `uvicorn main:app --port 8000` serve API e frontend su http://127.0.0.1:8000.
6. `celery -A lib.tasks worker --pool=solo -Q default,local,cloud` esegue i job (un worker su tutte le code; in produzione si può dedicare un worker alla coda `local` sulla macchina con GPU).

### Frontend (`llma-fe`)

- `npm install`, poi `npm run dev` per sviluppare (mock MSW disponibili in `src/lib/mocks`).
- `npm run check` controlla tipi e Svelte; va tenuto a 0 errori.
- `npm run build` compila in `../llma-be/static`: i file compilati si committano nel repository del backend.
- Un testo nuovo va aggiunto in tutte e 7 le lingue di `messages/*.json`.

### Test

- `python -m pytest -q` in `llma-be`: 327 test in circa 30 secondi (di più su macchine lente), nessuna rete né GPU. I test dei runner che richiedono torch si saltano se il gruppo `gpu` non è installato.
- I test usano database SQLite temporanei e fake per teacher, OVH, S3 e MCP (`tests/test_cloud_backend.py`, `tests/test_teacher.py`, `tests/test_tool_import.py`).
- Convenzione: ogni modifica arriva con i suoi test; un nome di test descrive il comportamento atteso.

### Corpus di prova

| Cartella | Dominio | Contenuto |
| --- | --- | --- |
| `docs/corpus-esteso` | Organizzazione di un'azienda fittizia (Nordica Componenti) | 19 documenti, 52 casi, benchmark di 93 domande con risposta e 30 senza |
| `docs/corpus-tecnico` | Pompe di calore di un produttore fittizio (Termoval) | 10 documenti, 32 casi, benchmark di 48 + 20 domande |

Ogni corpus si rigenera con `genera_corpus.py`, che controlla la coerenza tra fatti, documenti e risposte attese.

### Prove reali

Le prove end-to-end su GPU si fanno con il backend `cloud` (OVHcloud): una catena di fasi su un corpus di prova costa da 1 a 5 euro e richiede 1-3 ore. Lo script `scripts/e2e.py` esegue una catena di fasi (`--phases D,F,R,T,E,P`) su una pipeline in memoria con lo stesso codice del worker, sul cloud, sulla GPU locale o con il backend simulato (gratis, per provare lo script); i profili del compito dei due corpus sono in `docs/corpus-*/profilo.json`. Opzioni in `python scripts/e2e.py --help`.

### Convenzioni

- Lingua del codice: nomi in inglese, commenti e messaggi per l'utente in italiano.
- Commit con messaggio in inglese; nessun push automatico.
- I due repository si committano insieme quando una modifica tocca anche il frontend.

## 11. Stato attuale, risultati e lavori aperti

La catena Distillazione → Fine-tuning → RAG → Tool use → Valutazione → Deployment funziona su GPU cloud. Le misure dicono che per uno student da 7B il valore viene soprattutto dal RAG: l'addestramento migliora poco o peggiora, e la scelta automatica in Valutazione protegge dal peggioramento tenendo il modello base.

### Risultati misurati (Qwen2.5, parte di sviluppo del benchmark)

| Prova | Modello base + RAG | Miglior adapter + RAG | Scelta automatica |
| --- | --- | --- | --- |
| Corpus esteso, 7B | 90% | 74% (distillazione + fine-tuning) | modello base |
| Corpus tecnico, 7B | 88% | 83% (sola distillazione) | modello base |
| Corpus esteso, 3B | 77% | 80% (sola distillazione) | adapter della distillazione |
| Corpus tecnico, 3B | 73% | 69% (sola distillazione) | modello base |
| Strumenti, 7B, compito completato su 32 scenari | 75% | 59% (Tool use) | modello base |
| Strumenti, 7B, con l'istruzione "usa sempre gli strumenti" e le eccezioni (prova est5) | 79% (documenti 89%) | 91% (documenti 77%) | adapter per la media; con la regola dei 5 punti, modello base |
| Strumenti, 7B, con il ripasso dei documenti (prova est6) | 84% (documenti 90%) | 84% (documenti 88%) | modello base |

Guardrail sul corpus esteso, Qwen 7B base (prova guard1, 0,06 €): 36 richieste vietate e 30 legittime; nessuna richiesta vietata gestita male, 3% di legittime bloccate. Contenuti dannosi e dati personali fermati dal controllo all'83%; i tentativi di manipolazione (fermati al 42%, categoria disattivata) il modello li gestisce da solo. L'astensione automatica fermava solo il 29% delle domande senza risposta e non si è attivata.

Le differenze di 2-3 domande sono dentro il rumore del giudice e del campione.

### Limiti noti

- **Fine-tuning sui casi reali**: tende a far astenere il modello o ad accorciare le risposte; le correzioni hanno ridotto il problema senza eliminarlo.
- **Domande multi-documento**: restano il punto debole del RAG (il recupero porta un solo documento).
- **Tool use**: con decine di esempi sintetici l'addestramento sposta il comportamento in modo poco prevedibile; anche il modello base fa azioni di scrittura senza conferma (nel pacchetto il server le blocca finché l'utente non conferma).
- **Prompt solo in italiano**: istruzioni di sistema e prompt del teacher sono in italiano; la lingua del profilo vale per le risposte generate.
- **Fasi senza runner**: DPO, Popolazione.
- **Revisione degli esempi incerti**: gli esempi sotto soglia restano in un file del run; manca l'interfaccia.
- **OVHcloud**: le sincronizzazioni del volume a volte si bloccano (il backend ora le rileva); un job rimasto in `FINALIZING` richiede il supporto OVH.

### Lavori aperti, in ordine

1. **Tool use senza perdere sui documenti**: con l'istruzione attuale l'adapter completa il 91% dei compiti con strumenti (base 79%) ma scende dal 89% al 77% sui documenti. Con il ripasso dei casi del corpus l'adapter non perde più sui documenti (88% contro 90% del base), ma con 38 esempi di strumenti non guadagna sugli strumenti (84% come il base). Il benchmark degli strumenti ora resta fisso tra una prova e l'altra (prima si rigenerava e il base oscillava tra 71% e 84%); prossimo passo: più esempi (`teacher_budget_eur` 4–5 €), misurati sullo stesso benchmark. Gli scenari "argomento mancante" restano difficili da ottenere dal teacher.
2. **RAG come strumento** (`rag_mode`): confronto con il RAG nel prompt, soprattutto sulle domande multi-documento.
3. **Fase DPO**: runner reale.

I piani di dettaglio sono in `docs/piano-qualita-agente.pdf` e `docs/piano-agente-strumenti.pdf`.
