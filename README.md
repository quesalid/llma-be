# llma-be — LLM Accademy, backend

LLM Accademy produce agenti AI piccoli e specializzati. Parte dai documenti di un'azienda e da un compito, addestra e misura un modello open source (lo "student") con l'aiuto di un modello grande (il "teacher"), e consegna un pacchetto pronto all'uso con un'API compatibile OpenAI.

Questo repository contiene:

- l'API FastAPI;
- il worker Celery;
- i runner che eseguono le fasi su GPU locale o su OVHcloud;
- il frontend compilato (`static/`, sorgenti in `../llma-fe`).

La documentazione completa per chi prende in carico il software è in [docs/documentazione-tecnica.md](docs/documentazione-tecnica.md) (anche in PDF). Copre finalità, architettura, modello dati, fasi, esecuzione dei job, strumenti, interfacce, configurazione e lavori aperti.

## Avvio in locale

Requisiti: Python 3.11 e Docker (per Redis). Una GPU serve solo per eseguire le fasi in locale; in modalità `simulated` non servono né GPU né cloud.

```
python -m venv .venv
.venv\Scripts\activate          (Windows; su Linux/macOS: source .venv/bin/activate)
pip install -e .[dev]           (sulla macchina con GPU anche torch CUDA e poi: pip install -e .[gpu])
```

1. Crea `.env` con almeno `JWT_SECRET` e `TEACHER_API_KEY_ENCRYPTION_KEY`. L'elenco completo delle variabili è nella sezione 9 della documentazione tecnica. Il file è escluso da git e non va mai condiviso.
2. Avvia Redis: `docker compose up -d`.
3. Crea gli utenti di prova con `python seed.py` (`admin@azienda.it` / `admin123`). Cambiali prima di qualsiasi uso reale.
4. Avvia l'API e il frontend su http://127.0.0.1:8000 con `uvicorn main:app --port 8000`.
5. Avvia il worker che esegue i job:

   ```
   celery -A lib.tasks worker --pool=solo -Q default,local,cloud
   ```

`LLMA_EXECUTION_MODE` (default `simulated`) decide se le fasi si simulano o girano davvero (`real`).

## Test

```
python -m pytest -q
```

I test non usano né rete né GPU. Quelli dei runner che richiedono torch si saltano se il gruppo `gpu` non è installato.

## Prove end-to-end

`scripts/e2e.py` esegue una catena di fasi su una pipeline in memoria, con lo stesso codice del worker. Il backend può essere OVHcloud (`--location cloud`), la GPU locale (`local`) o simulato (`simulated`, gratis, per provare lo script).

```
python scripts/e2e.py --corpus docs/corpus-esteso/corpus --profile docs/corpus-esteso/profilo.json --phases D,F,R,E --prefix est
python scripts/e2e.py --corpus docs/corpus-esteso/corpus --profile docs/corpus-esteso/profilo.json \
    --phases R,T,E --tools cerca_documenti,query_sql,email,calcolo --prefix tools
```

Sul cloud, con Qwen 7B, una prova costa da 3 a 6 € e richiede 2–3 ore. Le opzioni sono descritte in `python scripts/e2e.py --help`. Due corpus di prova, con profilo del compito e benchmark, sono in `docs/corpus-esteso` e `docs/corpus-tecnico`.

## Convenzioni

- Nomi nel codice in inglese; commenti e messaggi per l'utente in italiano.
- Ogni modifica arriva con i suoi test.
- Il frontend si modifica in `../llma-fe` e si ricompila con `npm run build`, che scrive in `static/`. I file compilati si committano qui.
- I segreti (chiavi del teacher, credenziali OVH, credenziali degli strumenti) stanno solo nelle variabili d'ambiente. Nel database e nei pacchetti finiscono solo cifrati o come nomi di variabili.
