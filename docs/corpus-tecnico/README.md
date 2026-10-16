# Corpus tecnico – Termoval S.r.l.

Secondo corpus di prova, su un dominio diverso dal corpus esteso
(organizzazione di un'azienda): la documentazione tecnica di un produttore
fittizio di pompe di calore, per un agente di supporto a installatori e centri
assistenza. Serve a verificare che le scelte della pipeline (tipi di domanda,
recupero, addestramento) non siano tarate su un solo corpus.

## Profilo del compito per la prova

| Campo | Valore |
|---|---|
| A cosa serve l'agente | Supporto tecnico sulle pompe di calore Idra: parametri, codici di errore, installazione, manutenzione, compatibilità di accessori e ricambi, aggiornamenti del firmware |
| Chi lo usa | Installatori e tecnici dei Centri Assistenza Autorizzati |
| Lingua delle risposte | Italiano |
| Richieste d'esempio | L'unità è in blocco con E05, cosa controllo? · Che bollitore abbino a un HP-9? · Come imposto la modalità notturna? |

## Contenuto di `corpus/`

Da caricare tutti nella pipeline.

| File | Tipo | Cosa contiene |
|---|---|---|
| `scheda-tecnica-idra.pdf` | PDF | i tre modelli HP-6, HP-9, HP-12 a confronto (potenza, COP, R290, alimentazione, peso, rumore, portata minima) |
| `manuale-installazione.pdf` | PDF | posizionamento e spazi, collegamenti idraulici ed elettrici, primo avvio |
| `manuale-parametri.md` | MD | parametri del controllo remoto CR-2, edizione per il firmware 2.3 |
| `codici-errore.pdf` | PDF | blocchi e avvisi, reset, codici con cause e rimedi (edizione 2.3) |
| `manutenzione-e-garanzia.md` | MD | manutenzione annuale, garanzia ed estensione sul compressore, assistenza |
| `note-rilascio-firmware-2-3.md` | MD | novità della 2.3, aggiornamento da chiavetta |
| `note-rilascio-firmware-2-4.md` | MD | valori cambiati (antilegionella, soglia E14, modalità silenziosa), nuovo P31, aggiornamento dall'app |
| `bollettino-tecnico-BT-07.pdf` | PDF | sonde difettose su un intervallo di matricole HP-9 |
| `accessori-e-ricambi.md` | MD | accessori con modelli compatibili, codici dei ricambi |
| `sicurezza-r290.pdf` | PDF | refrigerante infiammabile, zona di rispetto, interventi sul circuito |
| `casi-reali-tecnici.jsonl` | JSONL | 32 conversazioni per il fine-tuning (anche a più turni) |
| `benchmark-tecnico.jsonl` | JSONL | 48 domande con risposta e 20 senza, con categoria |

## Categorie del benchmark (`category`)

| Categoria | Cosa mette alla prova |
|---|---|
| `parametro` | valore, campo o significato di un parametro |
| `codice_errore` | cosa significa un codice di errore e cosa fare |
| `procedura` | come si fa qualcosa: più passaggi o condizioni |
| `confronto` | un dato confrontato tra i modelli |
| `compatibilita` | quale accessorio o ricambio va con quale modello |
| `revisione` | il firmware 2.4 ha cambiato il valore dei documenti 2.3: vale il più recente |
| `multi_documento` | la risposta combina documenti diversi (es. codice di errore e portata minima del modello) |
| `senza_risposta` | domande plausibili (prezzi, codici o modelli inesistenti, dati non documentati) |

Il benchmark si divide da solo in parte di sviluppo e parte di verifica
(`benchmark_split` della Valutazione, circa il 30% di ogni categoria in verifica).

## Rigenerare

Tutti i fatti stanno in `fatti.py`; `documenti.py` scrive i testi e
`domande.py` benchmark e casi. Dalla radice di `llma-be`:

```
.venv/Scripts/python docs/corpus-tecnico/genera_corpus.py
```

Lo script verifica che ogni dato critico delle risposte attese compaia nel
corpus, che le parole chiave delle domande senza risposta non compaiano, e che
nessuna domanda del benchmark sia anche un caso di addestramento.
