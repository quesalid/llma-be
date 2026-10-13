# Corpus esteso – Nordica Componenti S.p.A.

Corpus di prova (azienda fittizia) per misurare **dove** l'addestramento dello
student (distillazione, fine-tuning) aggiunge qualcosa rispetto al solo RAG.
Amplia il corpus d'esempio in `docs/` (stessi reparti, responsabili e interni
101–108), che resta invariato con il suo benchmark.

## Contenuto di `corpus/`

Da caricare tutti nella pipeline.

| File | Tipo | Cosa contiene |
|---|---|---|
| `manuale-organizzazione-2026.pdf` | PDF | sedi, direzione, reparti con attività, vice, addetti, piani, orari |
| `glossario-sigle-e-moduli.md` | MD | significato delle sigle (RdA, NC, CdC…) e dei codici modulo |
| `procedura-acquisti.pdf` | PDF | RdA, soglie di approvazione, qualifica fornitori, ricevimento |
| `policy-rimborsi-spese-rev1.pdf` / `-rev2.pdf` | PDF | due revisioni con regole diverse (vale la rev. 2) |
| `regolamento-ferie-e-permessi.md` | MD | ferie, ROL, preavviso (cambiato rispetto alla rev. 1), chiusura estiva |
| `procedura-non-conformita.pdf` | PDF | NC, classificazione, AC, audit |
| `procedure-it.md` | MD | account, password, helpdesk e priorità, VPN, backup |
| `sicurezza-sul-lavoro.pdf` | PDF | RSPP, emergenze, evacuazione, DPI, formazione, infortuni |
| `vendite-resi-e-garanzia.md` | MD | condizioni commerciali, sconti, garanzia, RMA |
| `logistica-e-contratti.md` | MD | magazzino, spedizioni, resi in arrivo, contratti, privacy |
| `catalogo-prodotti-2026.pdf` | PDF | quattro linee di prodotto con codici, tempi, minimi, referenti |
| `onboarding-nuovi-assunti.md` | MD | primo giorno, primo mese, periodo di prova |
| `regolamento-aziendale.pdf` | PDF | orario, badge, lavoro da remoto, auto aziendali, buoni pasto |
| `comunicazioni-interne.md` | MD | avvisi datati che modificano regole di altri documenti |
| `procedura-ordini-clienti.pdf` | PDF | ordine, fido, conferma, modifiche, spedizione |
| `codice-etico.pdf` | PDF | regali, conflitti di interesse, segnalazioni |
| `guida-rapida-atlas.md` | MD | menu e transazioni del gestionale |
| `piano-formazione-2026.md` | MD | corsi, durata, destinatari, date |
| `casi-reali-estesi.jsonl` | JSONL | 52 conversazioni per il fine-tuning (anche a più turni) |
| `benchmark-esteso.jsonl` | JSONL | 93 domande con risposta e 30 senza, con categoria |

## Categorie del benchmark (`category`)

| Categoria | Cosa mette alla prova |
|---|---|
| `diretta` | un fatto scritto in un punto solo |
| `sigla` | sigle e codici: la domanda usa il nome per esteso dove il documento usa la sigla, o viceversa |
| `procedura` | come si fa qualcosa: più passaggi o condizioni |
| `multi_documento` | la risposta combina documenti diversi (es. soglia dalla procedura acquisti, nome e interno dal manuale) |
| `revisione` | la regola è cambiata (policy rev. 1/2, comunicazioni interne): vale la più recente |
| `senza_risposta` | domande plausibili, spesso su persone o uffici che esistono, con un dato che il corpus non contiene |

I casi di addestramento coprono solo una parte dei fatti e non ripetono mai le
domande del benchmark: così si può misurare se l'addestramento generalizza.

## Rigenerare

Tutti i fatti stanno in `fatti.py`; `documenti.py` scrive i testi e
`domande.py` benchmark e casi. Dalla radice di `llma-be`:

```
.venv/Scripts/python docs/corpus-esteso/genera_corpus.py
```

Lo script verifica che ogni dato critico delle risposte attese compaia nel
corpus, che le parole chiave delle domande senza risposta non compaiano, e che
nessuna domanda del benchmark sia anche un caso di addestramento.
