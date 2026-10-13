"""
    Testo dei documenti del corpus esteso, costruito dai fatti (fatti.py).
    Ogni documento: titolo, sottotitolo e sezioni numerate; una sezione è
    (titolo, [paragrafi o tabelle]). Una tabella è una lista di righe.
    genera_corpus.py li scrive in PDF o Markdown.

    Volutamente realistici anche nei difetti utili alla prova: sigle usate
    senza spiegazione nei documenti operativi (spiegate solo nel glossario),
    fatti sparsi in più documenti, una policy in due revisioni con regole
    diverse.
"""
from fatti import (
    ACQUISTI, ALTRI_ADDETTI, ATTIVITA, AZIENDA, COMUNICAZIONI, DIREZIONE, DOMINIO, FERIE, FONDAZIONE, IT, LEGALE,
    LOGISTICA, MODULI, ONBOARDING, PRODOTTI, QUALITA, REGOLAMENTO, REPARTI, RIMBORSI, SEDI, SICUREZZA, SIGLE,
    SPEDIZIONI, VENDITE, persona_email,
)

R = REPARTI


def manuale_organizzazione():
    sedi = [
        f"La {s['nome']} si trova in {s['indirizzo']} e ospita {s['funzione']}."
        for s in SEDI.values()
    ]
    tabella = [["Reparto", "Responsabile", "Interno", "Vice responsabile", "Interno vice", "Sede", "Piano"]]
    for r in R.values():
        tabella.append([r["nome"], r["responsabile"], str(r["interno"]), r["vice"], str(r["interno_vice"]),
                        SEDI[r["sede"]]["nome"], r["piano"]])
    schede = []
    for key, r in R.items():
        addetti = "; ".join(f"{nome} ({ruolo})" for nome, ruolo in [*r["addetti"], ALTRI_ADDETTI[key]])
        schede.append((f"3.{len(schede) + 1} Reparto {r['nome']}", [
            f"Il reparto {ATTIVITA[key]}",
            f"Il reparto {r['nome'].lower()} è diretto da {r['responsabile']} (interno {r['interno']}, "
            f"{persona_email(r['responsabile'])}). In sua assenza lo sostituisce il vice responsabile "
            f"{r['vice']}, raggiungibile all'interno {r['interno_vice']} o all'indirizzo {persona_email(r['vice'])}.",
            f"Fanno parte del reparto anche: {addetti}.",
            f"Il reparto lavora presso la {SEDI[r['sede']]['nome']}, {r['piano']}, ed è operativo {r['orario']} "
            "dal lunedì al venerdì.",
        ]))
    return {
        "file": "manuale-organizzazione-2026.pdf",
        "titolo": f"{AZIENDA} – Manuale dell'organizzazione",
        "sottotitolo": "Revisione 2, gennaio 2026 – sostituisce il documento “Organizzazione aziendale” rev. 1",
        "sezioni": [
            ("1. L'azienda", [
                f"{AZIENDA} progetta e produce componenti meccanici ed elettromeccanici per l'industria. "
                f"È stata fondata a Bologna nel {FONDAZIONE}.",
                *sedi,
            ]),
            ("2. Direzione e struttura", [
                f"La {DIREZIONE['nome']} è guidata dall'amministratore delegato {DIREZIONE['ad']}. La segreteria di "
                f"direzione ({DIREZIONE['segreteria']}) risponde all'interno {DIREZIONE['interno']} e si trova al "
                f"{DIREZIONE['piano']} della sede di Bologna.",
                "L'organizzazione è suddivisa in otto reparti. La tabella riepiloga responsabili, vice e interni.",
                tabella,
                f"Gli indirizzi e-mail seguono lo schema nome.cognome@{DOMINIO}. Gli interni da 101 a 108 sono "
                "quelli dei reparti; gli interni 2xx sono quelli personali dei vice responsabili.",
            ]),
            ("3. Schede dei reparti", []),
            *schede,
        ],
    }


def glossario():
    righe = [[sigla, significato] for sigla, significato in SIGLE.items()]
    moduli = [[codice, uso] for codice, uso in MODULI.items()]
    return {
        "file": "glossario-sigle-e-moduli.md",
        "titolo": "Glossario delle sigle e dei moduli",
        "sottotitolo": "Le sigle usate nei documenti interni e i codici dei moduli.",
        "sezioni": [
            ("1. Sigle", ["Le procedure aziendali usano spesso le sigle senza spiegarle.", [["Sigla", "Significato"], *righe]]),
            ("2. Moduli", ["Ogni modulo ha un codice MOD-<reparto>-<numero>.", [["Codice", "Uso"], *moduli]]),
        ],
    }


def procedura_acquisti():
    a = ACQUISTI
    return {
        "file": "procedura-acquisti.pdf",
        "titolo": "Procedura PR-AC-01 – Acquisti di beni e servizi",
        "sottotitolo": "Revisione 3, settembre 2025 – reparto Acquisti",
        "sezioni": [
            ("1. Scopo", [
                "La procedura descrive come si chiede, si approva e si emette un acquisto. Vale per tutti i reparti."
            ]),
            ("2. Apertura della RdA", [
                "Chi ha bisogno di un bene o di un servizio apre una RdA in Atlas, compilando i dati del modulo "
                "MOD-AC-01: descrizione, quantità, importo stimato, CdC da addebitare e fornitore suggerito.",
                "La RdA deve indicare un fornitore presente nell'albo dei fornitori qualificati. Se il fornitore non "
                "c'è, si avvia prima la qualifica (sezione 4).",
            ]),
            ("3. Approvazione per importo", [
                "L'approvazione dipende dall'importo della RdA, IVA esclusa:",
                [["Importo", "Approvano"],
                 [f"fino a {a['soglia_reparto']}", "il responsabile del reparto richiedente"],
                 [f"oltre {a['soglia_reparto']} e fino a {a['soglia_acquisti']}",
                  "il responsabile del reparto richiedente e il responsabile Acquisti"],
                 [f"oltre {a['soglia_acquisti']}",
                  "il responsabile del reparto richiedente, il responsabile Acquisti e l'amministratore delegato"]],
                f"Dopo l'ultima approvazione il reparto Acquisti emette l'OdA entro {a['oda_giorni']} giorni "
                "lavorativi. Per le urgenze si telefona all'interno del reparto Acquisti.",
            ]),
            ("4. Qualifica di un nuovo fornitore", [
                f"Il buyer invia al reparto Qualità il modulo MOD-QL-03 con i dati del fornitore. La qualifica richiede "
                f"in media {a['qualifica_giorni']} giorni lavorativi; solo dopo il fornitore entra nell'albo.",
            ]),
            ("5. Ricevimento", [
                "La merce arriva al magazzino con il DDT del fornitore. Il magazzino registra il ricevimento in Atlas "
                "e, per i materiali soggetti a controllo, avvisa il controllo accettazione del reparto Qualità.",
            ]),
        ],
    }


def policy_rimborsi(rev: str):
    p = RIMBORSI[rev]
    numero = 1 if rev == "rev1" else 2
    sezioni = [
        ("1. Ambito", [
            f"La policy, valida {p['valida']}, regola il rimborso delle spese sostenute per lavoro: trasferte, "
            "pasti, uso dell'auto propria."
        ]),
        ("2. Massimali", [
            [["Voce", "Massimale"],
             ["pasto in trasferta", f"{p['pasto']} a pasto"],
             ["auto propria", f"{p['km']} al chilometro"],
             *([["albergo in Italia", f"{p['hotel_italia']} a notte"], ["albergo all'estero", f"{p['hotel_estero']} a notte"]]
               if rev == "rev2" else [])],
        ]),
        ("3. Presentazione della nota spese", [
            f"La nota spese (modulo MOD-AM-02) si presenta su MyNordica entro {p['giorni']} giorni dalla spesa, con "
            "le ricevute allegate. La approva il responsabile del proprio reparto; poi la controlla l'Amministrazione.",
            f"Il rimborso viene pagato {p['pagamento']}.",
        ]),
    ]
    if rev == "rev2":
        sezioni.append(("4. Novità rispetto alla revisione 1", [
            f"Massimale del pasto da {RIMBORSI['rev1']['pasto']} a {p['pasto']}; rimborso chilometrico da "
            f"{RIMBORSI['rev1']['km']} a {p['km']}; termine di presentazione da {RIMBORSI['rev1']['giorni']} a "
            f"{p['giorni']} giorni; pagamento con lo stipendio del mese successivo.",
            f"Nuovo: le spese singole superiori a {p['preventiva']} richiedono l'approvazione preventiva del "
            "responsabile, prima di sostenerle. Nuovi anche i massimali per l'albergo.",
        ]))
    return {
        "file": f"policy-rimborsi-spese-rev{numero}.pdf",
        "titolo": f"Policy rimborsi spese – Revisione {numero}",
        "sottotitolo": f"Valida {p['valida']} – reparto Amministrazione",
        "sezioni": sezioni,
    }


def regolamento_ferie():
    f = FERIE
    return {
        "file": "regolamento-ferie-e-permessi.md",
        "titolo": "Regolamento ferie e permessi",
        "sottotitolo": "Revisione 2, valida dal 1° gennaio 2026 – reparto Risorse Umane",
        "sezioni": [
            ("1. Giorni spettanti", [
                f"Il contratto prevede {f['giorni_annui']} giorni lavorativi di ferie all'anno e {f['rol_ore']} ore di "
                "ROL. Il saldo aggiornato si legge su MyNordica.",
            ]),
            ("2. Come si chiedono le ferie", [
                f"Le ferie si chiedono su MyNordica almeno {f['preavviso_rev2']} giorni lavorativi prima (con la "
                f"revisione 1 bastavano {f['preavviso_rev1']}). Chi non può usare MyNordica compila il modulo MOD-HR-05.",
                "Le richieste le approva il responsabile del reparto. Per periodi superiori a due settimane consecutive "
                "serve anche l'approvazione della responsabile Risorse Umane.",
            ]),
            ("3. Chiusura estiva", [
                f"Nel 2026 l'azienda resta chiusa {f['chiusura_estiva']}: quei giorni vengono scalati dalle ferie.",
            ]),
            ("4. Malattia e visite mediche", [
                f"In caso di malattia si avvisa il responsabile entro l'inizio dell'orario di lavoro; il numero del "
                f"certificato va comunicato alle Risorse Umane entro {f['certificato_giorni']} giorni.",
            ]),
        ],
    }


def procedura_nc():
    q = QUALITA
    return {
        "file": "procedura-non-conformita.pdf",
        "titolo": "Procedura PR-QL-02 – Gestione delle NC e delle AC",
        "sottotitolo": "Revisione 4, febbraio 2026 – reparto Qualità",
        "sezioni": [
            ("1. Apertura", [
                f"Chiunque rilevi una NC (prodotto, processo o fornitore) la apre con il modulo MOD-QL-07 entro "
                f"{q['apertura_nc_ore']} ore, allegando foto e numero di lotto.",
            ]),
            ("2. Classificazione", [
                f"Il reparto Qualità classifica la NC entro {q['classificazione_giorni']} giorni lavorativi come "
                "minore, maggiore o critica. Una NC critica comporta il blocco immediato del lotto e l'avviso alla "
                "Direzione Generale.",
            ]),
            ("3. Azione correttiva", [
                f"Per le NC maggiori e critiche si definisce una AC: entro {q['ac_giorni']} giorni per le maggiori, "
                f"entro {q['ac_critica_giorni']} giorni per le critiche. L'efficacia della AC si verifica "
                f"{q['verifica_efficacia_giorni']} giorni dopo la chiusura.",
            ]),
            ("4. Audit e certificazione", [
                f"Gli audit interni si svolgono due volte all'anno, a {q['audit']}. Il sistema qualità è certificato "
                f"ISO 9001; il prossimo rinnovo è previsto nel {q['iso_rinnovo']}.",
            ]),
        ],
    }


def procedure_it():
    t = IT
    priorita = [[k, v] for k, v in t["priorita"].items()]
    return {
        "file": "procedure-it.md",
        "titolo": "Procedure del reparto IT",
        "sottotitolo": "Account, password, assistenza, VPN e backup.",
        "sezioni": [
            ("1. Account dei nuovi dipendenti", [
                f"Le Risorse Umane inviano il modulo MOD-IT-01 almeno {t['account_preavviso']} giorni lavorativi prima "
                f"dell'assunzione; l'IT attiva account, posta e accesso ad Atlas entro {t['account_giorni']} giorni "
                "lavorativi dalla richiesta.",
            ]),
            ("2. Password", [
                f"Le password scadono ogni {t['password_giorni']} giorni e devono avere almeno {t['password_caratteri']} "
                "caratteri. Una password dimenticata si reimposta da soli su MyNordica; se non funziona, si chiama "
                "l'interno dell'IT.",
            ]),
            ("3. Assistenza (helpdesk)", [
                f"Le richieste di assistenza si aprono scrivendo a {t['helpdesk']}. Ogni richiesta ha una priorità, "
                "con un tempo massimo di presa in carico:",
                [["Priorità", "Presa in carico entro"], *priorita],
                "P1 è riservata ai blocchi della produzione o di Atlas per tutta l'azienda.",
            ]),
            ("4. Lavoro da remoto", [
                "Da fuori azienda si accede con la VPN aziendale; il secondo fattore di autenticazione è l'app "
                "NordicaKey sul telefono.",
            ]),
            ("5. Backup", [
                f"I server vengono salvati ogni notte alle {t['backup_ora']}; le copie si conservano {t['backup_giorni']} "
                "giorni.",
            ]),
        ],
    }


def sicurezza():
    s = SICUREZZA
    return {
        "file": "sicurezza-sul-lavoro.pdf",
        "titolo": "Sicurezza sul lavoro – Istruzioni per il personale",
        "sottotitolo": "Revisione 2, gennaio 2026 – a cura dell'RSPP",
        "sezioni": [
            ("1. Riferimenti", [
                f"L'RSPP è Marta Guidi (interno {s['interno_rspp']}). Per qualunque emergenza in sede si chiama "
                f"l'interno {s['emergenze']}, attivo 24 ore su 24.",
            ]),
            ("2. Evacuazione", [
                "In caso di evacuazione ci si raduna al punto di raccolta: "
                + "; ".join(f"{v['nome']}: {v['punto_raccolta']}" for v in SEDI.values()) + ".",
            ]),
            ("3. DPI nel magazzino di Imola", [
                "Nel magazzino sono obbligatori scarpe antinfortunistiche, guanti e gilet ad alta visibilità. "
                "I carrelli elevatori si guidano solo con il patentino.",
            ]),
            ("4. Formazione", [
                f"Ogni dipendente segue la formazione generale ({s['formazione_generale']} ore) e quella specifica "
                f"({s['formazione_specifica']} ore per il rischio medio). L'aggiornamento è di "
                f"{s['aggiornamento_ore']} ore ogni {s['aggiornamento_anni']} anni.",
            ]),
            ("5. Infortuni", [
                "Un infortunio o un quasi infortunio si segnala subito al preposto e con il modulo MOD-SI-02 entro "
                "24 ore.",
            ]),
        ],
    }


def vendite():
    v = VENDITE
    return {
        "file": "vendite-resi-e-garanzia.md",
        "titolo": "Condizioni di vendita, resi e garanzia",
        "sottotitolo": "Istruzioni per il reparto Vendite e il customer service.",
        "sezioni": [
            ("1. Condizioni commerciali", [
                f"Il pagamento standard è a {v['pagamento']}. Un commerciale può concedere fino al "
                f"{v['sconto_commerciale']} di sconto sul listino; fino al {v['sconto_responsabile']} serve il "
                "responsabile Vendite; oltre, l'amministratore delegato.",
            ]),
            ("2. Garanzia", [
                f"I prodotti sono garantiti {v['garanzia_mesi']} mesi dalla consegna contro i difetti di fabbricazione.",
            ]),
            ("3. Resi (RMA)", [
                f"Il cliente chiede il reso entro {v['reso_giorni']} giorni dalla consegna con il modulo MOD-VE-04. "
                f"Il customer service autorizza o respinge la richiesta entro {v['rma_giorni']} giorni lavorativi e "
                "comunica il numero di RMA da riportare sul collo.",
                "La spedizione di reso è a carico del cliente, salvo che il prodotto sia difettoso. Un reso per "
                "difetto genera anche una NC verso il reparto Qualità.",
            ]),
        ],
    }


def logistica_legale():
    l, g = LOGISTICA, LEGALE
    spedizioni = (
        f"Le spedizioni standard arrivano in Italia in {SPEDIZIONI['standard']}; quelle urgenti in "
        f"{SPEDIZIONI['urgente']}, con un costo aggiuntivo di {SPEDIZIONI['costo_urgente']} a spedizione. Per l'estero "
        f"servono {SPEDIZIONI['estero']}."
    )
    resi = (
        f"I resi in arrivo dai clienti vengono controllati entro {SPEDIZIONI['controllo_resi_giorni']} giorni lavorativi "
        "dal ricevimento: il magazzino verifica il numero di RMA sul collo e passa i prodotti difettosi alla Qualità."
    )
    return {
        "file": "logistica-e-contratti.md",
        "titolo": "Note operative: magazzino e contratti",
        "sottotitolo": "Magazzino di Imola, spedizioni, contratti e privacy.",
        "sezioni": [
            ("1. Magazzino di Imola", [
                f"Il ricevimento merci è aperto {l['ricevimento']}. Il corriere ritira le spedizioni ogni giorno alle "
                f"{l['ritiro_corriere']}: quello che è pronto dopo parte il giorno successivo.",
                f"L'inventario annuale si fa {l['inventario']}: in quei giorni il magazzino non spedisce.",
            ]),
            ("1.1 Tipi di spedizione", [spedizioni]),
            ("1.2 Resi in arrivo", [resi]),
            ("2. Contratti", [
                f"I contratti di valore superiore a {g['soglia_contratti']} vanno sempre fatti revisionare "
                "dall'Ufficio Legale prima della firma. Per gli accordi di riservatezza si usa il modello MOD-LE-01.",
            ]),
            ("3. Privacy e violazioni dei dati", [
                f"Chi sospetta una violazione di dati personali la segnala all'Ufficio Legale entro {g['data_breach_ore']} "
                "ore: l'eventuale notifica al Garante va fatta entro 72 ore dalla scoperta.",
            ]),
        ],
    }


def catalogo_prodotti():
    tabella = [["Linea", "Codici", "Caratteristica principale", "Alimentazione", "Protezione", "Consegna", "Ordine minimo"]]
    for p in PRODOTTI:
        tabella.append([p["linea"], p["codici"], p["carico"], p["tensione"], p["protezione"],
                        f"{p['consegna']} giorni lavorativi", f"{p['minimo']} pezzi"])
    schede = []
    for n, p in enumerate(PRODOTTI, start=1):
        schede.append((f"2.{n} {p['linea']} (serie {p['serie']})", [
            f"Codici a catalogo: {p['codici']}. Caratteristica principale: {p['carico']}. Alimentazione: "
            f"{p['tensione']}. Grado di protezione: {p['protezione']}.",
            f"Tempo di consegna standard: {p['consegna']} giorni lavorativi dall'ordine; ordine minimo: "
            f"{p['minimo']} pezzi. Referente commerciale: {p['referente']}.",
        ]))
    return {
        "file": "catalogo-prodotti-2026.pdf",
        "titolo": "Catalogo prodotti 2026",
        "sottotitolo": "Linee di prodotto, codici, tempi di consegna e referenti – reparto Vendite",
        "sezioni": [
            ("1. Le linee di prodotto", [
                "Nordica Componenti produce quattro linee. I tempi di consegna sono indicativi e si intendono per "
                "ordini fino a dieci volte l'ordine minimo; per quantità maggiori li conferma il customer service.",
                tabella,
            ]),
            ("2. Schede delle linee", []),
            *schede,
            ("3. Personalizzazioni", [
                "Su richiesta si realizzano versioni con corsa, connettori o colori diversi: la fattibilità la valuta "
                "l'ufficio tecnico insieme alle Vendite, e il tempo di consegna si allunga di 10 giorni lavorativi.",
            ]),
        ],
    }


def onboarding():
    o = ONBOARDING
    return {
        "file": "onboarding-nuovi-assunti.md",
        "titolo": "Guida per i nuovi assunti",
        "sottotitolo": "Il primo giorno, il primo mese e il periodo di prova.",
        "sezioni": [
            ("1. Il primo giorno", [
                f"Il primo giorno si arriva alle {o['ora_arrivo']} alla reception della sede di Bologna, dove si ritira "
                f"il badge. L'accoglienza è curata da {o['accoglienza']} delle Risorse Umane, che presenta l'azienda e "
                "consegna i documenti da firmare.",
                "Account, posta e accesso ad Atlas sono già pronti, perché le Risorse Umane li chiedono all'IT prima "
                "dell'assunzione. Al nuovo assunto viene affiancato " + o["buddy"] + ".",
            ]),
            ("2. Il primo mese", [
                f"Entro {o['sicurezza_entro']} si completa la formazione sulla sicurezza (generale e specifica). Chi "
                "lavora nel magazzino di Imola riceve i DPI il primo giorno e non può entrare nelle aree operative "
                "senza.",
                "Nel primo mese si attivano MyNordica e la VPN, e si leggono le procedure del proprio reparto.",
            ]),
            ("3. Periodo di prova", [
                f"Il periodo di prova dura {o['prova_mesi']} mesi e si chiude con {o['colloquio_fine_prova']}.",
            ]),
        ],
    }


def regolamento_aziendale():
    g = REGOLAMENTO
    return {
        "file": "regolamento-aziendale.pdf",
        "titolo": "Regolamento aziendale",
        "sottotitolo": "Orario, presenze, lavoro da remoto, auto aziendali e buoni pasto – revisione 2026",
        "sezioni": [
            ("1. Orario e presenze", [
                f"L'orario è flessibile in ingresso {g['ingresso_flessibile']}; la pausa pranzo dura almeno "
                f"{g['pausa_minima']}. Entrata e uscita si registrano con il badge. Un badge smarrito "
                f"{g['badge_smarrito']}.",
                "Gli orari dei reparti indicati nel Manuale dell'organizzazione sono quelli in cui il reparto "
                "garantisce la presenza di almeno una persona.",
            ]),
            ("2. Lavoro da remoto", [
                f"Si può lavorare da remoto fino a {g['remoto_giorni']} giorni alla settimana, in accordo con il proprio "
                "responsabile; i giorni si registrano su MyNordica. Non è previsto per chi lavora nel magazzino.",
            ]),
            ("3. Auto aziendali", [
                f"Le auto aziendali si prenotano {g['auto_prenotazione']}. Il rifornimento si paga con la carta "
                "carburante dell'auto; i danni si segnalano all'Amministrazione al rientro.",
            ]),
            ("4. Buoni pasto", [
                f"Spetta un buono pasto da {g['buono_pasto']} per ogni giornata con almeno {g['buono_ore']} ore di "
                "lavoro, anche da remoto. Nei giorni di trasferta con pasto rimborsato il buono non spetta.",
            ]),
        ],
    }


def comunicazioni_interne():
    return {
        "file": "comunicazioni-interne.md",
        "titolo": "Comunicazioni interne",
        "sottotitolo": "Avvisi della Direzione e dei reparti, dal più vecchio al più recente.",
        "sezioni": [
            (f"{n}. Comunicazione del {c['data']}", [c["testo"]])
            for n, c in enumerate(COMUNICAZIONI, start=1)
        ],
    }


def tutti():
    return [
        manuale_organizzazione(), glossario(), procedura_acquisti(), policy_rimborsi("rev1"), policy_rimborsi("rev2"),
        regolamento_ferie(), procedura_nc(), procedure_it(), sicurezza(), vendite(), logistica_legale(),
        catalogo_prodotti(), onboarding(), regolamento_aziendale(), comunicazioni_interne(),
    ]


def gestione_ordini():
    from fatti import ORDINI
    o = ORDINI
    return {
        "file": "procedura-ordini-clienti.pdf",
        "titolo": "Procedura PR-VE-01 – Gestione degli ordini dei clienti",
        "sottotitolo": "Revisione 2, novembre 2025 – reparti Vendite, Amministrazione e Logistica",
        "sezioni": [
            ("1. Ricezione dell'ordine", [
                "L'ordine del cliente arriva al commerciale o al customer service, che lo inserisce in Atlas "
                "(transazione VEN-02) verificando codici, quantità e prezzi rispetto all'offerta.",
            ]),
            ("2. Controllo del fido", [
                f"Prima della conferma, l'{o['fido_controllo']} verifica la situazione del cliente: {o['blocco_fido']}.",
            ]),
            ("3. Conferma d'ordine", [
                f"La conferma d'ordine, con la data di consegna prevista, parte entro {o['conferma_giorni']} giorni "
                "lavorativi dalla ricezione. La data si calcola dai tempi di consegna del catalogo e dalle giacenze "
                "del magazzino.",
                f"Il cliente può modificare l'ordine entro {o['modifica_entro']}; dopo, la modifica va concordata con "
                "il responsabile Vendite.",
            ]),
            ("4. Evasione e spedizione", [
                "La Logistica prepara la merce, emette il DDT e consegna la spedizione al corriere. Il cliente riceve "
                "una e-mail con il numero di tracciamento.",
                f"Ritardi di consegna: {o['penale_ritardo']}. Il customer service avvisa il cliente appena la data "
                "prevista non è più rispettabile.",
            ]),
        ],
    }


def codice_etico():
    from fatti import ETICA
    e = ETICA
    return {
        "file": "codice-etico.pdf",
        "titolo": "Codice etico",
        "sottotitolo": "Approvato dal Consiglio di amministrazione – edizione 2025",
        "sezioni": [
            ("1. Principi", [
                "Chi lavora in Nordica Componenti agisce con onestà, correttezza e rispetto delle persone e delle "
                "leggi, nei rapporti interni e con clienti, fornitori e istituzioni.",
            ]),
            ("2. Regali e omaggi", [
                f"Si possono accettare o offrire regali solo di modico valore, non oltre {e['regali_max']}, e mai "
                "durante una trattativa o una gara. Ogni regalo di valore superiore va restituito o segnalato.",
            ]),
            ("3. Conflitti di interesse", [
                f"Un possibile conflitto di interesse (per esempio un parente che lavora per un fornitore) {e['conflitto']}.",
            ]),
            ("4. Segnalazioni", [
                f"Le violazioni del codice si possono segnalare, anche in forma anonima, scrivendo a "
                f"{e['canale_segnalazioni']}. Le segnalazioni le riceve {e['referente_etica']}, responsabile "
                "dell'Ufficio Legale, che garantisce la riservatezza di chi segnala.",
            ]),
        ],
    }


def guida_atlas():
    from fatti import ATLAS
    a = ATLAS
    return {
        "file": "guida-rapida-atlas.md",
        "titolo": "Guida rapida ad Atlas",
        "sottotitolo": "I menu e le transazioni più usate del gestionale.",
        "sezioni": [
            ("1. Menu", ["Ogni area del gestionale ha un menu con una sigla di tre lettere.",
                         [["Menu", "Contenuto"], *[[m, c] for m, c in a["menu"]]]]),
            ("2. Transazioni più usate", ["Le transazioni si aprono scrivendo il codice nel campo di ricerca in alto.",
                                          [["Codice", "Funzione"], *[[t, f] for t, f in a["transazioni"]]]]),
            ("3. Accesso", [
                f"Si accede con le credenziali aziendali; dopo {a['sessione_minuti']} minuti di inattività la sessione "
                "si chiude da sola. Da fuori azienda Atlas funziona solo con la VPN attiva.",
            ]),
        ],
    }


def piano_formazione():
    from fatti import FORMAZIONE
    return {
        "file": "piano-formazione-2026.md",
        "titolo": "Piano della formazione 2026",
        "sottotitolo": "Corsi organizzati dalle Risorse Umane; iscrizioni su MyNordica.",
        "sezioni": [
            ("1. Corsi", [[["Corso", "Durata", "Destinatari", "Quando"], *[list(c) for c in FORMAZIONE]]]),
            ("2. Iscrizioni", [
                "Ci si iscrive su MyNordica; le iscrizioni chiudono una settimana prima del corso. I corsi obbligatori "
                "sulla sicurezza li prenota direttamente Valentina Leone delle Risorse Umane.",
            ]),
        ],
    }


_TUTTI_BASE = tutti


def tutti():  # noqa: F811
    return [*_TUTTI_BASE(), gestione_ordini(), codice_etico(), guida_atlas(), piano_formazione()]
