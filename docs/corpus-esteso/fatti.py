"""
    Registro dei fatti del corpus esteso di Nordica Componenti S.p.A.
    (azienda fittizia, a scopo di test). È l'unica fonte di nomi, numeri,
    soglie e scadenze: documenti, casi di addestramento e benchmark sono
    generati da qui (genera_corpus.py), così restano coerenti e ogni
    risposta attesa è verificabile sul testo.

    Coerente con docs/organizzazione-aziendale.pdf (reparti, responsabili,
    interni 101-108, indirizzi e-mail), che il corpus esteso amplia.
"""

AZIENDA = "Nordica Componenti S.p.A."
DOMINIO = "nordicacomponenti.it"
FONDAZIONE = 1987
SEDI = {
    "bologna": {
        "nome": "sede di Bologna",
        "indirizzo": "Via dell'Industria 14, 40138 Bologna",
        "funzione": "sede legale, uffici e produzione",
        "punto_raccolta": "parcheggio nord",
    },
    "imola": {
        "nome": "magazzino di Imola",
        "indirizzo": "Via Selice 220, 40026 Imola",
        "funzione": "magazzino centrale e spedizioni",
        "punto_raccolta": "piazzale di ingresso",
    },
    "milano": {
        "nome": "ufficio commerciale di Milano",
        "indirizzo": "Viale Monza 88, 20127 Milano",
        "funzione": "ufficio commerciale per i clienti del Nord-Ovest",
        "punto_raccolta": "cortile interno",
    },
}

DIREZIONE = {
    "nome": "Direzione Generale",
    "ad": "Roberto Ferri",
    "segreteria": "Chiara Lodi",
    "interno": 100,
    "piano": "terzo piano",
}

# Reparto -> responsabile, interno del reparto (come nel documento originale),
# vice responsabile con il suo interno, addetti, sede, piano, orari.
REPARTI = {
    "acquisti": {
        "nome": "Acquisti", "responsabile": "Laura Bianchi", "interno": 101,
        "vice": "Davide Russo", "interno_vice": 201,
        "addetti": [("Elisa Fontana", "buyer materie prime"), ("Marco Gatti", "buyer componenti elettronici")],
        "sede": "bologna", "piano": "primo piano", "orario": "dalle 8:30 alle 17:30",
    },
    "vendite": {
        "nome": "Vendite", "responsabile": "Marco Rossi", "interno": 102,
        "vice": "Silvia Moretti", "interno_vice": 202,
        "addetti": [("Paolo Barbieri", "area manager Nord-Ovest, ufficio di Milano"), ("Anna Colombo", "customer service")],
        "sede": "bologna", "piano": "primo piano", "orario": "dalle 8:30 alle 18:00",
    },
    "logistica": {
        "nome": "Logistica", "responsabile": "Giulia Verdi", "interno": 103,
        "vice": "Stefano Marchetti", "interno_vice": 203,
        "addetti": [("Luca Ferraro", "capo magazzino"), ("Irene Galli", "pianificazione spedizioni")],
        "sede": "imola", "piano": "piano terra", "orario": "dalle 7:00 alle 16:00",
    },
    "qualita": {
        "nome": "Qualità", "responsabile": "Paolo Neri", "interno": 104,
        "vice": "Francesca Riva", "interno_vice": 204,
        "addetti": [("Giorgio Mancini", "auditor interno"), ("Sofia Bruno", "tecnico controllo accettazione")],
        "sede": "bologna", "piano": "secondo piano", "orario": "dalle 8:00 alle 17:00",
    },
    "risorse umane": {
        "nome": "Risorse Umane", "responsabile": "Sara Gallo", "interno": 105,
        "vice": "Martina Costa", "interno_vice": 205,
        "addetti": [("Alessio Greco", "amministrazione del personale"), ("Valentina Leone", "formazione")],
        "sede": "bologna", "piano": "secondo piano", "orario": "dalle 9:00 alle 17:00",
    },
    "amministrazione": {
        "nome": "Amministrazione", "responsabile": "Luca Conti", "interno": 106,
        "vice": "Roberta Villa", "interno_vice": 206,
        "addetti": [("Simone Pellegrini", "contabilità fornitori"), ("Laura De Luca", "note spese e rimborsi")],
        "sede": "bologna", "piano": "primo piano", "orario": "dalle 8:30 alle 17:00",
    },
    "it": {
        "nome": "IT", "responsabile": "Elena Ricci", "interno": 107,
        "vice": "Fabio Serra", "interno_vice": 207,
        "addetti": [("Nicola Testa", "sistemista"), ("Giada Ferrari", "helpdesk")],
        "sede": "bologna", "piano": "secondo piano", "orario": "dalle 8:00 alle 18:00",
    },
    "ufficio legale": {
        "nome": "Ufficio Legale", "responsabile": "Andrea Marino", "interno": 108,
        "vice": "Caterina Fabbri", "interno_vice": 208,
        "addetti": [("Tommaso Rinaldi", "contratti commerciali")],
        "sede": "bologna", "piano": "secondo piano", "orario": "dalle 9:00 alle 18:00",
    },
}

# Sigle e nomi interni: i documenti operativi usano le sigle, le persone a
# volte il nome per esteso (e viceversa).
SIGLE = {
    "RdA": "Richiesta di Acquisto",
    "OdA": "Ordine di Acquisto",
    "NC": "Non Conformità",
    "AC": "Azione Correttiva",
    "DDT": "Documento di Trasporto",
    "RMA": "autorizzazione al reso del materiale",
    "CdC": "Centro di Costo",
    "ROL": "Riduzione Orario di Lavoro (permessi retribuiti)",
    "DPI": "Dispositivi di Protezione Individuale",
    "RSPP": "Responsabile del Servizio di Prevenzione e Protezione",
    "Atlas": "il gestionale aziendale (ERP) per ordini, magazzino e contabilità",
    "MyNordica": "il portale dei dipendenti per ferie, permessi, note spese e cedolini",
    "NordicaKey": "l'app per il secondo fattore di autenticazione della VPN",
}

MODULI = {
    "MOD-AC-01": "Richiesta di Acquisto (RdA)",
    "MOD-QL-03": "qualifica di un nuovo fornitore",
    "MOD-QL-07": "apertura di una Non Conformità (NC)",
    "MOD-AM-02": "nota spese",
    "MOD-HR-05": "richiesta ferie su carta, per chi non può usare MyNordica",
    "MOD-IT-01": "richiesta di attivazione account per un nuovo dipendente",
    "MOD-VE-04": "richiesta di reso (RMA) da parte del cliente",
    "MOD-SI-02": "segnalazione di infortunio o quasi infortunio",
    "MOD-LE-01": "accordo di riservatezza (NDA) standard",
}

ACQUISTI = {
    "soglia_reparto": "1.500 €",  # fino a: approva il responsabile del reparto richiedente
    "soglia_acquisti": "15.000 €",  # fino a: approva anche il responsabile Acquisti
    "oda_giorni": 3,  # giorni lavorativi dall'approvazione all'emissione dell'OdA
    "qualifica_giorni": 10,  # giorni lavorativi per qualificare un nuovo fornitore
}

RIMBORSI = {
    "rev1": {"valida": "fino al 28 febbraio 2026", "pasto": "25 €", "km": "0,30 €", "giorni": 30,
             "pagamento": "con lo stipendio del secondo mese successivo"},
    "rev2": {"valida": "dal 1° marzo 2026", "pasto": "30 €", "km": "0,35 €", "giorni": 60,
             "pagamento": "con lo stipendio del mese successivo", "hotel_italia": "120 €", "hotel_estero": "180 €",
             "preventiva": "500 €"},
}

FERIE = {
    "giorni_annui": 26,
    "preavviso_rev1": 5,  # giorni lavorativi
    "preavviso_rev2": 10,
    "chiusura_estiva": "dal 10 al 21 agosto 2026",
    "rol_ore": 32,
    "certificato_giorni": 2,
}

QUALITA = {
    "apertura_nc_ore": 24,
    "classificazione_giorni": 2,
    "ac_giorni": 30,
    "ac_critica_giorni": 10,
    "verifica_efficacia_giorni": 60,
    "audit": "marzo e settembre",
    "iso_rinnovo": 2027,
}

IT = {
    "helpdesk": f"helpdesk@{DOMINIO}",
    "account_preavviso": 5,  # giorni lavorativi prima dell'assunzione
    "account_giorni": 3,
    "priorita": {"P1": "30 minuti", "P2": "4 ore", "P3": "1 giorno lavorativo", "P4": "3 giorni lavorativi"},
    "backup_ora": "2:00",
    "backup_giorni": 30,
    "password_giorni": 90,
    "password_caratteri": 12,
}

SICUREZZA = {
    "rspp": "Marta Guidi",
    "interno_rspp": 150,
    "emergenze": 199,
    "formazione_generale": 4,
    "formazione_specifica": 8,
    "aggiornamento_ore": 6,
    "aggiornamento_anni": 5,
}

VENDITE = {
    "garanzia_mesi": 24,
    "reso_giorni": 30,
    "rma_giorni": 3,
    "pagamento": "60 giorni data fattura fine mese",
    "sconto_commerciale": "10%",
    "sconto_responsabile": "20%",
}

LOGISTICA = {
    "ricevimento": "dalle 7:30 alle 12:30, dal lunedì al venerdì",
    "ritiro_corriere": "16:00",
    "inventario": "dal 28 al 30 dicembre",
}

LEGALE = {
    "soglia_contratti": "50.000 €",
    "data_breach_ore": 24,
}


def persona_email(nome: str) -> str:
    nome, cognome = nome.lower().split(" ", 1)
    return f"{nome}.{cognome.replace(' ', '')}@{DOMINIO}"

# --- Ampliamento: attività dei reparti, prodotti, onboarding, regolamento,
# spedizioni, comunicazioni interne.

ATTIVITA = {
    "acquisti": "seleziona e qualifica i fornitori insieme alla Qualità, negozia i contratti quadro annuali, emette gli "
                "OdA e segue le consegne fino al ricevimento. Gestisce l'albo dei fornitori qualificati, con circa 140 "
                "fornitori attivi.",
    "vendite": "gestisce i clienti in Italia e all'estero, prepara le offerte, acquisisce gli ordini e cura il "
               "customer service, che risponde a reclami, richieste di reso e domande sui tempi di consegna.",
    "logistica": "gestisce il magazzino centrale di Imola: ricevimento merci, stoccaggio, preparazione degli ordini e "
                 "spedizioni, rapporti con i corrieri, inventario.",
    "qualita": "mantiene il sistema di gestione qualità ISO 9001, esegue i controlli in accettazione e sul prodotto "
               "finito, gestisce NC e AC, qualifica i fornitori e organizza gli audit interni.",
    "risorse umane": "cura selezione, assunzioni, formazione, presenze, ferie e permessi, cedolini tramite il "
                     "consulente esterno, e l'accoglienza dei nuovi assunti.",
    "amministrazione": "tiene la contabilità, emette e registra le fatture, gestisce pagamenti e incassi, controlla le "
                       "note spese e prepara il bilancio annuale.",
    "it": "gestisce server, rete, postazioni di lavoro, il gestionale Atlas e il portale MyNordica, la sicurezza "
          "informatica e l'helpdesk.",
    "ufficio legale": "redige e revisiona i contratti, segue la conformità normativa e la privacy, gestisce il "
                      "contenzioso con l'aiuto di studi legali esterni.",
}

# Un addetto in più per reparto (ruolo).
ALTRI_ADDETTI = {
    "acquisti": ("Rita Marini", "buyer servizi e logistica in entrata"),
    "vendite": ("Giulio Monti", "area manager estero"),
    "logistica": ("Matteo Sala", "addetto ricevimento merci"),
    "qualita": ("Lorenzo Fiore", "tecnico metrologia"),
    "risorse umane": ("Beatrice Neri", "selezione del personale"),
    "amministrazione": ("Carla Fumagalli", "contabilità clienti e incassi"),
    "it": ("Pietro Longo", "sviluppatore Atlas"),
    "ufficio legale": ("Ilaria Bassi", "privacy e conformità"),
}

PRODOTTI = [
    {"linea": "Attuatori lineari", "serie": "AL", "codici": "AL-100, AL-250, AL-500",
     "carico": "da 100 a 500 kg", "tensione": "24 V in corrente continua", "protezione": "IP65",
     "consegna": 15, "minimo": 10, "referente": "Paolo Barbieri"},
    {"linea": "Motoriduttori", "serie": "MR", "codici": "MR-20, MR-40, MR-60",
     "carico": "coppia da 20 a 60 Nm", "tensione": "230 V monofase o 400 V trifase", "protezione": "IP55",
     "consegna": 20, "minimo": 5, "referente": "Giulio Monti"},
    {"linea": "Sensori di posizione", "serie": "SP", "codici": "SP-1, SP-2",
     "carico": "corsa misurabile fino a 1.000 mm", "tensione": "da 10 a 30 V in corrente continua",
     "protezione": "IP67", "consegna": 10, "minimo": 20, "referente": "Anna Colombo"},
    {"linea": "Kit ricambi", "serie": "KR", "codici": "KR-AL, KR-MR",
     "carico": "ricambi originali per attuatori e motoriduttori", "tensione": "non applicabile",
     "protezione": "non applicabile", "consegna": 5, "minimo": 1, "referente": "Anna Colombo"},
]

ONBOARDING = {
    "ora_arrivo": "9:00",
    "accoglienza": "Martina Costa",
    "badge": "alla reception il primo giorno",
    "buddy": "un collega del reparto, indicato dal responsabile",
    "sicurezza_entro": "il primo mese",
    "prova_mesi": 3,
    "colloquio_fine_prova": "un colloquio con il responsabile e le Risorse Umane alla fine del periodo di prova",
}

REGOLAMENTO = {
    "ingresso_flessibile": "tra le 8:00 e le 9:30",
    "pausa_minima": "30 minuti",
    "remoto_giorni": 2,  # al massimo a settimana
    "buono_pasto": "8 €",
    "buono_ore": 6,  # ore minime nella giornata per avere il buono
    "auto_prenotazione": "su MyNordica, almeno 2 giorni lavorativi prima",
    "badge_smarrito": "va segnalato subito alla reception, che ne emette uno provvisorio",
}

SPEDIZIONI = {
    "standard": "48 ore",
    "urgente": "24 ore",
    "costo_urgente": "35 €",
    "estero": "fattura proforma e, fuori dall'Unione europea, documenti doganali preparati dalla Logistica",
    "controllo_resi_giorni": 2,
}

COMUNICAZIONI = [
    {"data": "15 dicembre 2025",
     "testo": "Dal 1° gennaio 2026 Fabio Serra diventa vice responsabile IT. Nicola Testa, finora vice, resta nel "
              "reparto come sistemista."},
    {"data": "20 febbraio 2026",
     "testo": "Dal 1° marzo 2026 il customer service risponde dalle 8:00 alle 18:00, mezz'ora prima di prima, per "
              "seguire meglio i clienti esteri."},
    {"data": "2 marzo 2026",
     "testo": "Da questo mese le spedizioni urgenti costano 35 € e partono con il ritiro del giorno stesso se l'ordine "
              "è pronto entro le 14:00."},
    {"data": "10 aprile 2026",
     "testo": "Il lavoro da remoto sale da 1 a 2 giorni alla settimana, da concordare con il proprio responsabile e "
              "da registrare su MyNordica."},
]

ORDINI = {
    "conferma_giorni": 2,  # giorni lavorativi per la conferma d'ordine
    "fido_controllo": "Amministrazione",
    "blocco_fido": "gli ordini dei clienti con fatture scadute da oltre 30 giorni restano bloccati finché "
                   "l'Amministrazione non li sblocca",
    "modifica_entro": "48 ore dalla conferma",
    "penale_ritardo": "nessuna penale, salvo accordi scritti nel contratto quadro",
}

ETICA = {
    "regali_max": "50 €",
    "canale_segnalazioni": f"segnalazioni@{DOMINIO}",
    "referente_etica": "Andrea Marino",
    "conflitto": "va dichiarato per iscritto al proprio responsabile e all'Ufficio Legale",
}

ATLAS = {
    "menu": [("ACQ", "acquisti: RdA, OdA, albo fornitori"), ("VEN", "vendite: offerte, ordini clienti, RMA"),
             ("MAG", "magazzino: ricevimenti, giacenze, spedizioni, DDT"), ("QUA", "qualità: NC, AC, controlli"),
             ("CON", "contabilità: fatture, pagamenti, incassi, CdC")],
    "transazioni": [("ACQ-01", "apertura di una RdA"), ("ACQ-05", "stato di approvazione delle RdA"),
                    ("VEN-02", "inserimento di un ordine cliente"), ("MAG-03", "consultazione delle giacenze"),
                    ("QUA-01", "apertura di una NC dal gestionale")],
    "sessione_minuti": 30,
}

FORMAZIONE = [
    ("Sicurezza – formazione generale", "4 ore", "tutti i nuovi assunti", "ogni mese, il primo martedì"),
    ("Sicurezza – rischio medio", "8 ore", "personale di produzione e magazzino", "febbraio e ottobre"),
    ("Carrelli elevatori (patentino)", "12 ore", "addetti del magazzino", "aprile"),
    ("Atlas per nuovi utenti", "3 ore", "chi usa il gestionale per la prima volta", "su richiesta all'IT"),
    ("Privacy e sicurezza dei dati", "2 ore", "tutti i dipendenti", "maggio"),
    ("ISO 9001 per i reparti", "4 ore", "Qualità, Acquisti, Logistica", "settembre, prima dell'audit"),
]
