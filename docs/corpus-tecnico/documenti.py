"""
    Testo dei documenti del corpus tecnico, costruito dai fatti (fatti.py).
    Ogni documento: titolo, sottotitolo e sezioni numerate; una sezione è
    (titolo, [paragrafi o tabelle]). Una tabella è una lista di righe.
    genera_corpus.py li scrive in PDF o Markdown.

    Volutamente realistici anche nei difetti utili alla prova:
    - il manuale dei parametri e la tabella dei codici di errore sono
      l'edizione per il firmware 2.3; le note di rilascio della 2.4 cambiano
      alcuni valori (antilegionella, soglia dell'E14, modalità silenziosa) e
      aggiungono il parametro P31: vale la versione più recente;
    - i rimedi dei codici di errore rimandano ad altri documenti (portata
      minima nella scheda tecnica, codice del ventilatore nei ricambi,
      lunghezza del cavo nel manuale di installazione);
    - il bollettino BT-07 riguarda solo un intervallo di matricole.
"""
from fatti import (
    ACCESSORI, ANODO_ANNI, APP, AZIENDA, BOLLETTINO, CAVO_CR2_MAX_M, EMAIL_ASSISTENZA, ERRORI, FIRMWARE, FIRMWARE_FILE,
    GARANZIA, LINEA, MANDATA_MAX, MANUTENZIONE, MODELLI, NUMERO_VERDE, ORARIO_ASSISTENZA, PARAMETRI, RESET_MAX_24H,
    RESET_SECONDI, RICAMBI, RICAMBI_CONSEGNA_GIORNI, SPAZI, TEMPERATURA_ESTERNA_MAX, TEMPERATURA_ESTERNA_MIN,
    WM1_FIRMWARE_MIN, ZONA_RISPETTO_M,
)

F23, F24 = FIRMWARE["2.3"], FIRMWARE["2.4"]
M = MODELLI


def scheda_tecnica():
    rows = [["Dato", *M.keys()]]
    for label, key, unit in [
        ("Codice prodotto", "codice", ""), ("Potenza termica nominale", "potenza_kw", " kW"), ("COP (A7/W35)", "cop", ""),
        ("Carica di refrigerante R290", "carica_g", " g"), ("Alimentazione", "alimentazione", ""),
        ("Fusibile consigliato", "fusibile", ""), ("Peso", "peso_kg", " kg"),
        ("Pressione sonora a 5 m", "rumore_db", " dB(A)"), ("Portata d'acqua minima", "portata_min", " l/h"),
        ("Attacchi idraulici", "attacchi", ""),
    ]:
        rows.append([label, *(f"{m[key]}{unit}" for m in M.values())])
    return {
        "file": "scheda-tecnica-idra.pdf",
        "titolo": f"{AZIENDA} – Pompe di calore {LINEA}: scheda tecnica",
        "sottotitolo": "Edizione 2026 – modelli HP-6, HP-9 e HP-12",
        "sezioni": [
            ("1. La linea Idra", [
                f"Le pompe di calore {LINEA} sono unità aria-acqua monoblocco per riscaldamento, raffrescamento e "
                "produzione di acqua calda sanitaria, con refrigerante naturale R290 (propano). Funzionano con "
                f"temperature esterne da {TEMPERATURA_ESTERNA_MIN} °C a {TEMPERATURA_ESTERNA_MAX} °C e producono acqua "
                f"di mandata fino a {MANDATA_MAX} °C.",
            ]),
            ("2. Dati tecnici", [rows]),
            ("3. Scelta del modello", [
                "La potenza si sceglie sul fabbisogno termico dell'edificio calcolato dal progettista. L'HP-12 richiede "
                "un'alimentazione trifase: per le abitazioni con contatore monofase si usano HP-6 o HP-9.",
            ]),
        ],
    }


def manuale_installazione():
    return {
        "file": "manuale-installazione.pdf",
        "titolo": f"{AZIENDA} – Manuale di installazione {LINEA}",
        "sottotitolo": "Per installatori qualificati – revisione 3, 2025",
        "sezioni": [
            ("1. Posizionamento", [
                "L'unità si installa all'esterno, su una base piana in grado di sostenerne il peso, sollevata da terra "
                "di almeno 10 cm per lo scarico della condensa. Spazi minimi liberi attorno all'unità: "
                f"{SPAZI['fronte']} m davanti, {SPAZI['retro']} m dietro, {SPAZI['lati']} m su ciascun lato e "
                f"{SPAZI['sopra']} m sopra.",
                f"Il refrigerante R290 è infiammabile: rispettare la zona di rispetto di {ZONA_RISPETTO_M} m descritta "
                "nel documento sulla sicurezza.",
            ]),
            ("2. Collegamenti idraulici", [
                "Installare sul ritorno il filtro defangatore magnetico fornito con l'unità, con le valvole di "
                "intercettazione a monte e a valle. In zone con temperature sotto zero e impianti che possono restare "
                "fermi, usare acqua glicolata.",
            ]),
            ("3. Collegamenti elettrici", [
                "Alimentare l'unità da una linea dedicata con interruttore magnetotermico differenziale e il fusibile "
                "indicato nella scheda tecnica. Il controllo remoto CR-2 si collega con un cavo schermato a due "
                f"conduttori lungo al massimo {CAVO_CR2_MAX_M} m.",
            ]),
            ("4. Primo avvio", [
                "1) Riempire l'impianto fino a 1,5 bar a freddo e sfiatare l'aria da tutti i punti alti. "
                "2) Verificare sul CR-2 che la portata d'acqua sia almeno quella minima del modello. "
                "3) Impostare la curva climatica (P20) e le temperature di mandata (P01, P02). "
                "4) Se presente il bollitore, impostare la temperatura dell'acqua calda (P05). "
                f"5) Compilare il rapporto di primo avvio, modulo {GARANZIA['modulo_avvio']}, e inviarlo a "
                f"{EMAIL_ASSISTENZA}.",
                "Il primo avvio eseguito da un Centro Assistenza Autorizzato dà diritto all'estensione di garanzia "
                "descritta nel documento su manutenzione e garanzia.",
            ]),
        ],
    }


def manuale_parametri():
    rows = [["Parametro", "Descrizione", "Campo", "Predefinito"]]
    for code, (description, span, default, unit) in PARAMETRI.items():
        if code == "P31":
            continue  # introdotto dal firmware 2.4
        if code == "P07":
            span, default = "55–70", str(F23["antilegionella"])  # campo e valore della 2.3
        unit_text = f" {unit}" if unit else ""
        low, high = span.split("–")
        rows.append([code, description, f"da {low} a {high}{unit_text}", f"{default}{unit_text}"])
    return {
        "file": "manuale-parametri.md",
        "titolo": f"{AZIENDA} – Parametri del controllo remoto CR-2",
        "sottotitolo": "Edizione per il firmware 2.3 (marzo 2025)",
        "sezioni": [
            ("1. Accesso ai parametri", [
                "Dal menu principale del CR-2: Impostazioni › Installatore, con il codice installatore 2580. I parametri "
                "da P01 a P22 si possono modificare anche con l'unità in funzione; P30 richiede il riavvio.",
            ]),
            ("2. Elenco dei parametri", [rows]),
            ("3. Modalità silenziosa", [
                "Con P15 = 1, tra l'ora di inizio (P16) e quella di fine (P17) l'unità limita la frequenza massima del "
                f"compressore all'{F23['silenziosa_freq']}% per ridurre il rumore.",
            ]),
            ("4. Ciclo antilegionella", [
                "Una volta alla settimana, nel giorno impostato in P08, l'acqua del bollitore viene portata alla "
                "temperatura di P07 e mantenuta per 30 minuti.",
            ]),
        ],
    }


def codici_errore():
    rows = [["Codice", "Descrizione", "Tipo", "Cosa fare"]]
    for code, (description, kind, remedy, part) in ERRORI.items():
        if code == "E14":
            description = f"{description} (oltre {F23['e14_soglia']} °C)"
        if part == "ventilatore":
            remedy += " (il codice del ventilatore dipende dal modello: vedi Accessori e ricambi)"
        elif part:
            remedy += f" (ricambio {part})"
        rows.append([code, description, kind, remedy])
    return {
        "file": "codici-errore.pdf",
        "titolo": f"{AZIENDA} – Codici di errore {LINEA}",
        "sottotitolo": "Per installatori e centri assistenza – edizione per il firmware 2.3",
        "sezioni": [
            ("1. Tipi di errore", [
                "Un errore di tipo blocco ferma l'unità finché non viene resettato a mano; un avviso compare sul "
                "display ma l'unità riparte da sola quando la condizione scompare.",
            ]),
            ("2. Reset", [
                f"Per resettare un blocco tenere premuti insieme OK e Indietro sul CR-2 per {RESET_SECONDI} secondi. "
                f"Dopo {RESET_MAX_24H} reset nelle 24 ore lo stesso errore non si resetta più dal CR-2: chiamare "
                "l'assistenza.",
            ]),
            ("3. Elenco dei codici", [rows]),
        ],
    }


def manutenzione_garanzia():
    return {
        "file": "manutenzione-e-garanzia.md",
        "titolo": f"{AZIENDA} – Manutenzione e garanzia {LINEA}",
        "sottotitolo": "Condizioni valide dal 1° gennaio 2026",
        "sezioni": [
            ("1. Manutenzione annuale", [
                "Una volta all'anno, prima della stagione di riscaldamento: pulizia della batteria esterna, controllo "
                f"della pressione dell'impianto ({MANUTENZIONE['pressione_min']}–{MANUTENZIONE['pressione_max']} bar a "
                "freddo), pulizia del filtro defangatore, serraggio dei morsetti elettrici e prova del ciclo "
                "antilegionella.",
                f"Negli impianti con acqua glicolata, ogni due anni verificare che la concentrazione sia tra il "
                f"{MANUTENZIONE['glicole_min']}% e il {MANUTENZIONE['glicole_max']}%.",
            ]),
            ("2. Garanzia", [
                f"La garanzia è di {GARANZIA['base_anni']} anni dalla data di installazione. Sul compressore è di "
                f"{GARANZIA['compressore_anni']} anni se il primo avvio è eseguito da un Centro Assistenza Autorizzato e "
                f"il modulo {GARANZIA['modulo_avvio']} arriva a Termoval entro {GARANZIA['registrazione_giorni']} "
                "giorni dall'avvio.",
                "L'estensione sul compressore resta valida solo con la manutenzione annuale eseguita e registrata da un "
                "Centro Assistenza Autorizzato.",
                "Non sono coperti i danni da gelo in impianti senza acqua glicolata lasciati senza alimentazione, né "
                "quelli dovuti ad acqua non filtrata.",
            ]),
            ("3. Assistenza", [
                f"Numero verde {NUMERO_VERDE}, {ORARIO_ASSISTENZA}; e-mail {EMAIL_ASSISTENZA}. Gli errori E07 e E14 "
                "ripetuti passano all'assistenza di secondo livello, che richiede il numero di matricola e la versione "
                "del firmware.",
            ]),
        ],
    }


def note_firmware_23():
    return {
        "file": "note-rilascio-firmware-2-3.md",
        "titolo": f"{AZIENDA} – Note di rilascio firmware 2.3",
        "sottotitolo": F23["data"],
        "sezioni": [
            ("1. Novità", [
                "Supporto del modulo WiFi WM-1 e dell'app " + APP + ".",
                f"Ciclo antilegionella con temperatura predefinita di {F23['antilegionella']} °C.",
                "Registro degli ultimi 50 errori consultabile dal menu Installatore.",
            ]),
            ("2. Aggiornamento", [
                f"Copiare il file {FIRMWARE_FILE} nella cartella principale di una chiavetta USB formattata FAT32, "
                "inserirla nella porta del CR-2 con l'unità in standby e confermare dal menu Installatore › "
                "Aggiornamento. Non togliere l'alimentazione durante l'aggiornamento (circa 10 minuti).",
            ]),
        ],
    }


def note_firmware_24():
    return {
        "file": "note-rilascio-firmware-2-4.md",
        "titolo": f"{AZIENDA} – Note di rilascio firmware 2.4",
        "sottotitolo": f"{F24['data']} – sostituisce la 2.3",
        "sezioni": [
            ("1. Modifiche ai valori", [
                f"La temperatura predefinita del ciclo antilegionella (P07) passa da {F23['antilegionella']} °C a "
                f"{F24['antilegionella']} °C e il campo diventa 60–70 °C.",
                f"La soglia dell'errore E14 sale da {F23['e14_soglia']} °C a {F24['e14_soglia']} °C, per ridurre i "
                "blocchi con temperature esterne molto basse.",
                f"In modalità silenziosa la frequenza massima del compressore è limitata al {F24['silenziosa_freq']}% "
                f"(prima {F23['silenziosa_freq']}%).",
            ]),
            ("2. Nuovo parametro", [
                "P31 – limitazione della potenza massima, da 50 a 100% (predefinito 100%): utile quando il contatore "
                "ha poca potenza disponibile.",
            ]),
            ("3. Aggiornamento", [
                f"Oltre che da chiavetta USB come per la 2.3, l'aggiornamento si può avviare dall'app {APP} se l'unità "
                "ha il modulo WM-1.",
            ]),
        ],
    }


def bollettino():
    b = BOLLETTINO
    return {
        "file": "bollettino-tecnico-BT-07.pdf",
        "titolo": f"{AZIENDA} – Bollettino tecnico {b['codice']}",
        "sottotitolo": f"{b['data']} – per i Centri Assistenza Autorizzati",
        "sezioni": [
            ("1. Oggetto", [
                f"Su alcune unità {b['modello']} con matricola da {b['serie_da']} a {b['serie_a']} la sonda di mandata "
                "NTC1 di un lotto difettoso può dare letture errate e far comparire l'errore E01.",
            ]),
            ("2. Intervento", [
                f"Sulle unità interessate sostituire la sonda con il ricambio {b['ricambio']}, in garanzia anche se "
                f"l'errore non è ancora comparso, e segnalare l'intervento con il modulo {GARANZIA['modulo_bollettino']}. "
                "Le unità con matricola fuori da questo intervallo non sono interessate.",
            ]),
        ],
    }


def accessori_ricambi():
    accessories = [["Codice", "Accessorio", "Modelli compatibili"]]
    for code, a in ACCESSORI.items():
        accessories.append([code, a["descrizione"], ", ".join(a["modelli"])])
    parts = [["Codice", "Ricambio"]] + [[code, text] for code, text in RICAMBI.items()]
    return {
        "file": "accessori-e-ricambi.md",
        "titolo": f"{AZIENDA} – Accessori e ricambi {LINEA}",
        "sottotitolo": "Listino tecnico 2026",
        "sezioni": [
            ("1. Accessori", [
                accessories,
                f"Il modulo WiFi WM-1 funziona solo con firmware {WM1_FIRMWARE_MIN} o successivo. Nei bollitori BL-200 "
                f"e BL-300 l'anodo di magnesio va controllato ogni {ANODO_ANNI} anni.",
            ]),
            ("2. Ricambi", [
                parts,
                f"I ricambi si ordinano dal portale dei Centri Assistenza e si consegnano in {RICAMBI_CONSEGNA_GIORNI} "
                "giorni lavorativi.",
            ]),
        ],
    }


def sicurezza_r290():
    return {
        "file": "sicurezza-r290.pdf",
        "titolo": f"{AZIENDA} – Sicurezza con il refrigerante R290",
        "sottotitolo": "Istruzioni obbligatorie per installazione e assistenza",
        "sezioni": [
            ("1. Il refrigerante", [
                "L'R290 (propano) è un refrigerante naturale a basso impatto climatico ma infiammabile (classe A3). "
                "Le unità Idra sono sigillate in fabbrica e non richiedono interventi sul circuito per l'installazione.",
            ]),
            ("2. Zona di rispetto", [
                f"Entro {ZONA_RISPETTO_M} m dall'unità non devono esserci aperture verso locali chiusi (finestre, "
                "bocche di ventilazione), tombini, pozzetti o fonti di innesco. L'unità non si installa in locali "
                "chiusi né in nicchie senza ventilazione.",
            ]),
            ("3. Interventi sul circuito", [
                "Gli interventi sul circuito frigorifero sono riservati a tecnici certificati per gli idrocarburi. "
                "Prima di qualsiasi brasatura il circuito va svuotato e bonificato con azoto; usare un rilevatore di "
                "gas per idrocarburi.",
            ]),
        ],
    }


def tutti() -> list[dict]:
    return [
        scheda_tecnica(), manuale_installazione(), manuale_parametri(), codici_errore(), manutenzione_garanzia(),
        note_firmware_23(), note_firmware_24(), bollettino(), accessori_ricambi(), sicurezza_r290(),
    ]
