"""
    Registro dei fatti del corpus tecnico di Termoval S.r.l. (produttore
    fittizio di pompe di calore, a scopo di test). È l'unica fonte di
    modelli, parametri, codici, soglie e scadenze: documenti, casi di
    addestramento e benchmark sono generati da qui (genera_corpus.py), così
    restano coerenti e ogni risposta attesa è verificabile sul testo.

    Dominio volutamente diverso dal corpus esteso (organizzazione di
    un'azienda): documentazione tecnica per installatori e centri
    assistenza, con tabelle di parametri, codici di errore, confronti tra
    modelli, compatibilità e note di rilascio del firmware.
"""

AZIENDA = "Termoval S.r.l."
LINEA = "Idra"
EMAIL_ASSISTENZA = "assistenza@termoval.it"
NUMERO_VERDE = "800 112 233"
ORARIO_ASSISTENZA = "dal lunedì al venerdì, dalle 8 alle 18"
APP = "Termoval Home"

# Modelli della linea Idra: pompe di calore aria-acqua monoblocco a R290.
MODELLI = {
    "HP-6": {"codice": "TV-HP06", "potenza_kw": 6, "cop": "4,7", "carica_g": 650, "alimentazione": "230 V monofase",
             "fusibile": "16 A", "peso_kg": 78, "rumore_db": 38, "portata_min": 650, "attacchi": "1 pollice",
             "ventilatore": "RC-FAN-S"},
    "HP-9": {"codice": "TV-HP09", "potenza_kw": 9, "cop": "4,6", "carica_g": 900, "alimentazione": "230 V monofase",
             "fusibile": "20 A", "peso_kg": 96, "rumore_db": 40, "portata_min": 950, "attacchi": "1 pollice",
             "ventilatore": "RC-FAN-S"},
    "HP-12": {"codice": "TV-HP12", "potenza_kw": 12, "cop": "4,5", "carica_g": 1250, "alimentazione": "400 V trifase",
              "fusibile": "16 A", "peso_kg": 128, "rumore_db": 43, "portata_min": 1300, "attacchi": "1 pollice e 1/4",
              "ventilatore": "RC-FAN-L"},
}
TEMPERATURA_ESTERNA_MIN = -25
TEMPERATURA_ESTERNA_MAX = 43
MANDATA_MAX = 70

# Spazi minimi di installazione (metri) e zona di rispetto del R290.
SPAZI = {"fronte": "1,5", "retro": "0,3", "lati": "0,5", "sopra": "1"}
ZONA_RISPETTO_M = 1
CAVO_CR2_MAX_M = 50

# Parametri del controllo remoto CR-2: (descrizione, campo, predefinito, unità).
# P07 e P31 cambiano con il firmware 2.4 (vedi FIRMWARE).
PARAMETRI = {
    "P01": ("temperatura di mandata in riscaldamento", "25–55", "45", "°C"),
    "P02": ("temperatura di mandata in raffrescamento", "7–22", "18", "°C"),
    "P05": ("temperatura dell'acqua calda sanitaria", "40–60", "50", "°C"),
    "P07": ("temperatura del ciclo antilegionella", "60–70", "65", "°C"),
    "P08": ("giorno del ciclo antilegionella (1 = lunedì, 7 = domenica)", "1–7", "7", ""),
    "P12": ("isteresi dell'acqua calda sanitaria", "2–10", "5", "K"),
    "P15": ("modalità silenziosa (0 = disattiva, 1 = attiva)", "0–1", "0", ""),
    "P16": ("ora di inizio della modalità silenziosa", "0–23", "22", ""),
    "P17": ("ora di fine della modalità silenziosa", "0–23", "6", ""),
    "P20": ("curva climatica", "1–10", "4", ""),
    "P22": ("velocità del circolatore", "1–3", "2", ""),
    "P30": ("indirizzo Modbus", "1–247", "1", ""),
    "P31": ("limitazione della potenza massima", "50–100", "100", "%"),
}

# Codici di errore: (descrizione, tipo, causa e rimedio, ricambio o None).
# "blocco": l'unità si ferma fino al reset manuale; "avviso": riparte da sola.
ERRORI = {
    "E01": ("sonda di mandata NTC1 guasta", "blocco",
            "misurare la resistenza della sonda: a 25 °C deve essere di 10 kΩ; se è diversa sostituirla", "RC-NTC10"),
    "E03": ("portata d'acqua insufficiente", "blocco",
            "pulire il filtro defangatore, verificare che le valvole siano aperte e sfiatare l'impianto; la portata "
            "deve essere almeno quella minima del modello indicata nella scheda tecnica", None),
    "E05": ("alta pressione del circuito frigorifero", "blocco",
            "verificare la portata d'acqua e la pulizia dello scambiatore; con l'impianto in raffrescamento "
            "controllare che la batteria esterna sia libera", None),
    "E07": ("bassa pressione o possibile perdita di refrigerante", "blocco",
            "non resettare più volte: chiamare l'assistenza; l'intervento sul circuito R290 è riservato a tecnici "
            "certificati per gli idrocarburi", None),
    "E09": ("comunicazione persa con il controllo remoto CR-2", "avviso",
            "verificare il cavo schermato tra unità e CR-2 e la sua lunghezza", None),
    "E11": ("sbrinamento non riuscito per tre volte di seguito", "avviso",
            "verificare che lo scarico della condensa non sia ghiacciato o ostruito", None),
    "E14": ("temperatura di scarico del compressore troppo alta", "blocco",
            "verificare la carica di refrigerante e la portata d'acqua; se si ripete, intervento di secondo "
            "livello dell'assistenza", None),
    "E18": ("tensione di alimentazione fuori tolleranza (±10%)", "avviso",
            "misurare la tensione ai morsetti dell'unità e verificare la sezione dei cavi", None),
    "E21": ("guasto del ventilatore", "blocco",
            "verificare il connettore del motore e che la ventola giri libera; se il motore non risponde sostituire il "
            "ventilatore", "ventilatore"),
    "E25": ("errore della memoria della scheda principale", "blocco",
            "aggiornare il firmware; se l'errore resta sostituire la scheda", "RC-PCB"),
}
RESET_SECONDI = 5
RESET_MAX_24H = 3

RICAMBI = {
    "RC-NTC10": "sonda NTC 10 kΩ per mandata e ritorno",
    "RC-FAN-S": "ventilatore per HP-6 e HP-9",
    "RC-FAN-L": "ventilatore per HP-12",
    "RC-PCB": "scheda elettronica principale",
    "RC-FLT": "filtro defangatore magnetico da 1 pollice",
    "RC-PUMP": "circolatore a velocità variabile",
}
RICAMBI_CONSEGNA_GIORNI = 3

# Accessori e compatibilità.
ACCESSORI = {
    "BL-200": {"descrizione": "bollitore per acqua calda sanitaria da 200 litri", "modelli": ["HP-6", "HP-9"]},
    "BL-300": {"descrizione": "bollitore per acqua calda sanitaria da 300 litri", "modelli": ["HP-9", "HP-12"]},
    "KI-1": {"descrizione": "kit idraulico con valvola deviatrice e vaso di espansione", "modelli": ["HP-6", "HP-9", "HP-12"]},
    "CR-2": {"descrizione": "controllo remoto con display, fornito di serie", "modelli": ["HP-6", "HP-9", "HP-12"]},
    "WM-1": {"descrizione": "modulo WiFi per l'app Termoval Home", "modelli": ["HP-6", "HP-9", "HP-12"]},
}
WM1_FIRMWARE_MIN = "2.3"
ANODO_ANNI = 2

MANUTENZIONE = {
    "pressione_min": "1,2",
    "pressione_max": "1,5",
    "glicole_min": 25,
    "glicole_max": 30,
}

GARANZIA = {
    "base_anni": 2,
    "compressore_anni": 5,
    "registrazione_giorni": 30,
    "modulo_avvio": "MA-01",
    "modulo_bollettino": "MA-03",
}

# Note di rilascio: cosa cambia dalla 2.3 (marzo 2025) alla 2.4 (febbraio 2026).
FIRMWARE = {
    "2.3": {"data": "marzo 2025", "antilegionella": 60, "e14_soglia": 110, "silenziosa_freq": 80},
    "2.4": {"data": "febbraio 2026", "antilegionella": 65, "e14_soglia": 115, "silenziosa_freq": 70},
}
FIRMWARE_FILE = ".tvf"

# Bollettino tecnico BT-07: sonde NTC1 di un lotto difettoso su alcune HP-9.
BOLLETTINO = {
    "codice": "BT-07",
    "data": "aprile 2026",
    "modello": "HP-9",
    "serie_da": "2509-0001",
    "serie_a": "2509-0450",
    "ricambio": "RC-NTC10 revisione B",
}
