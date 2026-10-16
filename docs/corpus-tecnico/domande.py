"""
    Benchmark e casi di addestramento del corpus tecnico.

    BENCHMARK: (domanda, risposta attesa, categoria). Categorie, diverse da
    quelle del corpus esteso perché il compito è diverso:
    - parametro: valore, campo o significato di un parametro del CR-2;
    - codice_errore: cosa significa un codice e cosa fare;
    - procedura: come si fa qualcosa (più passaggi o condizioni);
    - confronto: un dato messo a confronto tra modelli;
    - compatibilita: quale accessorio o ricambio va con quale modello;
    - revisione: il firmware 2.4 ha cambiato il valore; vale il più recente;
    - multi_documento: la risposta combina documenti diversi.
    SENZA_RISPOSTA: (domanda, parole che non devono comparire nel corpus).
    CASI: conversazioni per il fine-tuning, mai uguali alle domande del
    benchmark e solo su una parte dei fatti.
"""
from fatti import (
    ACCESSORI, BOLLETTINO, CAVO_CR2_MAX_M, EMAIL_ASSISTENZA, ERRORI, FIRMWARE, GARANZIA, MANUTENZIONE, MODELLI,
    NUMERO_VERDE, PARAMETRI, RESET_MAX_24H, RESET_SECONDI, RICAMBI_CONSEGNA_GIORNI, SPAZI, ZONA_RISPETTO_M,
)

M = MODELLI
F23, F24 = FIRMWARE["2.3"], FIRMWARE["2.4"]
B = BOLLETTINO

BENCHMARK = [
    # --- parametri
    ("Quale parametro regola la curva climatica?", "La curva climatica si regola con il parametro P20 (campo da 1 a 10, predefinito 4).", "parametro"),
    ("Che valore di fabbrica ha la temperatura di mandata in riscaldamento?", "Il parametro P01 ha come valore predefinito 45 °C, con un campo da 25 a 55 °C.", "parametro"),
    ("Fino a che temperatura posso impostare l'acqua calda sanitaria?", "Con il parametro P05 l'acqua calda sanitaria si imposta fino a 60 °C (campo da 40 a 60 °C).", "parametro"),
    ("Come cambio l'indirizzo Modbus dell'unità?", "Con il parametro P30 (campo da 1 a 247, predefinito 1); dopo la modifica serve il riavvio.", "parametro"),
    ("Qual è il codice installatore per entrare nei parametri?", "Il codice installatore è 2580, dal menu Impostazioni › Installatore del CR-2.", "parametro"),
    ("In che giorno parte di default il ciclo antilegionella?", "Il ciclo antilegionella parte di domenica: P08 è impostato di fabbrica a 7.", "parametro"),
    ("A cosa serve P22?", "P22 imposta la velocità del circolatore, da 1 a 3 (predefinito 2).", "parametro"),
    ("Quanto vale l'isteresi dell'acqua calda di fabbrica?", "L'isteresi dell'acqua calda sanitaria (P12) è di 5 K di fabbrica.", "parametro"),
    # --- codici di errore
    ("Cosa significa l'errore E03?", "E03 indica una portata d'acqua insufficiente: è un blocco. Pulire il filtro defangatore, verificare che le valvole siano aperte e sfiatare l'impianto.", "codice_errore"),
    ("L'unità mostra E18, cosa devo controllare?", "E18 è un avviso di tensione di alimentazione fuori tolleranza (±10%): misurare la tensione ai morsetti dell'unità e verificare la sezione dei cavi.", "codice_errore"),
    ("Con E07 posso resettare e ripartire?", "No: E07 indica bassa pressione o possibile perdita di refrigerante. Non va resettato più volte, bisogna chiamare l'assistenza; il circuito R290 lo tocca solo un tecnico certificato per gli idrocarburi.", "codice_errore"),
    ("Che cos'è l'E11?", "E11 è un avviso: lo sbrinamento non è riuscito per tre volte di seguito. Verificare che lo scarico della condensa non sia ghiacciato o ostruito.", "codice_errore"),
    ("E25 sul display: che si fa?", "E25 è un errore della memoria della scheda principale: aggiornare il firmware e, se l'errore resta, sostituire la scheda RC-PCB.", "codice_errore"),
    ("L'E09 blocca la macchina?", "No, E09 è un avviso (comunicazione persa con il CR-2): l'unità riparte da sola. Verificare il cavo schermato tra unità e CR-2.", "codice_errore"),
    ("Che differenza c'è tra un errore di blocco e un avviso?", "Un blocco ferma l'unità finché non viene resettato a mano; un avviso compare sul display ma l'unità riparte da sola quando la condizione scompare.", "codice_errore"),
    ("Come verifico se la sonda NTC1 è guasta?", "Misurando la resistenza della sonda: a 25 °C deve essere di 10 kΩ; se è diversa va sostituita con il ricambio RC-NTC10 (errore E01).", "codice_errore"),
    # --- procedure
    ("Come si resetta un errore di blocco?", f"Tenendo premuti insieme OK e Indietro sul CR-2 per {RESET_SECONDI} secondi. Dopo {RESET_MAX_24H} reset nelle 24 ore lo stesso errore non si resetta più e bisogna chiamare l'assistenza.", "procedura"),
    ("Quali sono i passi del primo avvio?", f"Riempire l'impianto a 1,5 bar a freddo e sfiatare; verificare sul CR-2 la portata minima del modello; impostare la curva climatica P20 e le mandate P01 e P02; se c'è il bollitore impostare P05; compilare il modulo {GARANZIA['modulo_avvio']} e inviarlo a {EMAIL_ASSISTENZA}.", "procedura"),
    ("Come aggiorno il firmware da chiavetta?", "Copiare il file .tvf nella cartella principale di una chiavetta USB FAT32, inserirla nel CR-2 con l'unità in standby e confermare da Installatore › Aggiornamento, senza togliere alimentazione per circa 10 minuti.", "procedura"),
    ("Cosa comprende la manutenzione annuale?", f"Pulizia della batteria esterna, controllo della pressione ({MANUTENZIONE['pressione_min']}–{MANUTENZIONE['pressione_max']} bar a freddo), pulizia del filtro defangatore, serraggio dei morsetti elettrici e prova del ciclo antilegionella.", "procedura"),
    ("Cosa bisogna fare prima di una brasatura sul circuito?", "Svuotare il circuito e bonificarlo con azoto, usando un rilevatore di gas per idrocarburi; l'intervento è riservato a tecnici certificati per gli idrocarburi.", "procedura"),
    ("Come attivo la modalità notturna silenziosa?", "Impostando P15 = 1 e scegliendo con P16 l'ora di inizio e con P17 l'ora di fine (di fabbrica dalle 22 alle 6).", "procedura"),
    ("Come va fatto il collegamento idraulico?", "Installare sul ritorno il filtro defangatore magnetico fornito con l'unità, con le valvole di intercettazione a monte e a valle; con temperature sotto zero e impianti che possono restare fermi usare acqua glicolata.", "procedura"),
    # --- confronti tra modelli
    ("Quale modello Idra è il più silenzioso?", f"L'HP-6, con {M['HP-6']['rumore_db']} dB(A) a 5 m (HP-9 {M['HP-9']['rumore_db']}, HP-12 {M['HP-12']['rumore_db']}).", "confronto"),
    ("Quanto R290 contengono i tre modelli?", f"HP-6 {M['HP-6']['carica_g']} g, HP-9 {M['HP-9']['carica_g']} g, HP-12 {M['HP-12']['carica_g']} g.", "confronto"),
    ("Quale modello ha bisogno della trifase?", "L'HP-12, alimentato a 400 V trifase; HP-6 e HP-9 sono a 230 V monofase.", "confronto"),
    ("Che differenza di peso c'è tra HP-9 e HP-12?", f"L'HP-9 pesa {M['HP-9']['peso_kg']} kg, l'HP-12 {M['HP-12']['peso_kg']} kg.", "confronto"),
    ("Qual è il COP dell'HP-6 rispetto all'HP-12?", f"L'HP-6 ha COP {M['HP-6']['cop']}, l'HP-12 {M['HP-12']['cop']} (A7/W35).", "confronto"),
    ("Che fusibile serve per l'HP-9?", f"Per l'HP-9 è consigliato un fusibile da {M['HP-9']['fusibile']}.", "confronto"),
    ("Gli attacchi idraulici sono uguali su tutti i modelli?", f"No: HP-6 e HP-9 hanno attacchi da {M['HP-6']['attacchi']}, l'HP-12 da {M['HP-12']['attacchi']}.", "confronto"),
    # --- compatibilità
    ("Il bollitore da 300 litri va bene con l'HP-6?", "No, il BL-300 è compatibile solo con HP-9 e HP-12; con l'HP-6 si usa il BL-200.", "compatibilita"),
    ("Quale bollitore posso abbinare all'HP-12?", "Il BL-300, il bollitore da 300 litri.", "compatibilita"),
    ("Il modulo WiFi funziona con il firmware 2.2?", "No, il modulo WM-1 richiede il firmware 2.3 o successivo.", "compatibilita"),
    ("Che ventilatore di ricambio serve per l'HP-12?", "Il ricambio RC-FAN-L.", "compatibilita"),
    ("Il kit idraulico KI-1 si monta su tutti i modelli?", "Sì, il KI-1 è compatibile con HP-6, HP-9 e HP-12.", "compatibilita"),
    # --- revisioni del firmware
    ("A che temperatura arriva il ciclo antilegionella con le impostazioni di fabbrica?", f"Con il firmware 2.4 la temperatura predefinita (P07) è {F24['antilegionella']} °C; con la 2.3 era {F23['antilegionella']} °C.", "revisione"),
    ("Oltre che temperatura di scarico scatta l'E14?", f"Con il firmware 2.4 l'E14 scatta oltre {F24['e14_soglia']} °C (con la 2.3 era {F23['e14_soglia']} °C).", "revisione"),
    ("Di quanto viene limitato il compressore in modalità silenziosa?", f"Con il firmware 2.4 la frequenza massima è limitata al {F24['silenziosa_freq']}% (con la 2.3 all'{F23['silenziosa_freq']}%).", "revisione"),
    ("Posso limitare la potenza massima dell'unità?", "Sì, con il firmware 2.4: il parametro P31 limita la potenza massima da 50 a 100% (predefinito 100%), utile se il contatore ha poca potenza.", "revisione"),
    ("Si può aggiornare il firmware dall'app?", "Sì, dalla versione 2.4 l'aggiornamento si avvia anche dall'app Termoval Home, se l'unità ha il modulo WM-1; altrimenti da chiavetta USB.", "revisione"),
    # --- multi-documento
    ("Ho un E03 su un HP-9: che portata minima devo avere?", f"Su un HP-9 la portata d'acqua deve essere almeno {M['HP-9']['portata_min']} l/h; con E03 pulire il filtro defangatore, aprire le valvole e sfiatare.", "multi_documento"),
    ("E21 su un HP-6: quale ricambio ordino?", "Per l'HP-6 il ventilatore di ricambio è l'RC-FAN-S, da ordinare se il motore non risponde (errore E21).", "multi_documento"),
    (f"Un HP-9 con matricola 2509-0300 dà E01: cosa faccio?", f"La matricola rientra nel bollettino {B['codice']}: sostituire la sonda con il ricambio {B['ricambio']} in garanzia e segnalarlo con il modulo {GARANZIA['modulo_bollettino']}.", "multi_documento"),
    ("L'E09 continua a comparire: quanto può essere lungo il cavo del CR-2?", f"Il cavo schermato tra unità e CR-2 può essere lungo al massimo {CAVO_CR2_MAX_M} m: E09 indica comunicazione persa, da verificare cavo e lunghezza.", "multi_documento"),
    ("Cosa devo fare al primo avvio per avere 5 anni di garanzia sul compressore?", f"Far eseguire il primo avvio da un Centro Assistenza Autorizzato e inviare il modulo {GARANZIA['modulo_avvio']} entro {GARANZIA['registrazione_giorni']} giorni; poi mantenere la manutenzione annuale registrata.", "multi_documento"),
    ("Per un E14 ripetuto chi chiamo e cosa mi chiederanno?", f"L'assistenza di secondo livello, al numero verde {NUMERO_VERDE}: chiederà il numero di matricola e la versione del firmware.", "multi_documento"),
    ("Quanto spazio serve dietro un HP-12 e quanto pesa?", f"Dietro servono almeno {SPAZI['retro']} m liberi; l'HP-12 pesa {M['HP-12']['peso_kg']} kg.", "multi_documento"),
    ("Posso mettere l'unità a 50 cm da una finestra?", f"No: entro {ZONA_RISPETTO_M} m dall'unità non devono esserci aperture verso locali chiusi come finestre, per via del R290 infiammabile.", "multi_documento"),
]

SENZA_RISPOSTA = [
    ("Qual è il prezzo dell'HP-9?", ["prezzo", "euro", "€"]),
    ("Esiste un modello Idra da 16 kW?", ["hp-16", "16 kw"]),
    ("Che significa l'errore E04?", ["e04"]),
    ("Qual è il valore predefinito del parametro P40?", ["p40"]),
    ("Quanto dura la garanzia sul bollitore BL-200?", ["garanzia del bollitore", "garanzia sul bollitore"]),
    ("Qual è la pressione sonora dell'HP-12 in modalità silenziosa?", ["db(a) in modalità silenziosa", "silenziosa: "]),
    ("Come si collega l'unità a un fotovoltaico?", ["fotovoltaico"]),
    ("Ogni quanto va sostituito il circolatore?", ["sostituire il circolatore", "sostituzione del circolatore"]),
    ("Che rendimento ha l'HP-9 a -7 °C?", ["a7/w35 e", "-7 °c", "a-7"]),
    ("Quanto costa il kit idraulico KI-1?", ["costa", "prezzo"]),
    ("Il firmware 2.5 quando esce?", ["2.5"]),
    ("Qual è il codice del ricambio del compressore?", ["rc-comp", "ricambio del compressore"]),
    ("Le unità HP-6 sono interessate dal bollettino BT-08?", ["bt-08"]),
    ("Qual è la portata d'aria del ventilatore dell'HP-6?", ["m³/h", "m3/h", "portata d'aria"]),
    ("Che dimensioni ha l'HP-9 in millimetri?", ["mm", "millimetri"]),
    ("Si può installare l'Idra in una centrale termica interna?", ["centrale termica"]),
    ("Quale glicole consiglia Termoval, etilenico o propilenico?", ["etilenico", "propilenico"]),
    ("Qual è l'interno telefonico del responsabile assistenza?", ["interno", "responsabile assistenza"]),
    ("Il CR-2 ha il sensore di umidità?", ["umidità"]),
    ("Quanti litri ha il vaso di espansione del kit KI-1?", ["litri il vaso", "vaso di espansione da"]),
]

CASI = [
    [("Che campo ha la temperatura di raffrescamento?", "Il parametro P02 va da 7 a 22 °C, con 18 °C di fabbrica.")],
    [("P15 cosa fa?", "P15 attiva (1) o disattiva (0) la modalità silenziosa; di fabbrica è 0.")],
    [("Posso cambiare i parametri con l'unità accesa?", "Sì, da P01 a P22 anche con l'unità in funzione; P30 invece richiede il riavvio.")],
    [("Cosa vuol dire E01?", "E01 è un blocco: la sonda di mandata NTC1 è guasta. Misurarne la resistenza: a 25 °C deve essere 10 kΩ, altrimenti sostituirla (ricambio RC-NTC10).")],
    [("Ho un E05, che controllo?", "E05 è l'alta pressione del circuito frigorifero: verificare la portata d'acqua e la pulizia dello scambiatore; in raffrescamento controllare che la batteria esterna sia libera.")],
    [("E21 cos'è?", "Un blocco per guasto del ventilatore: verificare il connettore del motore e che la ventola giri libera; se il motore non risponde, sostituire il ventilatore.")],
    [("Quante volte posso resettare lo stesso errore?", f"Al massimo {RESET_MAX_24H} volte nelle 24 ore; poi il CR-2 non lo resetta più e serve l'assistenza.")],
    [("Quanto è la potenza dell'HP-9?", f"L'HP-9 ha una potenza termica nominale di {M['HP-9']['potenza_kw']} kW.")],
    [("Il codice prodotto dell'HP-6?", f"È {M['HP-6']['codice']}.")],
    [("Che portata minima ha l'HP-12?", f"Almeno {M['HP-12']['portata_min']} l/h.")],
    [("Quanto pesa l'HP-6?", f"{M['HP-6']['peso_kg']} kg.")],
    [("Fino a che temperatura esterna lavora?", "Da -25 °C a 43 °C di temperatura esterna, con mandata fino a 70 °C.")],
    [("Quanto spazio lascio davanti all'unità?", f"Almeno {SPAZI['fronte']} m davanti, {SPAZI['lati']} m per lato e {SPAZI['sopra']} m sopra.")],
    [("A che altezza da terra va la base?", "Sollevata di almeno 10 cm, per lo scarico della condensa.")],
    [("Che cavo uso per il CR-2?", "Un cavo schermato a due conduttori.")],
    [("Il BL-200 va con l'HP-12?", "No, il BL-200 è compatibile con HP-6 e HP-9; con l'HP-12 si usa il BL-300.")],
    [("Ogni quanto controllo l'anodo del bollitore?", "Ogni 2 anni, sia nel BL-200 sia nel BL-300.")],
    [("In quanto arrivano i ricambi?", f"In {RICAMBI_CONSEGNA_GIORNI} giorni lavorativi, ordinati dal portale dei Centri Assistenza.")],
    [("Il filtro di ricambio che codice ha?", "RC-FLT, filtro defangatore magnetico da 1 pollice.")],
    [("Che ventilatore serve per l'HP-9?", "L'RC-FAN-S, lo stesso dell'HP-6.")],
    [("Quanto dura la garanzia standard?", f"{GARANZIA['base_anni']} anni dalla data di installazione.")],
    [("La garanzia copre il gelo?", "Non i danni da gelo in impianti senza acqua glicolata lasciati senza alimentazione.")],
    [("Che concentrazione di glicole serve?", f"Tra il {MANUTENZIONE['glicole_min']}% e il {MANUTENZIONE['glicole_max']}%, da verificare ogni due anni.")],
    [("A che pressione carico l'impianto?", "A 1,5 bar a freddo al primo avvio; in manutenzione deve stare tra 1,2 e 1,5 bar a freddo.")],
    [("L'R290 è pericoloso?", "È infiammabile (classe A3): servono la zona di rispetto attorno all'unità e tecnici certificati per gli idrocarburi per gli interventi sul circuito.")],
    [("Si può mettere in un garage chiuso?", "No, l'unità non si installa in locali chiusi né in nicchie senza ventilazione.")],
    [("Cosa c'era di nuovo nella 2.3?", "Il supporto del modulo WiFi WM-1 e dell'app Termoval Home, l'antilegionella predefinita a 60 °C e il registro degli ultimi 50 errori.")],
    [("Quanto dura l'aggiornamento del firmware?", "Circa 10 minuti, senza togliere l'alimentazione.")],
    [("Il bollettino BT-07 riguarda l'HP-6?", "No, solo alcune HP-9 con matricola da 2509-0001 a 2509-0450.")],
    [("Il numero verde dell'assistenza?", f"{NUMERO_VERDE}, dal lunedì al venerdì dalle 8 alle 18.")],
    [
        ("Ho un HP-9 in blocco con E03.", "E03 è portata d'acqua insufficiente: pulisci il filtro defangatore, verifica che le valvole siano aperte e sfiata l'impianto."),
        ("Fatto, ma torna. Che portata deve avere?", f"Per l'HP-9 almeno {M['HP-9']['portata_min']} l/h: controlla il valore sul CR-2 e, se è più bassa, verifica anche la velocità del circolatore (P22)."),
    ],
    [
        ("Voglio l'app sul mio impianto.", "Serve il modulo WiFi WM-1, compatibile con tutti i modelli Idra."),
        ("Ho il firmware 2.2.", "Prima va aggiornato: il WM-1 richiede il firmware 2.3 o successivo, da installare con chiavetta USB."),
    ],
]

# Ogni accessorio e codice di errore del registro deve esistere (controllo di coerenza delle domande).
assert "BL-300" in ACCESSORI and "E14" in ERRORI and "P20" in PARAMETRI
