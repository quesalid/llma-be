"""
    Benchmark e casi di addestramento del corpus esteso.

    BENCHMARK: (domanda, risposta attesa, categoria). Categorie:
    - diretta: un fatto scritto in un punto solo;
    - sigla: la domanda usa la sigla dove il documento usa il nome per esteso,
      o viceversa, oppure chiede il significato di una sigla o di un codice;
    - procedura: come si fa qualcosa (più passaggi o condizioni);
    - multi_documento: la risposta mette insieme fatti di documenti diversi;
    - revisione: la regola è cambiata tra due revisioni; vale la più recente.
    SENZA_RISPOSTA: (domanda, parole che non devono comparire nel corpus).
    CASI: conversazioni per il fine-tuning, mai uguali alle domande del
    benchmark e solo su una parte dei fatti (gli altri restano da recuperare).
"""
from fatti import (
    ACQUISTI, DIREZIONE, FERIE, IT, LEGALE, LOGISTICA, QUALITA, REPARTI, RIMBORSI, SEDI, SICUREZZA, VENDITE,
    persona_email,
)

R = REPARTI
R2 = RIMBORSI["rev2"]

BENCHMARK = [
    # --- dirette
    ("Chi è il vice responsabile del reparto Vendite?", f"Il vice responsabile delle Vendite è {R['vendite']['vice']}.", "diretta"),
    ("Qual è l'interno personale di Francesca Riva?", f"L'interno di Francesca Riva è {R['qualita']['interno_vice']}.", "diretta"),
    ("In quale sede lavora il reparto Logistica?", f"Il reparto Logistica lavora al {SEDI['imola']['nome']}.", "diretta"),
    ("A che piano si trova l'Ufficio Legale?", f"L'Ufficio Legale si trova al {R['ufficio legale']['piano']} della sede di Bologna.", "diretta"),
    ("Che orari fa il reparto IT?", f"Il reparto IT è operativo {R['it']['orario']}, dal lunedì al venerdì.", "diretta"),
    ("Chi è l'amministratore delegato?", f"L'amministratore delegato è {DIREZIONE['ad']}.", "diretta"),
    ("Qual è l'interno della segreteria di direzione?", f"La segreteria di direzione risponde all'interno {DIREZIONE['interno']}.", "diretta"),
    ("In che anno è stata fondata l'azienda?", "L'azienda è stata fondata nel 1987.", "diretta"),
    ("Qual è l'indirizzo del magazzino di Imola?", f"Il magazzino si trova in {SEDI['imola']['indirizzo']}.", "diretta"),
    ("Chi è il capo magazzino?", "Il capo magazzino è Luca Ferraro.", "diretta"),
    ("Chi si occupa delle note spese in Amministrazione?", "Delle note spese si occupa Laura De Luca.", "diretta"),
    ("Qual è l'indirizzo e-mail di Fabio Serra?", f"L'indirizzo è {persona_email('Fabio Serra')}.", "diretta"),
    ("Quanti giorni di ferie all'anno sono previsti?", f"Sono previsti {FERIE['giorni_annui']} giorni lavorativi di ferie all'anno.", "diretta"),
    ("Quante ore di ROL ha un dipendente?", f"Un dipendente ha {FERIE['rol_ore']} ore di ROL all'anno.", "diretta"),
    ("Chi è l'RSPP?", f"L'RSPP è {SICUREZZA['rspp']}, interno {SICUREZZA['interno_rspp']}.", "diretta"),
    ("Qual è il numero da chiamare per un'emergenza in sede?", f"Per un'emergenza si chiama l'interno {SICUREZZA['emergenze']}.", "diretta"),
    ("Per quanti mesi sono garantiti i prodotti?", f"I prodotti sono garantiti {VENDITE['garanzia_mesi']} mesi dalla consegna.", "diretta"),
    ("A che ora passa il corriere a ritirare le spedizioni?", f"Il corriere ritira le spedizioni alle {LOGISTICA['ritiro_corriere']}.", "diretta"),
    ("Quando si fa l'inventario annuale del magazzino?", f"L'inventario si fa {LOGISTICA['inventario']}.", "diretta"),
    ("Quando sono previsti gli audit interni?", f"Gli audit interni si svolgono a {QUALITA['audit']}.", "diretta"),
    ("Quando scade la certificazione ISO 9001?", f"Il rinnovo della ISO 9001 è previsto nel {QUALITA['iso_rinnovo']}.", "diretta"),
    ("Per quanti giorni si conservano i backup?", f"I backup si conservano {IT['backup_giorni']} giorni.", "diretta"),
    ("Qual è il punto di raccolta del magazzino di Imola?", f"Il punto di raccolta di Imola è il {SEDI['imola']['punto_raccolta']}.", "diretta"),
    # --- sigle
    ("Cosa significa CdC?", "CdC significa Centro di Costo.", "sigla"),
    ("Che cos'è Atlas?", "Atlas è il gestionale aziendale (ERP) per ordini, magazzino e contabilità.", "sigla"),
    ("A cosa serve il modulo MOD-QL-03?", "Il MOD-QL-03 serve per la qualifica di un nuovo fornitore.", "sigla"),
    ("Qual è il codice del modulo per la nota spese?", "La nota spese si fa con il modulo MOD-AM-02.", "sigla"),
    ("Entro quanto va aperta una non conformità?", f"Una NC va aperta entro {QUALITA['apertura_nc_ore']} ore con il modulo MOD-QL-07.", "sigla"),
    ("Entro quanti giorni il customer service autorizza un'autorizzazione al reso?", f"La RMA viene autorizzata o respinta entro {VENDITE['rma_giorni']} giorni lavorativi.", "sigla"),
    ("Entro quanto si definisce un'azione correttiva per una NC critica?", f"Per una NC critica la AC va definita entro {QUALITA['ac_critica_giorni']} giorni.", "sigla"),
    ("Cosa sono i DPI obbligatori a Imola?", "Nel magazzino di Imola sono obbligatori scarpe antinfortunistiche, guanti e gilet ad alta visibilità.", "sigla"),
    ("Che cos'è NordicaKey?", "NordicaKey è l'app per il secondo fattore di autenticazione della VPN.", "sigla"),
    ("Dove si registra una richiesta di acquisto?", "La RdA si apre in Atlas, con i dati del modulo MOD-AC-01.", "sigla"),
    ("Entro quanti giorni dall'approvazione viene emesso l'ordine di acquisto?", f"L'OdA viene emesso entro {ACQUISTI['oda_giorni']} giorni lavorativi dall'approvazione.", "sigla"),
    ("Quale modulo si usa per un accordo di riservatezza?", "Per gli accordi di riservatezza si usa il modello MOD-LE-01.", "sigla"),
    # --- procedure
    ("Come chiedo le ferie?", f"Le ferie si chiedono su MyNordica almeno {FERIE['preavviso_rev2']} giorni lavorativi prima; le approva il responsabile del reparto.", "procedura"),
    ("Ho dimenticato la password: cosa faccio?", "Si reimposta da soli su MyNordica; se non funziona si chiama l'interno dell'IT, 107.", "procedura"),
    ("Come apro una richiesta di assistenza informatica?", f"Si scrive a {IT['helpdesk']}; la richiesta riceve una priorità da P1 a P4.", "procedura"),
    ("Cosa devo fare se mi faccio male al lavoro?", "Si segnala subito al preposto e si compila il modulo MOD-SI-02 entro 24 ore.", "procedura"),
    ("Come si qualifica un nuovo fornitore?", f"Il buyer invia alla Qualità il modulo MOD-QL-03; la qualifica richiede circa {ACQUISTI['qualifica_giorni']} giorni lavorativi.", "procedura"),
    ("Come fa un cliente a rendere un prodotto?", f"Chiede il reso entro {VENDITE['reso_giorni']} giorni dalla consegna con il modulo MOD-VE-04 e riceve un numero di RMA.", "procedura"),
    ("Cosa succede quando viene classificata una NC critica?", "Il lotto viene bloccato subito e si avvisa la Direzione Generale.", "procedura"),
    ("Cosa deve fare HR quando arriva un nuovo assunto, per i sistemi informatici?", f"Invia il modulo MOD-IT-01 almeno {IT['account_preavviso']} giorni lavorativi prima dell'assunzione.", "procedura"),
    ("Come mi collego da casa ai sistemi aziendali?", "Con la VPN aziendale, usando l'app NordicaKey come secondo fattore.", "procedura"),
    ("Cosa devo fare se sospetto una violazione di dati personali?", f"La segnali all'Ufficio Legale entro {LEGALE['data_breach_ore']} ore.", "procedura"),
    ("Devo firmare un contratto da 80.000 euro: serve qualcosa?", f"Sì: i contratti oltre {LEGALE['soglia_contratti']} vanno revisionati dall'Ufficio Legale prima della firma.", "procedura"),
    ("Quanto tempo ha l'IT per prendere in carico un blocco di Atlas per tutta l'azienda?", f"È una richiesta P1: presa in carico entro {IT['priorita']['P1']}.", "procedura"),
    # --- multi-documento
    ("Una richiesta di acquisto da 5.000 euro chi la deve approvare?", "Il responsabile del reparto richiedente e la responsabile Acquisti, Laura Bianchi.", "multi_documento"),
    ("Chi approva una RdA da 40.000 euro?", f"Il responsabile del reparto richiedente, la responsabile Acquisti Laura Bianchi e l'amministratore delegato {DIREZIONE['ad']}.", "multi_documento"),
    ("A chi va inviato il MOD-QL-03 e a che interno lo chiamo?", "Al reparto Qualità di Paolo Neri, interno 104.", "multi_documento"),
    ("Chi sostituisce la responsabile IT quando è assente e come lo contatto?", f"La sostituisce {R['it']['vice']}, interno {R['it']['interno_vice']}.", "multi_documento"),
    ("Un cliente vuole uno sconto del 15%: chi lo può concedere e qual è il suo interno?", "Serve il responsabile Vendite, Marco Rossi, interno 102.", "multi_documento"),
    ("Chi si occupa del controllo della merce in arrivo soggetta a verifica?", "Il controllo accettazione del reparto Qualità, con Sofia Bruno.", "multi_documento"),
    ("Per ferie di tre settimane chi deve approvare oltre al mio responsabile?", "Anche la responsabile Risorse Umane, Sara Gallo.", "multi_documento"),
    ("Un reso per difetto cosa genera oltre alla RMA, e quale modulo si usa?", "Genera anche una NC verso la Qualità, che si apre con il modulo MOD-QL-07.", "multi_documento"),
    ("Chi controlla la mia nota spese dopo il mio responsabile, e chi se ne occupa?", "La controlla l'Amministrazione: se ne occupa Laura De Luca.", "multi_documento"),
    ("Una NC critica va comunicata alla Direzione: a che interno la chiamo?", f"Alla segreteria di direzione, interno {DIREZIONE['interno']}.", "multi_documento"),
    ("Chi è il buyer per i componenti elettronici e a quale reparto appartiene?", "È Marco Gatti, del reparto Acquisti di Laura Bianchi.", "multi_documento"),
    ("Paolo Barbieri in che città lavora?", "Lavora all'ufficio commerciale di Milano.", "multi_documento"),
    # --- revisioni
    ("Quanto viene rimborsato un chilometro con l'auto propria?", f"Il rimborso chilometrico è di {R2['km']} al chilometro.", "revisione"),
    ("Qual è il massimale per un pasto in trasferta?", f"Il massimale è di {R2['pasto']} a pasto.", "revisione"),
    ("Entro quanti giorni devo presentare la nota spese?", f"Entro {R2['giorni']} giorni dalla spesa.", "revisione"),
    ("Quando vengono pagati i rimborsi spese?", "Con lo stipendio del mese successivo.", "revisione"),
    ("Con quanto preavviso vanno chieste le ferie?", f"Almeno {FERIE['preavviso_rev2']} giorni lavorativi prima.", "revisione"),
    ("Posso sostenere una spesa di 700 euro e chiederne il rimborso dopo?", f"No: le spese oltre {R2['preventiva']} richiedono l'approvazione preventiva del responsabile.", "revisione"),
    ("Qual è il massimale per un albergo all'estero?", f"Il massimale è di {R2['hotel_estero']} a notte.", "revisione"),
]

SENZA_RISPOSTA = [
    ("Qual è il massimale per un pasto all'estero?", ["pasto all'estero", "pasti all'estero"]),
    ("Chi è il vice dell'amministratore delegato?", ["vice dell'amministratore", "vice amministratore", "vicedirettore"]),
    ("Qual è l'interno di Elisa Fontana?", ["elisa fontana, interno", "fontana (interno"]),
    ("Qual è il numero di cellulare di Davide Russo?", ["cellulare"]),
    ("Quando scade la certificazione ISO 14001?", ["14001"]),
    ("Quanto tempo ha l'IT per una richiesta P5?", ["p5"]),
    ("Quante ore dura la formazione specifica per il rischio alto?", ["rischio alto"]),
    ("Che orari fa l'ufficio commerciale di Milano?", ["milano è aperto", "milano è operativo", "orari dell'ufficio di milano"]),
    ("Qual è il codice del modulo per chiedere gli straordinari?", ["straordinari"]),
    ("Quanti dipendenti ha l'azienda?", ["dipendenti in totale", "conta circa", "organico di"]),
    ("Qual è la partita IVA di Nordica Componenti?", ["partita iva", "p. iva", "p.iva"]),
    ("Chi è il medico competente?", ["medico competente"]),
    ("Qual è il massimale per il taxi?", ["taxi"]),
    ("Quante ore di ROL spettano ai dipendenti part-time?", ["part-time", "part time"]),
    ("In quali giorni l'azienda chiude per Natale?", ["natale", "natalizia"]),
    ("Qual è il fatturato dell'azienda?", ["fatturato"]),
    ("Chi ha fondato Nordica Componenti?", ["fondata da", "fondatore", "fondatori"]),
    ("Qual è la password del Wi-Fi per gli ospiti?", ["wi-fi", "wifi"]),
    ("Qual è l'interno del medico aziendale?", ["medico"]),
    ("Chi approva le note spese dell'amministratore delegato?", ["note spese dell'amministratore", "spese dell'amministratore delegato"]),
    ("Entro quanti giorni va pagata una fattura di un fornitore?", ["pagamento dei fornitori", "fatture dei fornitori si pagano", "pagamento fornitori"]),
    ("Qual è il budget annuale per la formazione?", ["budget"]),
    ("Qual è il codice del modulo per richiedere un nuovo computer?", ["nuovo computer", "richiesta di pc", "nuovo pc"]),
    ("Chi è il responsabile del reparto Marketing?", ["marketing"]),
    ("Quanti posti auto ha il parcheggio nord?", ["posti auto"]),
]

# Casi per il fine-tuning: domande come le farebbero i colleghi, risposte nello
# stile dell'assistente. Coprono una parte dei fatti, con formulazioni diverse
# da quelle del benchmark.
CASI = [
    [("Chi dirige gli acquisti?", f"Il reparto Acquisti è diretto da {R['acquisti']['responsabile']}, interno {R['acquisti']['interno']}.")],
    [("Mi serve parlare con il vice degli acquisti.", f"Il vice responsabile Acquisti è {R['acquisti']['vice']}, interno {R['acquisti']['interno_vice']}.")],
    [("Chi sostituisce Marco Rossi quando non c'è?", f"Lo sostituisce {R['vendite']['vice']}, interno {R['vendite']['interno_vice']}.")],
    [("Il vice della logistica chi è?", f"È {R['logistica']['vice']}, interno {R['logistica']['interno_vice']}.")],
    [("Chi fa le veci di Sara Gallo?", f"La vice responsabile delle Risorse Umane è {R['risorse umane']['vice']}, interno {R['risorse umane']['interno_vice']}.")],
    [("A che piano sono le Risorse Umane?", f"Le Risorse Umane sono al {R['risorse umane']['piano']} della sede di Bologna.")],
    [("Fino a che ora posso chiamare la logistica?", f"La Logistica è operativa {R['logistica']['orario']}.")],
    [("Dove si trova la sede di Bologna?", f"La sede di Bologna è in {SEDI['bologna']['indirizzo']}.")],
    [("L'ufficio di Milano a cosa serve?", f"È l'{SEDI['milano']['funzione']}.")],
    [("Chi pianifica le spedizioni?", "Le spedizioni le pianifica Irene Galli, del reparto Logistica.")],
    [("Chi fa gli audit interni?", "L'auditor interno è Giorgio Mancini, del reparto Qualità.")],
    [("Chi segue la formazione del personale?", "La formazione la segue Valentina Leone, delle Risorse Umane.")],
    [("Chi è il sistemista?", "Il sistemista è Nicola Testa, del reparto IT.")],
    [("Chi si occupa dei contratti commerciali in legale?", "Se ne occupa Tommaso Rinaldi, dell'Ufficio Legale.")],
    [("Qual è la mail di Laura Bianchi?", f"È {persona_email('Laura Bianchi')}.")],
    [("Cosa vuol dire DDT?", "DDT significa Documento di Trasporto.")],
    [("Cos'è MyNordica?", "MyNordica è il portale dei dipendenti per ferie, permessi, note spese e cedolini.")],
    [("Cosa significa OdA?", "OdA significa Ordine di Acquisto.")],
    [("Cosa vuol dire RSPP?", "RSPP significa Responsabile del Servizio di Prevenzione e Protezione.")],
    [("Il MOD-HR-05 a cosa serve?", "È la richiesta ferie su carta, per chi non può usare MyNordica.")],
    [("Fino a che importo una RdA la approva solo il mio responsabile?", f"Fino a {ACQUISTI['soglia_reparto']}, IVA esclusa.")],
    [("Il mio fornitore non è nell'albo: posso ordinare lo stesso?", "No: prima va qualificato dal reparto Qualità con il modulo MOD-QL-03.")],
    [("Con che modulo si apre una NC?", "Con il modulo MOD-QL-07.")],
    [("Come viene classificata una NC?", f"La Qualità la classifica entro {QUALITA['classificazione_giorni']} giorni lavorativi come minore, maggiore o critica.")],
    [("Quanti caratteri deve avere la password?", f"Almeno {IT['password_caratteri']} caratteri; scade ogni {IT['password_giorni']} giorni.")],
    [("A che ora parte il backup?", f"Il backup dei server parte ogni notte alle {IT['backup_ora']}.")],
    [("Una richiesta P3 entro quando viene presa in carico?", f"Entro {IT['priorita']['P3']}.")],
    [("Dove ci raduniamo a Bologna se suona l'allarme?", f"Al {SEDI['bologna']['punto_raccolta']}.")],
    [("Quanto dura la formazione generale sulla sicurezza?", f"{SICUREZZA['formazione_generale']} ore.")],
    [("Posso guidare il muletto in magazzino?", "Solo se hai il patentino per i carrelli elevatori.")],
    [("Quali sono le condizioni di pagamento standard per i clienti?", f"Il pagamento standard è a {VENDITE['pagamento']}.")],
    [("Fino a quanto sconto può dare un commerciale?", f"Fino al {VENDITE['sconto_commerciale']} sul listino.")],
    [("Chi paga la spedizione di un reso?", "Il cliente, salvo che il prodotto sia difettoso.")],
    [("A che ora apre il ricevimento merci?", f"Il ricevimento merci è aperto {LOGISTICA['ricevimento']}.")],
    [("Quando chiude l'azienda d'estate?", f"Nel 2026 l'azienda resta chiusa {FERIE['chiusura_estiva']}.")],
    [("Se sono malato entro quando mando il certificato?", f"Il numero del certificato va comunicato alle Risorse Umane entro {FERIE['certificato_giorni']} giorni.")],
    [("Quanto mi rimborsano a notte per un hotel in Italia?", f"Fino a {R2['hotel_italia']} a notte.")],
    [("Chi approva la mia nota spese?", "Il responsabile del tuo reparto; poi la controlla l'Amministrazione.")],
    # più turni
    [("Chi è il responsabile della qualità?", f"Il responsabile Qualità è {R['qualita']['responsabile']}, interno {R['qualita']['interno']}."),
     ("E se non c'è?", f"Lo sostituisce {R['qualita']['vice']}, interno {R['qualita']['interno_vice']}.")],
    [("Devo comprare un software da 900 euro.", f"Apri una RdA in Atlas: fino a {ACQUISTI['soglia_reparto']} basta l'approvazione del tuo responsabile."),
     ("E poi?", f"Dopo l'approvazione gli Acquisti emettono l'OdA entro {ACQUISTI['oda_giorni']} giorni lavorativi.")],
    [("Chi dirige l'amministrazione?", f"Il responsabile Amministrazione è {R['amministrazione']['responsabile']}, interno {R['amministrazione']['interno']}."),
     ("E la sua vice?", f"È {R['amministrazione']['vice']}, interno {R['amministrazione']['interno_vice']}.")],
]

# --- Domande sui documenti aggiunti (catalogo, regolamento, onboarding,
# ordini, codice etico, Atlas, formazione, comunicazioni).
from fatti import ATLAS, ETICA, ONBOARDING, ORDINI, PRODOTTI, REGOLAMENTO, SPEDIZIONI  # noqa: E402

P = {p["serie"]: p for p in PRODOTTI}

BENCHMARK += [
    ("Quali sono i tempi di consegna dei motoriduttori?", f"I motoriduttori si consegnano in {P['MR']['consegna']} giorni lavorativi dall'ordine.", "diretta"),
    ("Qual è l'ordine minimo per i sensori di posizione?", f"L'ordine minimo è di {P['SP']['minimo']} pezzi.", "diretta"),
    ("Che grado di protezione hanno gli attuatori lineari?", f"Gli attuatori lineari hanno grado di protezione {P['AL']['protezione']}.", "diretta"),
    ("Chi è il referente commerciale dei motoriduttori?", f"Il referente è {P['MR']['referente']}.", "diretta"),
    ("Quanto vale un buono pasto?", f"Un buono pasto vale {REGOLAMENTO['buono_pasto']}.", "diretta"),
    ("Fino a che ora posso entrare al mattino?", "L'ingresso è flessibile tra le 8:00 e le 9:30.", "diretta"),
    ("Quanto dura il periodo di prova?", f"Il periodo di prova dura {ONBOARDING['prova_mesi']} mesi.", "diretta"),
    ("Qual è il valore massimo di un regalo che posso accettare?", f"Al massimo {ETICA['regali_max']}.", "diretta"),
    ("Dopo quanto tempo di inattività si chiude la sessione di Atlas?", f"Dopo {ATLAS['sessione_minuti']} minuti di inattività.", "diretta"),
    ("Con quale transazione apro una richiesta di acquisto in Atlas?", "Con la transazione ACQ-01.", "sigla"),
    ("Cosa trovo nel menu MAG?", "Il menu MAG è il magazzino: ricevimenti, giacenze, spedizioni e DDT.", "sigla"),
    ("Come controllo le giacenze nel gestionale?", "Con la transazione MAG-03 di Atlas.", "sigla"),
    ("Come si prenota un'auto aziendale?", "Su MyNordica, almeno 2 giorni lavorativi prima.", "procedura"),
    ("Come segnalo una violazione del codice etico?", f"Scrivendo a {ETICA['canale_segnalazioni']}, anche in forma anonima.", "procedura"),
    ("Ho perso il badge: cosa faccio?", "Lo segnali subito alla reception, che ne emette uno provvisorio.", "procedura"),
    ("Entro quanto il cliente riceve la conferma d'ordine?", f"Entro {ORDINI['conferma_giorni']} giorni lavorativi dalla ricezione dell'ordine.", "procedura"),
    ("Un cliente può cambiare un ordine già confermato?", "Sì, entro 48 ore dalla conferma; dopo va concordato con il responsabile Vendite.", "procedura"),
    ("Quanto tempo serve per consegnare attuatori lineari personalizzati?", f"{P['AL']['consegna'] + 10} giorni lavorativi: {P['AL']['consegna']} di consegna standard più 10 per la personalizzazione.", "multi_documento"),
    ("Chi prenota i corsi obbligatori sulla sicurezza e in che reparto lavora?", "Valentina Leone, delle Risorse Umane.", "multi_documento"),
    ("Chi riceve le segnalazioni sul codice etico e a che interno risponde?", "Andrea Marino, responsabile dell'Ufficio Legale, interno 108.", "multi_documento"),
    ("Chi accoglie i nuovi assunti il primo giorno e qual è il suo interno?", f"{ONBOARDING['accoglienza']}, interno {REPARTI['risorse umane']['interno_vice']}.", "multi_documento"),
    ("Perché un ordine di un cliente può restare bloccato, e chi dirige il reparto che lo sblocca?", "Se il cliente ha fatture scadute da oltre 30 giorni; lo sblocca l'Amministrazione, diretta da Luca Conti.", "multi_documento"),
    ("Da quando Fabio Serra è vice responsabile IT, e chi c'era prima?", "Dal 1° gennaio 2026; prima era Nicola Testa.", "revisione"),
    ("Quanti giorni a settimana si può lavorare da remoto?", f"Fino a {REGOLAMENTO['remoto_giorni']} giorni alla settimana, d'accordo con il responsabile.", "revisione"),
    ("Da che ora risponde il customer service?", "Dalle 8:00, dal 1° marzo 2026.", "revisione"),
    ("Quanto costa una spedizione urgente?", f"Una spedizione urgente costa {SPEDIZIONI['costo_urgente']} in più.", "revisione"),
    ("Entro che ora deve essere pronto un ordine urgente per partire in giornata?", "Entro le 14:00.", "revisione"),
]

SENZA_RISPOSTA += [
    ("Qual è il prezzo di listino dell'attuatore AL-250?", ["prezzo dell'al-250", "al-250 costa", "listino prezzi"]),
    ("Chi è il presidente del Consiglio di amministrazione?", ["presidente"]),
    ("Con quale transazione di Atlas si registrano le presenze?", ["presenze in atlas", "transazione per le presenze"]),
    ("Quanto dura il corso di primo soccorso?", ["primo soccorso"]),
    ("Qual è il consumo elettrico dei motoriduttori?", ["consumo"]),
]

CASI += [
    [("Che alimentazione hanno i sensori SP?", f"I sensori di posizione si alimentano {P['SP']['tensione']}.")],
    [("Quanto tempo ci vuole per i kit ricambi?", f"I kit ricambi si consegnano in {P['KR']['consegna']} giorni lavorativi.")],
    [("Chi segue i clienti per gli attuatori lineari?", f"Il referente commerciale è {P['AL']['referente']}.")],
    [("Quanto dura la pausa pranzo minima?", f"Almeno {REGOLAMENTO['pausa_minima']}.")],
    [("Il buono pasto spetta anche da remoto?", f"Sì, per ogni giornata con almeno {REGOLAMENTO['buono_ore']} ore di lavoro, anche da remoto.")],
    [("Chi controlla il fido dei clienti?", "Lo controlla l'Amministrazione prima della conferma d'ordine.")],
    [("Con che transazione inserisco un ordine cliente?", "Con la transazione VEN-02 di Atlas.")],
    [("Dove scrivo per segnalare un comportamento scorretto?", f"A {ETICA['canale_segnalazioni']}, anche in forma anonima.")],
    [("Quanto dura il corso per il patentino del muletto?", "Il corso carrelli elevatori dura 12 ore e si tiene ad aprile.")],
    [("Entro quando vengono controllati i resi in magazzino?", f"Entro {SPEDIZIONI['controllo_resi_giorni']} giorni lavorativi dal ricevimento.")],
    [("Quanto ci mette una spedizione standard in Italia?", f"{SPEDIZIONI['standard']}.")],
]
