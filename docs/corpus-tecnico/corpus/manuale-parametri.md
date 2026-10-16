# Termoval S.r.l. – Parametri del controllo remoto CR-2

_Edizione per il firmware 2.3 (marzo 2025)_

## 1. Accesso ai parametri

Dal menu principale del CR-2: Impostazioni › Installatore, con il codice installatore 2580. I parametri da P01 a P22 si possono modificare anche con l'unità in funzione; P30 richiede il riavvio.

## 2. Elenco dei parametri

| Parametro | Descrizione | Campo | Predefinito |
|---|---|---|---|
| P01 | temperatura di mandata in riscaldamento | da 25 a 55 °C | 45 °C |
| P02 | temperatura di mandata in raffrescamento | da 7 a 22 °C | 18 °C |
| P05 | temperatura dell'acqua calda sanitaria | da 40 a 60 °C | 50 °C |
| P07 | temperatura del ciclo antilegionella | da 55 a 70 °C | 60 °C |
| P08 | giorno del ciclo antilegionella (1 = lunedì, 7 = domenica) | da 1 a 7 | 7 |
| P12 | isteresi dell'acqua calda sanitaria | da 2 a 10 K | 5 K |
| P15 | modalità silenziosa (0 = disattiva, 1 = attiva) | da 0 a 1 | 0 |
| P16 | ora di inizio della modalità silenziosa | da 0 a 23 | 22 |
| P17 | ora di fine della modalità silenziosa | da 0 a 23 | 6 |
| P20 | curva climatica | da 1 a 10 | 4 |
| P22 | velocità del circolatore | da 1 a 3 | 2 |
| P30 | indirizzo Modbus | da 1 a 247 | 1 |

## 3. Modalità silenziosa

Con P15 = 1, tra l'ora di inizio (P16) e quella di fine (P17) l'unità limita la frequenza massima del compressore all'80% per ridurre il rumore.

## 4. Ciclo antilegionella

Una volta alla settimana, nel giorno impostato in P08, l'acqua del bollitore viene portata alla temperatura di P07 e mantenuta per 30 minuti.
