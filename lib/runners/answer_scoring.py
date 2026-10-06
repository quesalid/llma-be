"""
    Punteggio delle risposte della valutazione, senza giudice LLM.

    Contano le parole della risposta attesa che la domanda non contiene già
    (in "Chi dirige l'IT?" -> "L'IT è diretto da Elena Ricci" il dato è
    "Elena Ricci", non "IT"), e tra queste soprattutto i dati critici: numeri
    e nomi propri. Una risposta con la struttura giusta ma il dato sbagliato
    ("… diretto da Luca Conti") deve risultare sbagliata: un confronto su
    tutte le parole la darebbe per buona, perché metà coincidono.

    Va bene per risposte fattuali brevi; per risposte lunghe o parafrasate
    servirà un giudice LLM (il teacher).
"""
import re
import string
import unicodedata

# Senza dati critici: quota delle parole informative che deve comparire.
CORRECT_KEY_RECALL = 0.6
CALIBRATION_BINS = 5

_PUNCTUATION = str.maketrans({c: " " for c in string.punctuation + "«»“”‘’"})
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
# Parole frequenti che non portano informazione.
_STOPWORDS = {
    "il", "lo", "la", "i", "gli", "le", "l", "un", "uno", "una", "di", "a", "da", "in", "con", "su", "per",
    "tra", "fra", "e", "o", "è", "del", "dello", "della", "dei", "degli", "delle", "al", "allo", "alla",
    "ai", "agli", "alle", "dal", "nel", "nella", "sul", "sulla", "che", "the", "an", "of", "to", "is",
    "and", "or", "on", "for",
}


def normalize_tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text.lower()).translate(_PUNCTUATION)
    # "L'interno" -> "l", "interno": l'apostrofo è già diventato uno spazio.
    return [token for token in text.split() if token not in _STOPWORDS]


def critical_tokens(reference: str) -> set[str]:
    """Numeri e nomi propri della risposta attesa (parole con cifre, o con
    la maiuscola quando non sono a inizio frase)."""
    sentence_starts = set()
    for sentence in _SENTENCE_END.split(reference.strip()):
        words = sentence.translate(_PUNCTUATION).split()
        if words:
            sentence_starts.add(words[0])
    critical = set()
    for word in reference.translate(_PUNCTUATION).split():
        if any(c.isdigit() for c in word) or (word[:1].isupper() and word not in sentence_starts):
            critical.update(normalize_tokens(word))
    return critical


def answer_score(prediction: str, reference: str, question: str = "") -> float:
    """Da 0 a 1: quota dei dati critici (o, se non ce ne sono, delle parole
    informative) della risposta attesa presenti nella risposta generata."""
    already_asked = set(normalize_tokens(question))
    key = [t for t in normalize_tokens(reference) if t not in already_asked]
    critical = critical_tokens(reference) - already_asked
    target = critical or set(key)
    if not target:
        return 1.0
    predicted = set(normalize_tokens(prediction))
    return len(target & predicted) / len(target)


def is_correct(prediction: str, reference: str, question: str = "") -> bool:
    score = answer_score(prediction, reference, question)
    already_asked = set(normalize_tokens(question))
    if critical_tokens(reference) - already_asked:
        return score == 1.0  # tutti i dati critici, nessuno escluso
    return score >= CORRECT_KEY_RECALL


def win_rate(system_scores: list[float], baseline_scores: list[float]) -> float:
    """Quota di domande in cui il sistema batte la baseline (pareggio = mezzo punto)."""
    wins = sum(1.0 if s > b else 0.5 if s == b else 0.0 for s, b in zip(system_scores, baseline_scores))
    return wins / len(system_scores)


def expected_calibration_error(confidences: list[float], correct: list[bool], bins: int = CALIBRATION_BINS) -> float:
    """Distanza media (pesata) tra quanto il modello è sicuro e quanto ha
    ragione: 0 = sicurezza perfettamente calibrata."""
    total = len(confidences)
    error = 0.0
    for b in range(bins):
        low, high = b / bins, (b + 1) / bins
        members = [i for i, c in enumerate(confidences) if low <= c < high or (b == bins - 1 and c == 1.0)]
        if not members:
            continue
        avg_confidence = sum(confidences[i] for i in members) / len(members)
        accuracy = sum(correct[i] for i in members) / len(members)
        error += len(members) / total * abs(avg_confidence - accuracy)
    return error
