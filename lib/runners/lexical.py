"""
    Ricerca per parole chiave (BM25) per la ricerca ibrida del RAG: affianca
    la similarità tra embedding, che coglie il significato ma può perdere i
    termini esatti ("password", "gestionale", un codice, un nome).

    Modulo autonomo (solo libreria standard): lo usano sia la pipeline
    (lib.runners.rag_index) sia il server del pacchetto di deployment, in cui
    viene copiato così com'è. L'indice si costruisce al caricamento dai testi
    dei brani: per i corpus di una pipeline bastano millisecondi.
"""
import math
import re
import unicodedata
from collections import Counter

# Parole troppo comuni per distinguere un brano dall'altro (italiano e
# inglese): l'idf le penalizzerebbe comunque, ma su corpus piccoli non basta.
STOPWORDS = frozenset(
    """
    a ad al alla alle allo ai agli all che chi ci con cui da dal dalla dalle dai dagli del della delle dei degli
    dello di e ed è gli ha hanno ho i il in la le lo l loro ma mi mio mia ne nel nella nelle nei negli non o per
    però più quale quali quando questo questa questi queste quello quella se si sia sono su sua suo sul sulla
    tra un una uno un' come cosa dove devo posso può fa fare essere
    the of and or to in on at for is are be by with what who how which
    """.split()
)
# Fusione dei ranking (Reciprocal Rank Fusion): costante standard.
RRF_K = 60
_WORD = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Parole in minuscolo, senza accenti e senza parole comuni; un suffisso
    elementare unisce singolare e plurale ("reparto"/"reparti")."""
    normalized = unicodedata.normalize("NFKD", text.lower())
    normalized = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    return [_stem(w) for w in _WORD.findall(normalized) if w not in STOPWORDS and (len(w) > 1 or w.isdigit())]


def _stem(word: str) -> str:
    if word.isdigit() or len(word) <= 4:
        return word
    return word[:-1] if word[-1] in "aeios" else word


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(text)) for text in texts]
        self.lengths = [sum(doc.values()) for doc in self.docs]
        self.average = (sum(self.lengths) / len(self.lengths)) if self.docs else 0.0
        frequency = Counter(term for doc in self.docs for term in doc)
        n = len(self.docs)
        self.idf = {term: math.log(1 + (n - f + 0.5) / (f + 0.5)) for term, f in frequency.items()}

    def scores(self, query: str) -> list[float]:
        terms = [t for t in set(tokenize(query)) if t in self.idf]
        result = []
        for doc, length in zip(self.docs, self.lengths):
            score = 0.0
            for term in terms:
                tf = doc.get(term, 0)
                if tf:
                    norm = tf + self.k1 * (1 - self.b + self.b * length / (self.average or 1))
                    score += self.idf[term] * tf * (self.k1 + 1) / norm
            result.append(score)
        return result

    def top(self, query: str, k: int) -> list[int]:
        """Gli indici dei k brani con punteggio più alto (solo quelli con
        almeno una parola in comune con la domanda)."""
        scores = self.scores(query)
        ranked = sorted(range(len(scores)), key=lambda i: -scores[i])
        return [i for i in ranked[:k] if scores[i] > 0]


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = RRF_K) -> list[int]:
    """Un solo ranking da più ranking (es. embedding e parole chiave): conta
    la posizione, non il punteggio, che nei due metodi ha scale diverse."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for position, item in enumerate(ranking):
            fused[item] = fused.get(item, 0.0) + 1.0 / (k + position + 1)
    return sorted(fused, key=lambda item: -fused[item])


# --- Ampliamento per sezioni (domande che combinano più documenti) ---------
#
# Una domanda come "a chi va inviato il MOD-QL-03 e a che interno lo chiamo?"
# ha la prima metà della risposta nella procedura ("al reparto Qualità") e la
# seconda nella scheda del reparto, che non condivide parole con la domanda e
# quindi non viene recuperata. Si aggiungono le sezioni il cui titolo contiene
# un termine con la maiuscola (un nome proprio: reparto, ufficio, persona)
# citato nella domanda o nei brani recuperati.

EXPANSION_MAX = 2
# Parole dei titoli che non identificano l'argomento della sezione.
_GENERIC_TITLE_WORDS = frozenset({"reparto", "sezione", "capitolo", "parte", "allegato", "appendice"})
_CAPITALIZED = re.compile(r"(?<![\w.])([A-ZÀ-Ý][\wÀ-ÿ'-]*)")
_SENTENCE_START = re.compile(r"(?:^|[.!?:;\n]\s*|\(\s*)$")


def _norm(word: str) -> str:
    word = unicodedata.normalize("NFKD", word.lower())
    return "".join(ch for ch in word if not unicodedata.combining(ch))


def title_terms(section: str) -> set[str]:
    """Le parole che identificano una sezione, dall'ultimo titolo del suo
    percorso ("3. Schede › 3.4 Reparto Qualità" -> {"qualita"})."""
    last = section.split(" › ")[-1] if section else ""
    words = re.findall(r"[^\W\d_][\w'-]*", last)
    return {_norm(w) for w in words if len(w) > 1 and _norm(w) not in STOPWORDS and _norm(w) not in _GENERIC_TITLE_WORDS}


def capitalized_terms(text: str) -> list[str]:
    """I termini con la maiuscola che non stanno a inizio frase (nomi
    propri), nell'ordine in cui compaiono e senza ripetizioni."""
    terms: list[str] = []
    for match in _CAPITALIZED.finditer(text):
        if _SENTENCE_START.search(text[: match.start()]):
            continue
        term = _norm(match.group(1))
        if term not in terms and term not in STOPWORDS:
            terms.append(term)
    return terms


def section_expansions(texts: list[str], sections: list[str], exclude: set[int], limit: int = EXPANSION_MAX) -> list[int]:
    """Gli indici (al massimo limit) dei brani da aggiungere al contesto:
    quelli il cui titolo di sezione contiene un nome proprio citato nei testi
    (prima la domanda, poi i brani recuperati, nell'ordine). Uno per sezione."""
    by_term: dict[str, list[int]] = {}
    for index, section in enumerate(sections):
        for term in title_terms(section):
            by_term.setdefault(term, []).append(index)
    chosen: list[int] = []
    seen_sections = {sections[i] for i in exclude}
    for text in texts:
        for term in capitalized_terms(text):
            for index in by_term.get(term, []):
                if index in exclude or index in chosen or sections[index] in seen_sections:
                    continue
                chosen.append(index)
                seen_sections.add(sections[index])
                if len(chosen) == limit:
                    return chosen
    return chosen
