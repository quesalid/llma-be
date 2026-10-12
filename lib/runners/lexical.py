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
