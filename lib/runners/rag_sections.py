"""
    Suddivisione dei documenti per struttura (chunk_mode "sezioni" della fase
    RAG): un brano per sezione, con il percorso dei titoli in testa, invece di
    finestre di token di lunghezza fissa che tagliano le sezioni a metà e
    mescolano argomenti diversi (es. la fine di un reparto e l'inizio del
    successivo), diluendo la somiglianza con le domande.

    Titoli riconosciuti, una riga ciascuno:
    - numerati: "3.", "3.7 Reparto IT", "2. Struttura organizzativa" (livello =
      numero di componenti);
    - Markdown: "#", "##", ...
    Le righe ripetute molte volte (intestazioni e piè di pagina dei PDF,
    "Pagina 2") si tolgono prima di dividere. Le sezioni troppo lunghe le
    divide chi le usa (lib.runners.rag_build), per paragrafi.

    Niente torch qui: le token si contano con il tokenizer passato da fuori.
"""
import re
from collections import Counter
from dataclasses import dataclass

TITLE_SEPARATOR = " › "
# Un titolo è breve e non finisce come una frase.
MAX_TITLE_CHARS = 90
# Righe brevi presenti in più pagine: intestazioni e piè di pagina.
REPEATED_LINE_MIN_COUNT = 3
REPEATED_LINE_MAX_CHARS = 140

_NUMBERED = re.compile(r"^\s*(\d{1,2}(?:\.\d{1,2}){0,3})\.?\s+(\S.*)$")
_MARKDOWN = re.compile(r"^\s*(#{1,6})\s+(\S.*)$")
_PAGE_NUMBER = re.compile(r"^\s*(pagina|page|pag\.)\s*\d+(\s*(di|of)\s*\d+)?\s*$", re.IGNORECASE)


@dataclass
class Section:
    titles: list[str]  # dal titolo più generale al più specifico
    text: str  # il corpo, senza la riga del titolo

    @property
    def path(self) -> str:
        return TITLE_SEPARATOR.join(self.titles)

    def with_path(self) -> str:
        """Il testo da indicizzare: il percorso dei titoli dà al brano il suo
        contesto (es. "Reparto IT"), che il corpo da solo non sempre ripete."""
        return f"{self.path}\n{self.text}" if self.titles else self.text


def split_sections(text: str) -> list[Section]:
    """Le sezioni del testo, nell'ordine. Il testo prima del primo titolo è
    una sezione senza titoli; le sezioni senza corpo (un titolo seguito
    subito da un sottotitolo) non producono un brano, ma restano nel
    percorso delle sottosezioni."""
    lines = _without_repeated_lines(text.splitlines())
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []  # (livello, titolo)
    body: list[str] = []

    def close() -> None:
        content = "\n".join(body).strip()
        if content:
            sections.append(Section([title for _, title in stack], content))
        body.clear()

    for line in lines:
        heading = _heading(line)
        if heading is None:
            body.append(line)
            continue
        close()
        level, title = heading
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
    close()
    return sections


def split_paragraphs(text: str) -> list[str]:
    """I paragrafi (blocchi separati da righe vuote; senza righe vuote, le
    singole righe), per dividere una sezione troppo lunga."""
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    if len(blocks) > 1:
        return blocks
    return [line.strip() for line in text.splitlines() if line.strip()]


def _heading(line: str) -> tuple[int, str] | None:
    stripped = line.strip()
    if not stripped or len(stripped) > MAX_TITLE_CHARS:
        return None
    markdown = _MARKDOWN.match(stripped)
    if markdown:
        return len(markdown.group(1)), markdown.group(2).strip()
    numbered = _NUMBERED.match(stripped)
    if numbered:
        number, title = numbered.groups()
        # "101" o "3 giorni lavorativi." non sono titoli: un titolo inizia con
        # una maiuscola e non termina con la punteggiatura di una frase. Né lo
        # sono i valori con l'unità di misura delle celle di una tabella
        # ("16 A", "400 V trifase", "38 dB(A)"): la prima parola di un titolo
        # è fatta di sole lettere, almeno due.
        first_word = title.split()[0]
        if (
            title[0].isupper()
            and not title.rstrip().endswith((".", ":", ";", ","))
            and len(first_word) >= 2
            and first_word.replace("'", "").isalpha()
        ):
            return number.count(".") + 1, stripped
    return None


def _without_repeated_lines(lines: list[str]) -> list[str]:
    counts = Counter(line.strip() for line in lines if line.strip())
    repeated = {
        line for line, n in counts.items()
        if n >= REPEATED_LINE_MIN_COUNT and len(line) <= REPEATED_LINE_MAX_CHARS and _heading(line) is None
    }
    return [line for line in lines if line.strip() not in repeated and not _PAGE_NUMBER.match(line)]
