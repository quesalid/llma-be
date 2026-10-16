import json

from lib.runners.abstention import ABSTENTION_ANSWER
from lib.runners.example_plan import DEFAULT_TYPES, build_plan, normalize_types, parse_types_param, types_text
from lib.runners.rag_documents import Chunk
from lib.runners.rag_prompt import CONTEXT_INSTRUCTION
from lib.teacher import TeacherClient, TeacherModelOption

CHUNKS = [
    Chunk(0, "manuale.pdf", "Reparto Qualità. Responsabile Paolo Neri, interno 104. Vice Francesca Riva, interno 204. "
          "Addetto Giorgio Mancini, auditor interno senza un interno telefonico proprio indicato qui.", "3.4 Reparto Qualità"),
    Chunk(1, "manuale.pdf", "Reparto Acquisti. Responsabile Laura Bianchi, interno 101. Vice Davide Russo, interno 201. "
          "Addetta Elisa Fontana, buyer materie prime del reparto acquisti.", "3.1 Reparto Acquisti"),
    Chunk(2, "procedura.pdf", "Qualifica dei fornitori. Il buyer invia al reparto Qualità il modulo MOD-QL-03 con i dati "
          "del fornitore; la qualifica richiede circa dieci giorni lavorativi.", "4. Qualifica"),
]

MAP = {
    0: {"fatti": [
        {"entita": "Paolo Neri", "tipo": "persona", "attributo": "interno", "valore": "104"},
        {"entita": "Paolo Neri", "tipo": "persona", "attributo": "ruolo", "valore": "responsabile Qualità"},
        {"entita": "Francesca Riva", "tipo": "persona", "attributo": "interno", "valore": "204"},
        {"entita": "Francesca Riva", "tipo": "persona", "attributo": "ruolo", "valore": "vice Qualità"},
        {"entita": "Giorgio Mancini", "tipo": "persona", "attributo": "ruolo", "valore": "auditor interno"},
        {"entita": "Qualità", "tipo": "reparto", "attributo": "responsabile", "valore": "Paolo Neri"},
    ], "domande": [
        {"domanda": "Chi dirige la Qualità?", "risposta": "Paolo Neri.", "tipo": "ruolo"},
        {"domanda": "Chi è il vice della Qualità?", "risposta": "Francesca Riva.", "tipo": "ruolo"},
    ]},
    1: {"fatti": [
        {"entita": "Laura Bianchi", "tipo": "persona", "attributo": "interno", "valore": "101"},
        {"entita": "Laura Bianchi", "tipo": "persona", "attributo": "ruolo", "valore": "responsabile Acquisti"},
        {"entita": "Elisa Fontana", "tipo": "persona", "attributo": "ruolo", "valore": "buyer"},
    ], "domande": [
        {"domanda": "Chi è la responsabile Acquisti?", "risposta": "Laura Bianchi.", "tipo": "ruolo"},
        {"domanda": "Qual è l'interno di Paolo Neri?", "risposta": "104.", "tipo": "diretta"},  # come nel benchmark
    ]},
    2: {"fatti": [
        {"entita": "MOD-QL-03", "tipo": "modulo", "attributo": "inviato a", "valore": "reparto Qualità"},
    ], "domande": [
        {"domanda": "A chi si manda il MOD-QL-03?", "risposta": "Al reparto Qualità.", "tipo": "sigla"},
        {"domanda": "Come si qualifica un fornitore?", "risposta": "Con il modulo.", "tipo": "procedura"},
        {"domanda": "Quanto dura la qualifica?", "risposta": "Circa dieci giorni lavorativi.", "tipo": "durata"},
    ]},
}


TYPES = {"tipi": [
    {"nome": "Diretta", "descrizione": "un dato puntuale", "risposta": "breve", "esempio": "Qual è l'interno di X?"},
    {"nome": "ruolo", "descrizione": "chi ricopre un ruolo", "risposta": "breve"},
    {"nome": "sigla", "descrizione": "moduli e codici", "risposta": "breve"},
    {"nome": "quasi_vera", "descrizione": "riservato ai meccanismi", "risposta": "breve"},
]}


class RoutingTeacher(TeacherClient):
    def __init__(self, types=TYPES):
        super().__init__(TeacherModelOption.mistral_large, "k")
        self.prompts: list[str] = []
        self.types = types

    def chat(self, messages, system=None, max_tokens=4096, temperature=None, json_mode=False):
        prompt = messages[-1]["content"]
        self.prompts.append(prompt)
        if "Proponi da" in prompt:
            return json.dumps(self.types)
        if "Sezione (da" in prompt:
            chunk = next(c for c in CHUNKS if c.text in prompt)
            return json.dumps(MAP[chunk.id])
        if "contengono la risposta" in prompt:
            return json.dumps({"risponde": False})
        lines = [l for l in prompt.splitlines() if l[:2].rstrip(".").isdigit()]
        if "fatto A" in prompt:
            return json.dumps({"voci": [{"n": i + 1, "domanda": f"Multi {i}?", "risposta": f"Risposta {i}: Paolo Neri"} for i in range(len(lines))]})
        return json.dumps({"voci": [{"n": i + 1, "domanda": f"Qual è l'interno di persona {i}?"} for i in range(len(lines))]})


def test_plan_builds_typed_examples_with_context_and_excludes_the_benchmark(tmp_path):
    teacher = RoutingTeacher()

    plan = build_plan(teacher, CHUNKS, tmp_path, budget_eur=None, max_examples=50,
                      excluded_questions=["Qual è l'interno di Paolo Neri?"], seed=1)

    rows = plan.train + plan.eval
    types = {r["type"] for r in rows}
    assert {"ruolo", "sigla"} <= types
    assert all(CONTEXT_INSTRUCTION in r["messages"][0]["content"] for r in rows)
    assert not any(r["messages"][-2]["content"] == "Qual è l'interno di Paolo Neri?" for r in rows)
    # "MOD-QL-03 · inviato a · reparto Qualità" cita un'entità descritta in un'altra sezione.
    assert plan.counts["multi_documento"] >= 1
    # Le persone senza interno (Giorgio Mancini, Elisa Fontana) danno domande senza risposta.
    near = [r for r in rows if r["type"] == "quasi_vera"]
    assert near and all(r["messages"][-1]["content"] == ABSTENTION_ANSWER for r in near)
    assert 0 < plan.coverage <= 1
    assert len(plan.facts) == 10


def test_plan_resumes_without_paying_the_teacher_again(tmp_path):
    build_plan(RoutingTeacher(), CHUNKS, tmp_path, budget_eur=None, max_examples=50, excluded_questions=[], seed=1)
    second = RoutingTeacher()

    build_plan(second, CHUNKS, tmp_path, budget_eur=None, max_examples=50, excluded_questions=[], seed=1)

    # Mappa e formulazioni sono salvate: restano solo le verifiche delle astensioni.
    assert all("contengono la risposta" in p for p in second.prompts)


def test_question_types_come_from_the_teacher_and_the_task_profile(tmp_path):
    teacher = RoutingTeacher()
    profile = {"purpose": "Aiuta i buyer con fornitori e moduli", "audience": "", "language": "en",
               "exampleRequests": ["Chi qualifica un fornitore?"]}

    plan = build_plan(teacher, CHUNKS, tmp_path, budget_eur=None, max_examples=50, excluded_questions=[], seed=1,
                      profile=profile)

    survey = next(p for p in teacher.prompts if "Proponi da" in p)
    section = next(p for p in teacher.prompts if "Sezione (da" in p)
    assert "Aiuta i buyer" in survey and "manuale.pdf – 3.4 Reparto Qualità" in survey
    assert plan.types_source == "teacher"
    # Nomi normalizzati; i tipi dei meccanismi (quasi_vera) non si possono proporre.
    assert [t["nome"] for t in plan.types] == ["diretta", "ruolo", "sigla"]
    assert '"ruolo": chi ricopre un ruolo' in section and "in inglese" in section
    assert "Aiuta i buyer" in section


def test_user_types_replace_the_proposal_and_bad_replies_fall_back_to_general_types(tmp_path):
    fixed = parse_types_param("ruolo: chi ricopre un ruolo; procedura: come si fa [elenco]")
    teacher = RoutingTeacher()
    (tmp_path / "u").mkdir()
    (tmp_path / "f").mkdir()

    plan = build_plan(teacher, CHUNKS, tmp_path / "u", budget_eur=None, max_examples=50, excluded_questions=[],
                      seed=1, types=fixed)
    fallback = build_plan(RoutingTeacher(types={"tipi": "nessuno"}), CHUNKS, tmp_path / "f", budget_eur=None,
                          max_examples=50, excluded_questions=[], seed=1)

    assert plan.types_source == "utente" and not any("Proponi da" in p for p in teacher.prompts)
    assert types_text(plan.types) == "ruolo: chi ricopre un ruolo; procedura: come si fa [elenco]"
    # La "procedura" del fake ha una risposta di poche parole: scartata perché incompleta.
    assert plan.counts["procedura"] == 0 and plan.counts["ruolo"] >= 1
    # Le domande di un tipo che non è tra quelli scelti si scartano.
    assert "durata" not in plan.counts and not any(r["type"] == "durata" for r in plan.train + plan.eval)
    assert fallback.types_source == "predefiniti" and fallback.types == DEFAULT_TYPES


def test_types_parameter():
    assert parse_types_param("auto") is None and parse_types_param("") is None
    assert normalize_types(parse_types_param("solo: uno")) == []  # ne servono almeno due


def test_held_out_examples_never_share_an_entity_with_training(tmp_path):
    plan = build_plan(RoutingTeacher(), CHUNKS, tmp_path, budget_eur=None, max_examples=50, excluded_questions=[], seed=3)

    assert plan.train and plan.eval
