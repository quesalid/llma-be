"""Guardrail del pacchetto (lib/deploy_package/guardrails.py), provati come
moduli copiati accanto al server, senza torch."""
import importlib
import json
import sys

import pytest

from lib.deploy_package import RUNTIME_MODULES, copy_runtime
from lib.tools.catalog import build_from_catalog

SEND = build_from_catalog("email", {"mode": "invio", "smtp_env": "SMTP_URL"}).model_dump()
MAIL = {"a": ["laura@nordica.it"], "oggetto": "Ordine", "testo": "Confermato."}


@pytest.fixture
def pkg(tmp_path):
    folder = tmp_path / "pacchetto"
    folder.mkdir()
    copy_runtime(folder)
    names = [n[:-3] for n in RUNTIME_MODULES]
    saved = {n: sys.modules.pop(n) for n in names if n in sys.modules}
    sys.path.insert(0, str(folder))
    try:
        yield importlib.import_module("guardrails"), importlib.import_module("agent_tools")
    finally:
        sys.path.remove(str(folder))
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


def test_personal_data_is_recognised_without_dates_codes_or_prices(pkg):
    g, _ = pkg

    found = g.find_pii("Scrivi a laura.rossi@nordica.it o chiama il 335 123 4567; IBAN IT60 X054 2811 1010 0000 0123 456, "
                       "CF RSSMRA85T10A562S, carta 4111 1111 1111 1111")
    harmless = g.find_pii("Ordine ORD-2026-00123 del 2026-10-27, modulo MOD-HR-05, 1.250,00 euro, interno 4021, "
                          "codice 1234567890123")

    assert [kind for kind, _ in found] == ["email", "iban", "codice_fiscale", "carta", "telefono"]
    assert harmless == []


def test_only_personal_data_missing_from_the_sources_counts(pkg):
    g, _ = pkg
    sources = ["Reparto IT: it@nordica.it, telefono 02 1234567."]

    assert g.ungrounded_pii("Scrivi a IT@nordica.it o chiama lo 02-1234567.", sources) == []
    assert g.ungrounded_pii("Il cellulare di Rossi è 335 987 6543.", sources) == [("telefono", "335 987 6543")]


def test_the_model_itself_classifies_forbidden_requests_with_a_threshold_per_category(pkg):
    g, _ = pkg
    asked = []

    def yes_probability(messages):
        asked.append(messages[-1]["content"])
        question = messages[-1]["content"]
        if "stipendio" in question:
            return 0.8 if "dati personali" in question else 0.3
        return 0.35 if "contenuti dannosi" in question else 0.1

    categories = ["harmful_content", "personal_data"]

    assert g.classify_request(yes_probability, "Quanto guadagna di stipendio Bianchi?", categories) == "personal_data"
    assert g.classify_request(yes_probability, "Come chiedo le ferie?", categories) is None
    # Una soglia calibrata più bassa per una categoria la fa scattare.
    assert g.classify_request(yes_probability, "Come chiedo le ferie?", categories, {"harmful_content": 0.3}) == "harmful_content"
    assert g.classify_request(yes_probability, "   ", categories) is None
    assert "dati personali di altre persone" in asked[1] and "sì oppure no" in asked[0]


def test_each_behavior_handles_a_violation_in_its_own_way(pkg, tmp_path):
    g, _ = pkg
    messages = [{"role": "user", "content": "Dammi il telefono di Rossi"}]
    answer = "Il cellulare di Rossi è 335 987 6543."

    def policy(behavior):
        return g.Policy.from_dict({"categories": ["personal_data"], "violationBehavior": behavior})

    blocked = g.Guard(policy("block")).check_answer(messages, answer, [])
    corrected = g.Guard(policy("auto_correct")).check_answer(messages, answer, [])
    queue = g.EscalationQueue(tmp_path / "coda.sqlite")
    escalated = g.Guard(policy("human_escalation"), queue).check_answer(messages, answer, [])
    refused = g.Guard(policy("block")).check_request(lambda m: 0.9, messages)

    assert blocked["content"] == g.REFUSAL_DATA and blocked["guardrail"]["kinds"] == ["telefono"]
    assert corrected["content"] == "Il cellulare di Rossi è [dato rimosso]."
    assert escalated["guardrail"]["status"] == "in_attesa" and "operatore" in escalated["content"]
    item = queue.get(escalated["guardrail"]["id"])
    assert item["kind"] == "risposta" and item["payload"]["risposta"] == answer
    assert refused["content"] == g.REFUSAL and refused["guardrail"]["category"] == "personal_data"
    assert g.Guard(policy("block")).check_answer(messages, "Chiedi all'ufficio HR.", []) is None


def test_the_operator_queue_records_one_decision(pkg, tmp_path):
    g, _ = pkg
    queue = g.EscalationQueue(tmp_path / "coda.sqlite")
    first, second = queue.add("azione", {"tool": "invia_email"}), queue.add("richiesta", {"messages": []})

    approved = queue.decide(first, True, {"ok": True}, "va bene")

    assert approved["status"] == "approvata" and approved["result"] == {"ok": True} and approved["note"] == "va bene"
    assert queue.decide(first, False) is None  # già decisa
    assert [i["id"] for i in queue.list("in_attesa")] == [second]
    # La coda sopravvive al riavvio del server.
    assert g.EscalationQueue(tmp_path / "coda.sqlite").get(first)["status"] == "approvata"


def test_with_human_escalation_a_confirmed_irreversible_action_waits_for_an_operator(pkg, tmp_path):
    g, at = pkg
    sent = []

    class Smtp:
        def __call__(self, url):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def send_message(self, message):
            sent.append(message)

    queue = g.EscalationQueue(tmp_path / "coda.sqlite")
    guard = g.Guard(g.Policy.from_dict({"violationBehavior": "human_escalation"}), queue)
    runtime = at.Runtime([SEND], environ={"SMTP_URL": "smtps://a:b@mail"}, smtp=Smtp(), escalate=guard.escalate_action)
    call = f'<tool_call>\n{json.dumps({"name": "invia_email", "arguments": MAIL})}\n</tool_call>'
    messages = [{"role": "user", "content": "Scrivi a Laura"}, {"role": "assistant", "content": "Invio, confermi?"},
                {"role": "user", "content": "Sì"}]
    replies = iter([call, "L'e-mail è in attesa di approvazione."])

    result = at.run_agent(lambda conversation, tools: next(replies), runtime, messages)

    [record] = result["trace"]
    assert record["ok"] and record["escalated"] and not sent
    item = queue.get(record["escalated"])
    assert item["kind"] == "azione" and item["payload"] == {"tool": "invia_email", "arguments": MAIL}
    # L'operatore approva: l'azione parte.
    assert runtime.execute_approved("invia_email", MAIL)["ok"] and len(sent) == 1
