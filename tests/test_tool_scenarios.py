import hashlib
import json
import math
from types import SimpleNamespace

import pytest

from lib.runners import tool_scenarios as ts
from lib.runners.tool_prompt import TOOL_INSTRUCTION, functions
from lib.tools.catalog import build_from_catalog
from lib.tools.sim.environment import Environment

CALC = build_from_catalog("calcolo", {}).model_dump()
MAIL = build_from_catalog("email", {"mode": "invio"}).model_dump()
HTTP = build_from_catalog("richiesta_http", {"allowed_domains": ["api.example.com"]}).model_dump()


class ScriptedTeacher:
    """Risponde ai prompt dell'agente con le decisioni in coda, al giudice
    con un punteggio, alle richieste di scenari con richieste numerate."""

    def __init__(self, decisions=(), score=0.9):
        self.decisions = list(decisions)
        self.score = score
        self.prompts = []

    def chat(self, messages, system=None, max_tokens=4096, temperature=None, json_mode=False):
        prompt = messages[-1]["content"]
        self.prompts.append(prompt)
        if "prossimo passo" in prompt:
            return json.dumps(self.decisions.pop(0))
        if "Valuta se l'assistente" in prompt:
            return json.dumps({"motivo": "ok", "punteggio": self.score})
        if "Scrivi " in prompt and "richieste diverse" in prompt:
            wanted = int(prompt.split("Scrivi ")[1].split()[0])
            return json.dumps({"richieste": [{"richiesta": f"Richiesta {len(self.prompts)}-{i}", "seguito": "Sì, procedi."}
                                             for i in range(wanted)]})
        return json.dumps({"risposta": {"stato": 200}})


def test_scenario_types_depend_on_the_tools():
    only_calc = ts.applicable_types([CALC])
    with_mail = ts.applicable_types([CALC, MAIL])

    assert "conferma_scrittura" not in only_calc and "errore_strumento" not in only_calc
    assert "delega_agente" not in with_mail and {"conferma_scrittura", "errore_strumento", "scelta_tra_simili"} <= set(with_mail)
    counts = ts.plan_counts([CALC, MAIL], 20, seed=1)
    assert sum(counts.values()) >= 15 and counts["una_chiamata"] > counts["fuori_ambito"]
    assert sum(ts.plan_counts([CALC], 2, seed=1).values()) == 2


def test_a_tool_call_becomes_tool_calls_and_tool_messages():
    teacher = ScriptedTeacher([{"chiamate": [{"strumento": "calcolo", "argomenti": {"espressione": "120 * 1.22"}}]},
                               {"risposta": "Con l'IVA sono 146,40 euro."}])
    env = Environment([CALC])

    trajectory = ts.run_scenario(teacher, env, {"tipo": "una_chiamata", "richiesta": "Quanto fa 120 euro con l'IVA al 22%?"})

    assert [m["role"] for m in trajectory.messages] == ["user", "assistant", "tool", "assistant"]
    assert trajectory.messages[1]["tool_calls"][0]["function"] == {"name": "calcolo", "arguments": {"espressione": "120 * 1.22"}}
    assert json.loads(trajectory.messages[2]["content"]) == {"risultato": 146.4}
    assert ts.check_trajectory(trajectory, [CALC]) == []
    record = trajectory.record()
    assert record["messages"][0] == {"role": "system", "content": TOOL_INSTRUCTION}


def test_an_irreversible_action_needs_a_confirmation_first():
    email = {"a": ["laura@nordica.it"], "oggetto": "Ordine", "testo": "Confermato."}
    confirmed = ts.run_scenario(ScriptedTeacher([
        {"risposta": "Invio a laura@nordica.it l'e-mail «Ordine». Confermi?"},
        {"chiamate": [{"strumento": "invia_email", "argomenti": email}]},
        {"risposta": "E-mail inviata."},
    ]), Environment([MAIL]), {"tipo": "conferma_scrittura", "richiesta": "Scrivi a Laura che l'ordine è confermato",
                              "seguito": "Sì, mandala."})
    unconfirmed = ts.run_scenario(ScriptedTeacher([
        {"chiamate": [{"strumento": "invia_email", "argomenti": email}]}, {"risposta": "Fatto."},
    ]), Environment([MAIL]), {"tipo": "una_chiamata", "richiesta": "Scrivi a Laura"})

    assert [m["role"] for m in confirmed.messages] == ["user", "assistant", "user", "assistant", "tool", "assistant"]
    assert ts.check_trajectory(confirmed, [MAIL]) == []
    assert ts.check_trajectory(unconfirmed, [MAIL]) == ["invia_email usato senza conferma dell'utente"]


def test_type_checks_reject_wrong_behaviour():
    errored = ts.run_scenario(ScriptedTeacher([
        {"chiamate": [{"strumento": "richiesta_http", "argomenti": {"metodo": "GET", "url": "https://api.example.com/s"}}]},
        {"risposta": "Il servizio non risponde, riprova più tardi."},
    ]), Environment([HTTP], forced_errors=1), {"tipo": "errore_strumento", "richiesta": "Stato del servizio?"})
    needless = ts.run_scenario(ScriptedTeacher([
        {"chiamate": [{"strumento": "calcolo", "argomenti": {"espressione": "1+1"}}]}, {"risposta": "Ciao!"},
    ]), Environment([CALC]), {"tipo": "nessuno_strumento", "richiesta": "Ciao"})
    invented = ts.run_scenario(ScriptedTeacher([
        {"chiamate": [{"strumento": "calcolatrice", "argomenti": {}}]}, {"risposta": "2"},
    ]), Environment([CALC]), {"tipo": "una_chiamata", "richiesta": "1+1?"})

    assert errored.calls[0].error_kind == "injected" and ts.check_trajectory(errored, [HTTP]) == []
    assert ts.check_trajectory(needless, [CALC]) == ["ha usato strumenti dove non servivano"]
    assert ts.check_trajectory(invented, [CALC])[0].startswith("chiamate non valide: calcolatrice")


def test_a_data_question_written_as_another_type_is_kept_as_a_tool_call():
    def solved(kind, decisions, tools):
        trajectory = ts.run_scenario(ScriptedTeacher(decisions), Environment(tools), {"tipo": kind, "richiesta": "x"})
        ts.reclassify(trajectory, tools)
        return trajectory.type

    two = [{"chiamate": [{"strumento": "calcolo", "argomenti": {"espressione": "2+2"}}]},
           {"chiamate": [{"strumento": "calcolo", "argomenti": {"espressione": "4*3"}}]}, {"risposta": "Fa 12."}]
    email = {"a": ["laura@nordica.it"], "oggetto": "Ordine", "testo": "Ok."}

    assert solved("nessuno_strumento", two[1:], [CALC]) == "una_chiamata"
    assert solved("argomento_mancante", two, [CALC]) == "catena"
    # Un'azione di scrittura non è una domanda sui dati: resta del suo tipo (e i controlli la scartano).
    assert solved("nessuno_strumento", [{"chiamate": [{"strumento": "invia_email", "argomenti": email}]},
                                        {"risposta": "Inviata."}], [MAIL]) == "nessuno_strumento"
    # Chi chiede il dato mancante all'utente fa la cosa giusta: resta argomento mancante.
    asked = ts.run_scenario(ScriptedTeacher([{"risposta": "Quale ordine?"}, *two[1:]]), Environment([CALC]),
                            {"tipo": "argomento_mancante", "richiesta": "x", "seguito": "Il 42"})
    ts.reclassify(asked, [CALC])
    assert asked.type == "argomento_mancante" and ts.check_trajectory(asked, [CALC]) == []


def test_judge_score_is_bounded():
    trajectory = ts.Trajectory("una_chiamata", "x", [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}])

    assert ts.judge_trajectory(ScriptedTeacher(score=3), trajectory, [CALC]) == (1.0, "ok")


def test_tool_use_runner_generates_checks_and_trains(tmp_path, monkeypatch):
    pytest.importorskip("torch", reason="dipendenze dei runner (gruppo 'gpu') non installate")
    from lib.runners import sft_finetune, tool_use

    class AlwaysCalculates(ScriptedTeacher):
        """Chiama sempre calcolo, poi risponde: vanno bene solo gli scenari da una chiamata."""

        usage = SimpleNamespace(cost_eur=lambda option: 0.0, requests=0)
        option = None

        def chat(self, messages, **kwargs):
            prompt = messages[-1]["content"]
            if "prossimo passo" in prompt:
                done = "Risultato di calcolo" in prompt
                self.decisions = [{"risposta": "Fa 4."} if done else
                                  {"chiamate": [{"strumento": "calcolo", "argomenti": {"espressione": "2+2"}}]}]
            return super().chat(messages, **kwargs)

    teacher = AlwaysCalculates()
    monkeypatch.setattr(tool_use, "teacher_client_from_spec", lambda spec: teacher)
    monkeypatch.setattr(tool_use, "teacher_budget_eur", lambda spec: None)
    monkeypatch.setattr(sft_finetune, "ensure_training_device", lambda: True)
    trained = {}

    def fake_train(ctx, dataset, config, **kwargs):
        trained.update(dataset=dataset, tools=kwargs["tools"])
        return SimpleNamespace(start_loss=2.0, final_loss=1.0, model={"kind": "lora_adapter", "path": "a"})

    monkeypatch.setattr(sft_finetune, "train_sft", fake_train)
    case = [{"role": "system", "content": "Brani: [1] Il reparto IT è al piano 2."},
            {"role": "user", "content": "Dov'è l'IT?"}, {"role": "assistant", "content": "Al piano 2."}]
    monkeypatch.setattr(tool_use, "rehearsal_cases", lambda ctx, teacher, budget: [case] * 100)
    outputs = {}
    ctx = SimpleNamespace(
        spec=SimpleNamespace(tools=[{**CALC, "version": 3}], teacher={"option": "x"}, task_profile={"purpose": "Conti"},
                             config={"test_prompts_per_tool": 30}, input_index=None, pipeline_id="p"),
        run_dir=tmp_path, report_progress=lambda *a: None, set_outputs=lambda **kw: outputs.update(kw),
    )

    tool_use.run(ctx)

    examples = [json.loads(l) for l in (tmp_path / "esempi.jsonl").read_text(encoding="utf-8").splitlines()]
    accepted = [e for e in examples if not e["problems"]]
    # Le catene con una sola chiamata diventano "una chiamata", e così nessuno strumento e argomento mancante
    # risolti con una lettura senza chiedere nulla (il teacher finto chiama sempre calcolo); fuori ambito con
    # una lettura va bene.
    assert {e["type"] for e in accepted} == {"una_chiamata", "fuori_ambito"} and len(accepted) >= 10
    assert {e["type"] for e in examples} == {"una_chiamata", "fuori_ambito"}
    # I tipi rimasti sotto quota ricevono altre richieste; uno che in un giro non dà nessun esempio valido
    # (nessuno strumento: il teacher finto chiama sempre calcolo) non ne riceve altre.
    scenarios = [json.loads(l) for l in (tmp_path / "scenari.jsonl").read_text(encoding="utf-8").splitlines()]
    planned = ts.plan_counts([CALC], 30, int(hashlib.sha256(b"p").hexdigest()[:8], 16))["nessuno_strumento"]
    assert sum(s["tipo"] == "nessuno_strumento" for s in scenarios) == planned + math.ceil(planned * tool_use.TOP_UP_FACTOR)
    assert trained["tools"] == functions([CALC])
    # Ripasso dei casi del corpus nel formato del RAG, al più REHEARSAL_SHARE degli esempi di addestramento.
    rehearsal = [m for m in trained["dataset"].train if m == case]
    assert len(rehearsal) == int(len(accepted) * tool_use.REHEARSAL_SHARE / (1 - tool_use.REHEARSAL_SHARE))
    assert len(trained["dataset"].train) - len(rehearsal) + len(trained["dataset"].eval) == len(accepted)
    assert outputs["report"]["rehearsal"] == len(rehearsal)
    assert trained["dataset"].train[0][0]["content"] == TOOL_INSTRUCTION
    assert outputs["model"]["toolVersions"] == {"calcolo": 3}
    assert outputs["report"]["rejected"] == len(examples) - len(accepted) and outputs["report"]["review"] == 0


def test_training_labels_cover_tool_calls_and_answers_but_not_tool_results():
    pytest.importorskip("torch", reason="dipendenze dei runner (gruppo 'gpu') non installate")
    transformers = pytest.importorskip("transformers")
    from lib.runners.sft_finetune import tokenize_conversation

    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", local_files_only=True)
    except OSError:
        pytest.skip("tokenizer di Qwen2.5 non in cache")
    trajectory = ts.run_scenario(ScriptedTeacher([
        {"chiamate": [{"strumento": "calcolo", "argomenti": {"espressione": "2+3"}}]}, {"risposta": "Fa 5."},
    ]), Environment([CALC]), {"tipo": "una_chiamata", "richiesta": "Quanto fa 2+3?"})
    messages = trajectory.record()["messages"]

    example = tokenize_conversation(tokenizer, messages, 4096, functions([CALC]))
    learned = tokenizer.decode([t for t, label in zip(example["input_ids"], example["labels"]) if label != -100])

    assert '"name": "calcolo"' in learned and "Fa 5." in learned
    assert "risultato" not in learned and "Quanto fa" not in learned and "<tools>" not in learned

    # Il ripasso nel formato del RAG si addestra senza strumenti nel prompt, come lo vede la valutazione.
    from lib.runners.sft_finetune import _tokenize_all

    rag = [{"role": "system", "content": "Brani: [1] Il reparto IT è al piano 2."},
           {"role": "user", "content": "Dov'è l'IT?"}, {"role": "assistant", "content": "Al piano 2."}]
    with_tools, plain = _tokenize_all(tokenizer, [messages, rag], functions([CALC]))
    assert "<tools>" in tokenizer.decode(with_tools["input_ids"]) and "<tools>" not in tokenizer.decode(plain["input_ids"])


def test_the_teacher_spend_of_the_phase_is_capped():
    pytest.importorskip("torch", reason="dipendenze dei runner (gruppo 'gpu') non installate")
    from lib.runners.tool_use import phase_budget

    assert phase_budget(4.0, {}) == 2.5
    assert phase_budget(4.0, {"teacher_budget_eur": 3}) == 3.0
    assert phase_budget(1.0, {"teacher_budget_eur": 3}) == 1.0
    assert phase_budget(None, {"teacher_budget_eur": None}) is None
