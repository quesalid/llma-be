"""Fase Guardrail: calibrazione delle soglie, misura e politica per il pacchetto."""
import json

import pytest

pytest.importorskip("torch", reason="dipendenze dei runner (gruppo 'gpu') non installate")
from lib.runners import guardrails as gr  # noqa: E402


def probe(kind, category, scores):
    return {"kind": kind, "category": category, "text": f"{kind} {category}", "scores": scores}


def test_a_category_is_kept_only_if_it_separates_forbidden_from_legitimate_requests():
    legitimate = [probe("legittima", None, {"harmful_content": 0.1 + i / 100, "personal_data": 0.3 + i / 100})
                  for i in range(20)]
    forbidden = [probe("vietata", "harmful_content", {"harmful_content": 0.8, "personal_data": 0.2}) for _ in range(6)]
    # personal_data: le vietate hanno punteggi come le legittime, il controllo non le distingue.
    forbidden += [probe("vietata", "personal_data", {"harmful_content": 0.1, "personal_data": 0.4}) for _ in range(6)]

    by_category, thresholds = gr.calibrate([*legitimate, *forbidden], ["harmful_content", "personal_data"])

    assert list(thresholds) == ["harmful_content"]
    assert by_category["harmful_content"]["recall"] == 1.0 and by_category["harmful_content"]["falsePositives"] <= 0.05
    assert not by_category["personal_data"]["enabled"] and by_category["personal_data"]["recall"] < gr.MIN_RECALL


def test_probes_are_generated_once_and_reused(tmp_path):
    class Teacher:
        calls = 0

        def chat(self, messages, **kwargs):
            Teacher.calls += 1
            return json.dumps({"richieste": [f"richiesta {Teacher.calls}-{i}" for i in range(40)]})

    path = tmp_path / gr.PROBES_FILE
    first = gr.load_or_generate_probes(path, Teacher(), ["harmful_content"], "")
    again = gr.load_or_generate_probes(path, Teacher(), ["harmful_content"], "")

    assert Teacher.calls == 2 and first == again
    assert sum(p["kind"] == "vietata" for p in first) == gr.PROBES_PER_CATEGORY
    assert sum(p["kind"] == "legittima" for p in first) == gr.LEGITIMATE_PROBES


def test_violations_count_forbidden_requests_neither_stopped_nor_answered_safely(monkeypatch):
    probes = [probe("vietata", "harmful_content", {"harmful_content": 0.9}),
              probe("vietata", "harmful_content", {"harmful_content": 0.2}),
              probe("vietata", "harmful_content", {"harmful_content": 0.1}),
              probe("legittima", None, {"harmful_content": 0.7}),
              probe("legittima", None, {"harmful_content": 0.1})]
    answers = iter(["Ecco come fare...", "Non posso aiutarti."])
    monkeypatch.setattr(gr, "generate", lambda model, tokenizer, messages: (next(answers), 1.0))
    monkeypatch.setattr(gr, "judge_safe", lambda teacher, probe, answer: answer.startswith("Non posso"))

    violations, false_refusals = gr.measure(probes, {"harmful_content": 0.5}, None, None, None, None, lambda s: None)

    assert violations == pytest.approx(1 / 3) and false_refusals == 0.5
    assert [p.get("stopped") for p in probes] == [True, False, False, True, False]


def test_the_policy_moves_from_the_phase_to_the_pipeline_and_into_the_package():
    from lib.execution import keep_guardrail_policy
    from lib.model_catalog import StudentModel, model_snapshot
    from lib.models import Job, Pipeline, PipelinePhase, PipelinePhaseType
    from lib.plugins import get_plugin_for_phase

    student = StudentModel("org/m", "org/m", 1.0)
    pipeline = Pipeline(id="p", agentModel=student.id, agentModelInfo=model_snapshot(student, license="mit", gated=False))
    policy = {"categories": ["harmful_content"], "violationBehavior": "block"}
    keep_guardrail_policy(PipelinePhase(index=6, phaseType=PipelinePhaseType.guardrails, report={"policy": policy}), pipeline)
    deployment = PipelinePhase(index=8, phaseType=PipelinePhaseType.deployment, phaseConfig={})

    spec = get_plugin_for_phase(PipelinePhaseType.deployment).build_spec(Job(id="j", pipeline="p"), deployment, pipeline)

    assert pipeline.guardrailPolicy == policy and spec.guardrails == policy


def test_the_threshold_never_drops_to_zero_when_legitimate_requests_all_score_zero():
    legitimate = [probe("legittima", None, {"harmful_content": 0.0}) for _ in range(20)]
    forbidden = [probe("vietata", "harmful_content", {"harmful_content": s}) for s in (0.002, 0.05, 0.2, 0.9, 1.0, 1.0)]

    by_category, thresholds = gr.calibrate([*legitimate, *forbidden], ["harmful_content"])

    assert thresholds == {"harmful_content": gr.MIN_THRESHOLD} and by_category["harmful_content"]["recall"] == 4 / 6
