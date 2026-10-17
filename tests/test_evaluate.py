import json

import pytest

pytest.importorskip("torch", reason="dipendenze dei runner (gruppo 'gpu') non installate")
evaluate = pytest.importorskip("lib.runners.evaluate")

from lib.models import MetricType, PipelinePhase, PipelinePhaseStatus, PipelinePhaseType  # noqa: E402
from lib.model_lineage import input_index_for  # noqa: E402
from lib.runners.sft_data import training_files  # noqa: E402


def chat(question: str, answer: str) -> str:
    return json.dumps({"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]})


def test_benchmark_files_are_used_for_evaluation_and_excluded_from_training(tmp_path):
    (tmp_path / "casi.jsonl").write_text("\n".join(chat(f"D{i}", f"R{i}") for i in range(20)), encoding="utf-8")
    (tmp_path / "Benchmark-IT.jsonl").write_text(chat("Chi dirige l'IT?", "Elena Ricci"), encoding="utf-8")
    files = sorted(tmp_path.iterdir())

    items, source = evaluate.load_benchmark(files)

    assert source == "Benchmark-IT.jsonl"
    assert items == [evaluate.BenchmarkItem([{"role": "user", "content": "Chi dirige l'IT?"}], "Elena Ricci")]
    assert [p.name for p in training_files(files)] == ["casi.jsonl"]


def test_unanswerable_questions_are_marked_in_the_benchmark(tmp_path):
    lines = [
        chat("Chi dirige l'IT?", "Elena Ricci"),
        json.dumps({"messages": [{"role": "user", "content": "Interno del marketing?"}], "unanswerable": True}),
        # La risposta modello di una domanda senza risposta si ignora.
        json.dumps(
            {
                "messages": [{"role": "user", "content": "Chi dirige la ricerca?"}, {"role": "assistant", "content": "Non lo so."}],
                "unanswerable": True,
            }
        ),
    ]
    (tmp_path / "benchmark.jsonl").write_text("\n".join(lines), encoding="utf-8")

    items, _ = evaluate.load_benchmark([tmp_path / "benchmark.jsonl"])

    assert [(item.question, item.expected) for item in items] == [
        ("Chi dirige l'IT?", "Elena Ricci"),
        ("Interno del marketing?", None),
        ("Chi dirige la ricerca?", None),
    ]


def test_without_benchmark_uses_the_finetuning_held_out_examples(tmp_path):
    (tmp_path / "casi.jsonl").write_text("\n".join(chat(f"D{i}", f"R{i}") for i in range(20)), encoding="utf-8")

    items, source = evaluate.load_benchmark([tmp_path / "casi.jsonl"])

    assert len(items) == 2  # il 10% tenuto da parte dal fine-tuning
    assert "tenuti da parte" in source


def test_context_goes_into_the_system_message():
    messages = [{"role": "system", "content": "Sei l'assistente aziendale."}, {"role": "user", "content": "Interno IT?"}]

    with_context = evaluate.with_context(messages, ["Interno IT: 107"])

    assert with_context[0]["role"] == "system"
    assert with_context[0]["content"].startswith("Sei l'assistente aziendale.")
    assert "[1] Interno IT: 107" in with_context[0]["content"]
    assert with_context[1:] == messages[1:]
    assert evaluate.with_context(messages, None) == messages


def test_rag_that_found_nothing_still_asks_to_abstain():
    with_context = evaluate.with_context([{"role": "user", "content": "Interno del marketing?"}], [])

    assert with_context[0]["role"] == "system"
    assert "non disponi di questa informazione" in with_context[0]["content"]
    assert evaluate.NO_CONTEXT in with_context[0]["content"]


def result(correct: bool, base_correct: bool, score: float, base_score: float, confidence: float) -> dict:
    return {"correct": correct, "baseCorrect": base_correct, "score": score, "baseScore": base_score, "confidence": confidence}


def test_metrics():
    results = [result(True, False, 1.0, 0.2, 0.9), result(True, False, 0.8, 0.0, 0.9), result(False, False, 0.3, 0.3, 0.4)]

    metrics = {m["type"]: m for m in evaluate.evaluation_metrics(results, min_improvement_pct=10)}

    assert metrics[MetricType.answer_accuracy.value]["value"] == "67% (base 0%)"
    assert metrics[MetricType.answer_accuracy.value]["thresholdStatus"] == "above"
    assert metrics[MetricType.win_rate_vs_base_model.value]["value"] == "83%"
    assert MetricType.expected_calibration_error.value in metrics
    # Senza giudice: niente metriche che lo richiedono.
    assert MetricType.faithfulness_rag.value not in metrics
    assert MetricType.correct_abstention_rate.value not in metrics


def test_judge_metrics():
    results = [
        {**result(True, False, 1.0, 0.2, 0.9), "faithful": True, "abstained": False, "winVsNoRag": 1.0},
        {**result(True, False, 1.0, 0.0, 0.9), "faithful": True, "abstained": False, "winVsNoRag": 0.5},
        {**result(False, False, 0.0, 0.0, 0.4), "faithful": False, "abstained": True, "winVsNoRag": 0.0},
        {"unanswerable": True, "faithful": True, "abstained": True, "correct": True, "confidence": 0.5},
        {"unanswerable": True, "faithful": False, "abstained": False, "correct": False, "confidence": 0.9},
    ]

    metrics = {m["type"]: m for m in evaluate.evaluation_metrics(results, min_improvement_pct=10, judge_cost=0.031)}

    # Le domande senza risposta non entrano nell'accuratezza.
    assert metrics[MetricType.answer_accuracy.value]["value"] == "67% (base 0%)"
    assert metrics[MetricType.win_rate_vs_baseline_sft.value]["value"] == "50%"
    assert metrics[MetricType.faithfulness_rag.value]["value"] == "0.60"
    assert metrics[MetricType.correct_abstention_rate.value]["value"] == "50% (astensioni ingiustificate 33%)"
    assert metrics[MetricType.correct_abstention_rate.value]["thresholdStatus"] == "below"
    assert metrics[MetricType.teacher_cost.value]["value"] == "0.03 €"


def test_rag_index_reaches_later_phases():
    rag_index = {"kind": "vector_index", "path": "/runs/r/index"}
    phases = [
        PipelinePhase(index=2, phaseType=PipelinePhaseType.rag, status=PipelinePhaseStatus.completed, outputIndex=rag_index),
        PipelinePhase(index=5, phaseType=PipelinePhaseType.evaluation, status=PipelinePhaseStatus.in_progress),
    ]

    assert input_index_for(phases, 5) == rag_index
    assert input_index_for(phases, 2) is None


def test_benchmark_categories_are_read_and_counted(tmp_path):
    lines = [
        json.dumps({"messages": [{"role": "user", "content": "Cosa significa CdC?"}, {"role": "assistant", "content": "Centro di Costo"}],
                    "category": "sigla"}),
        json.dumps({"messages": [{"role": "user", "content": "Partita IVA?"}], "unanswerable": True}),
    ]
    (tmp_path / "benchmark.jsonl").write_text("\n".join(lines), encoding="utf-8")

    items, _ = evaluate.load_benchmark([tmp_path / "benchmark.jsonl"])
    counts = evaluate.accuracy_by_category(
        [{"category": "sigla", "correct": True}, {"category": "sigla", "correct": False},
         {"category": "senza_risposta", "correct": True}, {"category": None, "correct": True}]
    )

    assert [i.category for i in items] == ["sigla", "senza_risposta"]
    assert counts == {"sigla": {"correct": 1, "total": 2}, "senza_risposta": {"correct": 1, "total": 1}}


def test_adapter_is_kept_only_if_it_beats_the_base_model_with_rag():
    def rows(adapter_ok: list[bool], base_ok: list[bool]):
        return [{"correct": a, "baseRagCorrect": b, "category": "diretta"} for a, b in zip(adapter_ok, base_ok)]

    worse = evaluate.adapter_gain(rows([True, False, False, True], [True, True, False, True]))
    tie = evaluate.adapter_gain(rows([True, False], [False, True]))
    better = evaluate.adapter_gain(rows([True, True, False], [True, False, False]))

    assert not worse["keepAdapter"] and worse["metric"]["thresholdStatus"] == "below"
    assert worse["byCategoryBaseRag"] == {"diretta": {"correct": 3, "total": 4}}
    assert not tie["keepAdapter"]
    assert better["keepAdapter"] and better["metric"]["type"] == MetricType.adapter_gain.value
    assert evaluate.adapter_gain([{"correct": True}]) is None


def test_benchmark_is_split_into_development_and_verification_per_category(tmp_path):
    lines = [json.dumps({"messages": [{"role": "user", "content": f"Domanda {c} {i}?"},
                                      {"role": "assistant", "content": f"Risposta {i}"}], "category": c})
             for c in ("diretta", "sigla") for i in range(10)]
    lines.append(json.dumps({"messages": [{"role": "user", "content": "Fissata?"}, {"role": "assistant", "content": "Sì"}],
                             "category": "sigla", "split": "test"}))
    (tmp_path / "benchmark.jsonl").write_text("\n".join(lines), encoding="utf-8")

    items, _ = evaluate.load_benchmark([tmp_path / "benchmark.jsonl"])
    again, _ = evaluate.load_benchmark([tmp_path / "benchmark.jsonl"])
    development, used = evaluate.select_split(items, "sviluppo")
    verification, _ = evaluate.select_split(items, "verifica")

    assert used == "sviluppo"
    assert [i.split for i in items] == [i.split for i in again]  # stabile
    # 3 su 10 per categoria, più quella dichiarata.
    assert sum(i.category == "diretta" for i in verification) == 3
    assert sum(i.category == "sigla" for i in verification) == 4
    assert any(i.question == "Fissata?" for i in verification)
    assert len(development) + len(verification) == len(items)
    assert evaluate.select_split(items, "tutto")[0] == items


def test_a_split_without_answerable_questions_falls_back_to_the_whole_benchmark():
    items = [evaluate.BenchmarkItem([{"role": "user", "content": "q"}], "a", split="sviluppo")]

    assert evaluate.select_split(items, "verifica") == (items, "tutto")
    with pytest.raises(evaluate.RunRejected):
        evaluate.select_split(items, "tutto-o-niente")


def test_the_best_of_base_previous_adapter_and_adapter_is_chosen():
    def rows(adapter_ok, previous_ok, base_ok):
        return [{"correct": a, "previousRagCorrect": p, "baseRagCorrect": b} for a, p, b in zip(adapter_ok, previous_ok, base_ok)]

    previous_best = evaluate.adapter_gain(rows([0, 0, 1, 0], [1, 1, 1, 0], [1, 0, 1, 0]))
    tie = evaluate.adapter_gain(rows([1, 1, 0], [1, 1, 0], [1, 0, 0]))
    adapter_best = evaluate.adapter_gain(rows([1, 1, 1], [1, 1, 0], [1, 0, 0]))

    assert previous_best["choice"] == "previous" and previous_best["previousRag"] == 0.75
    assert "adapter precedente" in previous_best["metric"]["value"]
    assert tie["choice"] == "previous"  # a pari merito vince il più semplice
    assert adapter_best["choice"] == "adapter" and adapter_best["metric"]["thresholdStatus"] == "above"
