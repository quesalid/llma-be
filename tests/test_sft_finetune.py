import pytest

torch = pytest.importorskip("torch", reason="dipendenze di training (gruppo 'gpu') non installate")
sft = pytest.importorskip("lib.runners.sft_finetune")

from lib.backends.errors import RunRejected  # noqa: E402
from lib.models import MetricType, ThresholdStatus  # noqa: E402


class Attention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(4, 4)
        self.o_proj = torch.nn.Linear(4, 4)


class Mlp(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.up_proj = torch.nn.Linear(4, 4)


class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = Attention()
        self.mlp = Mlp()


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([Layer(), Layer()])
        self.lm_head = torch.nn.Linear(4, 10)


def test_target_modules_by_position_not_by_name():
    assert sft.target_modules(ToyModel(), "attention_only") == ["o_proj", "q_proj"]
    assert sft.target_modules(ToyModel(), "attention_mlp") == ["o_proj", "q_proj", "up_proj"]


def test_target_modules_without_attention_is_an_error():
    with pytest.raises(RunRejected):
        sft.target_modules(torch.nn.Sequential(torch.nn.Linear(4, 4)), "attention_only")


def metric(metrics, metric_type):
    return next(m for m in metrics if m["type"] == metric_type.value)


def test_metrics_for_a_clear_improvement():
    metrics = sft.sft_metrics(start_loss=2.0, final_loss=1.5)

    assert metric(metrics, MetricType.eval_loss) == {
        "type": "eval_loss",
        "value": "1.500",
        "thresholdStatus": ThresholdStatus.above.value,
    }
    improvement = metric(metrics, MetricType.perplexity_improvement)
    assert improvement["value"] == "39.3%"  # 1 - e^-0.5
    assert improvement["thresholdStatus"] == ThresholdStatus.above.value


@pytest.mark.parametrize(
    ("final_loss", "status"),
    [(1.95, ThresholdStatus.at_limit), (2.2, ThresholdStatus.below)],
)
def test_small_or_negative_improvement(final_loss, status):
    improvement = metric(sft.sft_metrics(start_loss=2.0, final_loss=final_loss), MetricType.perplexity_improvement)

    assert improvement["thresholdStatus"] == status.value


@pytest.mark.parametrize(
    ("input_model", "message"),
    [
        ({"kind": "full_weights", "path": ".", "baseModel": "org/model"}, "tipo non supportato"),
        ({"kind": "lora_adapter", "path": ".", "baseModel": "org/other"}, "addestrato su org/other"),
        ({"kind": "lora_adapter", "path": "/non/esiste", "baseModel": "org/model"}, "non trovato"),
    ],
)
def test_unusable_upstream_adapter_is_rejected(input_model, message):
    with pytest.raises(RunRejected) as raised:
        sft.attach_adapter(ToyModel(), input_model, "org/model", {})

    assert message in raised.value.message


def test_download_failure_is_reported_with_its_real_cause(monkeypatch):
    def network_down(*args, **kwargs):
        raise RuntimeError("CAS Client Error: error sending request")

    import lib.runners.hf_download as hf_download

    monkeypatch.setattr(hf_download, "snapshot_download", network_down)

    with pytest.raises(RunRejected) as raised:
        hf_download.download_model("org/model")

    assert raised.value.code.value == "model_download_failed"
    assert "CAS Client Error" in raised.value.message
    assert "HF_HUB_DISABLE_XET" in raised.value.message


def test_padding_collator_masks_padding():
    batch = sft.PaddingCollator(pad_token_id=0)(
        [{"input_ids": [5, 6, 7], "labels": [-100, 6, 7]}, {"input_ids": [8], "labels": [8]}]
    )

    assert batch["input_ids"].tolist() == [[5, 6, 7], [8, 0, 0]]
    assert batch["labels"].tolist() == [[-100, 6, 7], [8, -100, -100]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
