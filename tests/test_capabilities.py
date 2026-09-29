from lib.capabilities import GpuInfo, LocalCapabilities, detect_local_capabilities


def test_fake_gpus_replace_detection(monkeypatch):
    monkeypatch.setenv("LLMA_FAKE_GPUS", "RTX 4090:24, A100:80")

    capabilities = detect_local_capabilities()

    assert capabilities.fake
    assert [(g.name, g.vramTotalGb, g.vramFreeGb) for g in capabilities.gpus] == [
        ("RTX 4090", 24, 24),
        ("A100", 80, 80),
    ]
    assert capabilities.best_gpu.name == "A100"


def test_empty_fake_gpus_simulates_machine_without_gpu(monkeypatch):
    monkeypatch.setenv("LLMA_FAKE_GPUS", "")

    capabilities = detect_local_capabilities()

    assert capabilities.gpus == []
    assert capabilities.best_gpu is None


def test_round_trip_through_published_json():
    original = LocalCapabilities(
        gpus=[GpuInfo(name="RTX 4090", vramTotalGb=24, vramFreeGb=20.5)], torchInstalled=True, updatedAt="t"
    )

    assert LocalCapabilities.from_dict(original.to_dict()) == original
