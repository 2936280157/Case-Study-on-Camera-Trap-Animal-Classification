from __future__ import annotations

from camtrapro.config import PROJECT_ROOT, apply_overrides, load_config


def _config(name: str) -> dict:
    return load_config(PROJECT_ROOT / "configs" / name)


def test_main_model_configs_share_the_controlled_protocol() -> None:
    names = ("baseline_cnn.yaml", "resnet50.yaml", "vit_b16.yaml")
    configs = [_config(name) for name in names]

    for key, expected in (
        ("seed", 42),
        ("device", "auto"),
    ):
        assert {config[key] for config in configs} == {expected}

    for section, keys in {
        "data": (
            "manifest",
            "image_size",
            "augmentation",
            "normalize",
        ),
        "train": (
            "epochs",
            "batch_size",
            "optimizer",
            "lr",
            "weight_decay",
            "label_smoothing",
            "scheduler",
            "warmup_epochs",
            "mode",
            "monitor",
        ),
    }.items():
        for key in keys:
            values = [config[section][key] for config in configs]
            assert all(value == values[0] for value in values), (section, key, values)

    assert configs[0]["model"]["pretrained"] is False
    assert configs[1]["model"]["pretrained"] is True
    assert configs[2]["model"]["pretrained"] is True
    assert [config["run_name"] for config in configs] == [
        "baseline_cnn",
        "resnet50",
        "vit_b16",
    ]


def test_linear_probe_only_changes_mode_and_run_name() -> None:
    full = _config("resnet50.yaml")
    probe = _config("resnet50_linear_probe.yaml")
    assert probe["train"]["mode"] == "linear"
    assert full["train"]["mode"] == "full"
    assert probe["train"]["epochs"] == full["train"]["epochs"]
    assert probe["train"]["lr"] == full["train"]["lr"]
    assert probe["model"] == full["model"]
    assert probe["run_name"] != full["run_name"]


def test_apply_overrides_parses_yaml_values() -> None:
    config = load_config(
        PROJECT_ROOT / "configs" / "resnet50.yaml",
        [
            "train.epochs=2",
            "train.batch_size=8",
            "train.amp=false",
            "model.pretrained=false",
            "data.augmentation.random_resized_crop_scale=[0.5, 1.0]",
        ],
    )
    assert config["train"]["epochs"] == 2
    assert config["train"]["batch_size"] == 8
    assert config["train"]["amp"] is False
    assert config["model"]["pretrained"] is False
    assert config["data"]["augmentation"]["random_resized_crop_scale"] == [0.5, 1.0]


def test_apply_overrides_does_not_mutate_the_input() -> None:
    config = _config("baseline_cnn.yaml")
    original_epochs = config["train"]["epochs"]
    apply_overrides(config, ["train.epochs=99"])
    assert config["train"]["epochs"] == original_epochs


def test_iwildcam_config_uses_the_official_id_and_ood_tests() -> None:
    config = _config("data_iwildcam.yaml")
    assert config["source"]["split_map"]["id_test"] == ["id_test"]
    assert config["source"]["split_map"]["ood_test"] == ["test"]
    assert config["source"]["image_root"].endswith("iwildcam_v2.0/train")
    assert config["sampling"]["max_id_test_per_class"] == 0
    assert config["sampling"]["max_ood_test_per_class"] == 0
