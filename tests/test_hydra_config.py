from __future__ import annotations

from pathlib import Path

from hydra import compose, initialize_config_dir


def test_hydra_default_composition() -> None:
    project_root = Path(__file__).resolve().parents[1]

    with initialize_config_dir(config_dir=str(project_root / "conf"), version_base="1.3"):
        cfg = compose(config_name="config")

    assert cfg.project_name == "pathosummarize_ai"
    assert cfg.model.name == "mistral"
    assert cfg.training.name == "lora"
    assert cfg.data.name == "mimic"
    assert cfg.rag.backend == "faiss"


def test_hydra_override_composition() -> None:
    project_root = Path(__file__).resolve().parents[1]

    with initialize_config_dir(config_dir=str(project_root / "conf"), version_base="1.3"):
        cfg = compose(
            config_name="config",
            overrides=["model=llama", "training=qlora", "rag.backend=chromadb"],
        )

    assert cfg.model.name == "llama"
    assert cfg.training.name == "qlora"
    assert cfg.training.quantization.enabled is True
    assert cfg.rag.backend == "chromadb"
