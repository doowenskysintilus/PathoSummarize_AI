from __future__ import annotations

import logging
import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parent))

try:
    from .models.trainer import setup_logging, train_lora
    from .utils.config import load_env_secrets
except ImportError:
    from models.trainer import setup_logging, train_lora
    from utils.config import load_env_secrets


LOGGER = logging.getLogger("pathosummarize.train")


@hydra.main(version_base="1.3", config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    project_root = Path(str(cfg.paths.project_root)).resolve()

    required_env_vars = [str(v) for v in cfg.secrets.required]
    load_env_secrets(
        project_root=project_root,
        env_file=str(cfg.secrets.env_file),
        required_env_vars=required_env_vars,
    )

    setup_logging(
        log_level=str(cfg.logging.level),
        log_file=str(cfg.logging.file),
    )

    LOGGER.info("Starting training with Hydra config:\n%s", OmegaConf.to_yaml(cfg))

    result = train_lora(cfg)

    LOGGER.info("Training finished. Run dir: %s", result.run_dir)
    if result.eval_metrics is not None:
        LOGGER.info("Evaluation metrics: %s", result.eval_metrics)


if __name__ == "__main__":
    main()
