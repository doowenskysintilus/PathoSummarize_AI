from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

LOGGER = logging.getLogger(__name__)


class ConfigError(Exception):
    """Raised when configuration loading or validation fails."""


class Config:
    """Hydra-backed compatibility wrapper used across runtime modules.

    This wrapper intentionally keeps only:
    - Hydra config access (dot-path get/require)
    - Environment secret helpers from .env
    """

    def __init__(self, project_root: Path, cfg: DictConfig) -> None:
        self.project_root = project_root
        self._cfg = cfg

    @property
    def hydra_cfg(self) -> DictConfig:
        return self._cfg

    def get(self, key_path: str, default: Any = None) -> Any:
        if not key_path:
            return default
        value = OmegaConf.select(self._cfg, key_path, default=default)
        return value

    def require(self, key_path: str) -> Any:
        sentinel = object()
        value = self.get(key_path, default=sentinel)
        if value is sentinel:
            raise ConfigError(f"Missing required Hydra key: {key_path}")
        return value

    def get_env(self, key: str, default: str | None = None) -> str | None:
        return os.getenv(key, default)

    def require_env(self, key: str) -> str:
        value = os.getenv(key)
        if not value:
            raise ConfigError(f"Missing required environment variable: {key}")
        return value


def discover_project_root(start: Path | None = None) -> Path:
    current = (start or Path(__file__).resolve()).parent
    for candidate in [current, *current.parents]:
        if (candidate / "conf").exists() or (candidate / ".env").exists():
            return candidate.resolve()
    return Path.cwd().resolve()


def load_env_secrets(
    project_root: Path,
    env_file: str = ".env",
    required_env_vars: list[str] | None = None,
) -> None:
    env_path = project_root / env_file
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)
        LOGGER.info("Loaded secrets from %s", env_path)
    else:
        LOGGER.warning(".env not found at %s. Continuing with process environment.", env_path)

    required = required_env_vars or []
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise ConfigError(f"Missing required environment variables: {', '.join(missing)}")


def get_config(
    project_root: str | Path | None = None,
    required_env_vars: list[str] | None = None,
    config_name: str = "config",
    overrides: list[str] | None = None,
) -> Config:
    """Compose Hydra config for non-@hydra.main entrypoints.

    This is a compatibility helper for modules that are not yet direct Hydra apps.
    """
    root = Path(project_root).resolve() if project_root else discover_project_root()
    load_env_secrets(root, required_env_vars=required_env_vars)

    conf_dir = (root / "conf").resolve()
    if not conf_dir.exists():
        raise ConfigError(f"Hydra conf directory not found: {conf_dir}")

    compose_overrides = [f"paths.project_root={root.as_posix()}"]
    compose_overrides.extend(overrides or [])

    with initialize_config_dir(config_dir=str(conf_dir), version_base="1.3"):
        cfg = compose(config_name=config_name, overrides=compose_overrides)

    return Config(project_root=root, cfg=cfg)
