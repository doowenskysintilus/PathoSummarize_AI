from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Allows running this file directly with "python src/data/build_dataset.py".
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

try:
    from ..utils.config import Config, ConfigError, get_config
except ImportError:
    from utils.config import Config, ConfigError, get_config


LOGGER = logging.getLogger("pathosummarize.dataset_builder")


@dataclass(frozen=True)
class DatasetSplit:
    train: list[dict[str, str]]
    validation: list[dict[str, str]]
    test: list[dict[str, str]]


def setup_logging(log_level: str, log_file: str | None = None) -> None:
    """Configure structured-enough logging for CLI execution."""
    level = getattr(logging, log_level.upper(), logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]

    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path, encoding="utf-8"))

    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()

    for handler in handlers:
        handler.setFormatter(formatter)
        root.addHandler(handler)


def resolve_path(project_root: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (project_root / path).resolve()


def load_raw_records(raw_file: Path) -> list[dict[str, Any]]:
    """Load raw medical records from JSONL, JSON, or CSV."""
    if not raw_file.exists():
        raise FileNotFoundError(f"Raw dataset file not found: {raw_file}")

    suffix = raw_file.suffix.lower()
    records: list[dict[str, Any]] = []

    if suffix == ".jsonl":
        with raw_file.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    item = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at {raw_file}:{line_no}: {exc}") from exc
                if isinstance(item, dict):
                    records.append(item)

    elif suffix == ".json":
        with raw_file.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        if isinstance(payload, list):
            records = [x for x in payload if isinstance(x, dict)]
        elif isinstance(payload, dict):
            nested = payload.get("data")
            if isinstance(nested, list):
                records = [x for x in nested if isinstance(x, dict)]
            else:
                raise ValueError("JSON root object must contain a 'data' list of records.")
        else:
            raise ValueError("Unsupported JSON structure. Expected a list or an object with 'data'.")

    elif suffix == ".csv":
        with raw_file.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            records = [dict(row) for row in reader]

    else:
        raise ValueError(
            f"Unsupported raw file format: {suffix}. Supported formats: .jsonl, .json, .csv"
        )

    if not records:
        raise ValueError(f"No valid records loaded from {raw_file}")

    return records


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\t\f\v]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
    return text


def truncate_by_words(text: str, max_words: int) -> str:
    if max_words <= 0:
        return text
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words])


def clean_text(text: Any, preproc_cfg: dict[str, Any], max_words: int | None = None) -> str:
    if text is None:
        return ""

    value = str(text)

    if preproc_cfg.get("strip_whitespace", True):
        value = value.strip()

    if preproc_cfg.get("remove_extra_newlines", True):
        value = normalize_whitespace(value)

    if preproc_cfg.get("lowercase", False):
        value = value.lower()

    if max_words and preproc_cfg.get("truncation", True):
        value = truncate_by_words(value, max_words)

    return value.strip()


def render_instruction_input(template: str, text_field: str, cleaned_input: str) -> str:
    """Render instruction input with template fallback when placeholders mismatch."""
    try:
        rendered = template.format(**{text_field: cleaned_input})
    except KeyError:
        rendered = f"{template.strip()}\n\n{cleaned_input}"
    return rendered.strip()


def build_instruction_examples(
    records: Iterable[dict[str, Any]],
    text_field: str,
    target_field: str,
    prompt_template: str,
    preproc_cfg: dict[str, Any],
    quality_cfg: dict[str, Any],
) -> list[dict[str, str]]:
    """Convert raw records into instruction tuning pairs: {input, output}."""
    max_input_words = int(preproc_cfg.get("max_input_tokens", 0) or 0)
    max_target_words = int(preproc_cfg.get("max_target_tokens", 0) or 0)

    require_non_empty_input = bool(quality_cfg.get("require_non_empty_input", True))
    require_non_empty_target = bool(quality_cfg.get("require_non_empty_target", True))
    min_input_chars = int(quality_cfg.get("min_input_chars", 0) or 0)
    min_target_chars = int(quality_cfg.get("min_target_chars", 0) or 0)
    drop_duplicates = bool(quality_cfg.get("drop_duplicates", True))

    examples: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    dropped = 0

    for row in records:
        raw_input = row.get(text_field)
        raw_output = row.get(target_field)

        cleaned_input = clean_text(raw_input, preproc_cfg, max_words=max_input_words)
        cleaned_output = clean_text(raw_output, preproc_cfg, max_words=max_target_words)

        if require_non_empty_input and not cleaned_input:
            dropped += 1
            continue
        if require_non_empty_target and not cleaned_output:
            dropped += 1
            continue
        if min_input_chars and len(cleaned_input) < min_input_chars:
            dropped += 1
            continue
        if min_target_chars and len(cleaned_output) < min_target_chars:
            dropped += 1
            continue

        model_input = render_instruction_input(prompt_template, text_field, cleaned_input)
        key = (model_input, cleaned_output)

        if drop_duplicates and key in seen:
            dropped += 1
            continue

        seen.add(key)
        examples.append({"input": model_input, "output": cleaned_output})

    LOGGER.info("Built %s examples (%s dropped by quality checks).", len(examples), dropped)

    if not examples:
        raise ValueError("All records were dropped after quality checks. No dataset generated.")

    return examples


def split_examples(
    examples: list[dict[str, str]],
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
    seed: int,
) -> DatasetSplit:
    total_ratio = train_ratio + validation_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-9:
        raise ValueError(
            f"Split ratios must sum to 1.0. Received {total_ratio:.6f} "
            f"(train={train_ratio}, validation={validation_ratio}, test={test_ratio})"
        )

    if len(examples) < 3:
        raise ValueError("At least 3 examples are required to build train/validation/test splits.")

    shuffled = list(examples)
    random.Random(seed).shuffle(shuffled)

    n_total = len(shuffled)
    n_train = int(n_total * train_ratio)
    n_validation = int(n_total * validation_ratio)

    n_train = max(1, min(n_train, n_total - 2))
    n_validation = max(1, min(n_validation, n_total - n_train - 1))
    n_test = n_total - n_train - n_validation

    if n_test < 1:
        n_test = 1
        if n_validation > 1:
            n_validation -= 1
        else:
            n_train -= 1

    train_set = shuffled[:n_train]
    validation_set = shuffled[n_train:n_train + n_validation]
    test_set = shuffled[n_train + n_validation:]

    return DatasetSplit(train=train_set, validation=validation_set, test=test_set)


def write_jsonl(path: Path, rows: Iterable[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run(project_root: str | Path | None = None, raw_path_override: str | None = None) -> None:
    cfg: Config = get_config(project_root=project_root, required_env_vars=["APP_ENV"])

    setup_logging(
        log_level=cfg.get_env("LOG_LEVEL", "INFO") or "INFO",
        log_file=cfg.get_env("LOG_FILE"),
    )

    data_cfg = cfg.require("data")
    preproc_cfg = cfg.get("preprocessing", {})
    prompt_cfg = cfg.get("prompting", {})
    split_cfg = cfg.get("split", {})
    quality_cfg = cfg.get("quality_checks", {})

    text_field = str(data_cfg.get("text_field", "clinical_notes"))
    target_field = str(data_cfg.get("target_field", "target_summary"))
    prompt_template = str(prompt_cfg.get("template", "{clinical_notes}"))

    raw_path = (
        raw_path_override
        or data_cfg.get("raw_path")
        or data_cfg.get("source_path")
        or data_cfg.get("input_path")
    )

    if not raw_path:
        raise ConfigError(
            "Missing raw input path. Set one of: data.raw_path, data.source_path, "
            "data.input_path in configs/data_config.yaml or pass --raw-path."
        )

    project_root_path = cfg.project_root
    raw_file = resolve_path(project_root_path, str(raw_path))

    train_out = resolve_path(project_root_path, cfg.require("data.train_path"))
    validation_out = resolve_path(project_root_path, cfg.require("data.validation_path"))
    test_out = resolve_path(project_root_path, cfg.require("data.test_path"))

    train_ratio = float(split_cfg.get("train_ratio", 0.8))
    validation_ratio = float(split_cfg.get("validation_ratio", 0.1))
    test_ratio = float(split_cfg.get("test_ratio", 0.1))
    seed = int(cfg.get("seed", 42))

    LOGGER.info("Project root: %s", project_root_path)
    LOGGER.info("Loading raw records from: %s", raw_file)

    records = load_raw_records(raw_file)
    examples = build_instruction_examples(
        records=records,
        text_field=text_field,
        target_field=target_field,
        prompt_template=prompt_template,
        preproc_cfg=preproc_cfg,
        quality_cfg=quality_cfg,
    )

    split_data = split_examples(
        examples=examples,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    write_jsonl(train_out, split_data.train)
    write_jsonl(validation_out, split_data.validation)
    write_jsonl(test_out, split_data.test)

    LOGGER.info("Dataset build completed successfully.")
    LOGGER.info("Train samples: %s -> %s", len(split_data.train), train_out)
    LOGGER.info("Validation samples: %s -> %s", len(split_data.validation), validation_out)
    LOGGER.info("Test samples: %s -> %s", len(split_data.test), test_out)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build instruction tuning datasets from raw medical data.")
    parser.add_argument(
        "--project-root",
        type=str,
        default=None,
        help="Project root path containing .env and configs/",
    )
    parser.add_argument(
        "--raw-path",
        type=str,
        default=None,
        help="Optional override for raw input file path.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(project_root=args.project_root, raw_path_override=args.raw_path)
