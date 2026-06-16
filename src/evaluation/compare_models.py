from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf
from rouge_score import rouge_scorer

# Allows running this file directly with "python src/evaluation/compare_models.py".
if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

try:
    from ..models.inference import InferenceEngine
    from ..models.load_model import ModelBundle, load_model_bundle
    from ..utils.config import Config, ConfigError, get_config
except ImportError:
    from models.inference import InferenceEngine
    from models.load_model import ModelBundle, load_model_bundle
    from utils.config import Config, ConfigError, get_config


LOGGER = logging.getLogger("pathosummarize.evaluation.compare_models")


@dataclass(frozen=True)
class GenerationParams:
    max_new_tokens: int
    temperature: float
    top_p: float
    top_k: int
    do_sample: bool
    repetition_penalty: float


@dataclass(frozen=True)
class ModelEvaluationResult:
    name: str
    rouge1: float
    rouge2: float
    rougeL: float
    bertscore_precision: float
    bertscore_recall: float
    bertscore_f1: float


def setup_logging(log_level: str, log_file: str | None = None) -> None:
    level = getattr(logging, log_level.upper(), logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        file_path = Path(log_file)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(file_path, encoding="utf-8"))

    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(level)

    for handler in handlers:
        handler.setFormatter(formatter)
        root.addHandler(handler)


def _resolve_path(project_root: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (project_root / path).resolve()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset file not found: {path}")

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            payload = line.strip()
            if not payload:
                continue
            try:
                item = json.loads(payload)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
            if isinstance(item, dict):
                rows.append(item)

    if not rows:
        raise ValueError(f"No valid evaluation rows in {path}")

    return rows


def _cfg_select(cfg: Config | DictConfig, key_path: str, default: Any = None) -> Any:
    if isinstance(cfg, Config):
        return cfg.get(key_path, default)
    return OmegaConf.select(cfg, key_path, default=default)


def _project_root(cfg: Config | DictConfig) -> Path:
    if isinstance(cfg, Config):
        return cfg.project_root
    return Path(str(_cfg_select(cfg, "paths.project_root", Path.cwd()))).resolve()


def _load_generation_params(cfg: Config | DictConfig) -> GenerationParams:
    gen_cfg = _cfg_select(cfg, "training.generation", {})
    if isinstance(gen_cfg, DictConfig):
        gen_cfg = OmegaConf.to_container(gen_cfg, resolve=True)
    if not isinstance(gen_cfg, dict):
        raise ConfigError("Hydra key training.generation must be a mapping")

    return GenerationParams(
        max_new_tokens=int(gen_cfg.get("max_new_tokens", 256)),
        temperature=float(gen_cfg.get("temperature", 0.2)),
        top_p=float(gen_cfg.get("top_p", 0.9)),
        top_k=int(gen_cfg.get("top_k", 50)),
        do_sample=bool(gen_cfg.get("do_sample", False)),
        repetition_penalty=float(gen_cfg.get("repetition_penalty", 1.0)),
    )


def _build_prompt(cfg: Config | DictConfig, text: str) -> str:
    template = str(_cfg_select(cfg, "data.prompting.template", "{clinical_notes}"))
    text_field = str(_cfg_select(cfg, "data.text_field", "clinical_notes"))
    system_prompt = str(_cfg_select(cfg, "data.prompting.system_prompt", "")).strip()

    try:
        rendered = template.format(**{text_field: text.strip()})
    except KeyError:
        rendered = f"{template.strip()}\n\n{text.strip()}"

    if system_prompt:
        return f"{system_prompt}\n\n{rendered}".strip()
    return rendered.strip()


class BaseModelInferenceEngine:
    """Inference engine using the base model only (no LoRA adapter)."""

    def __init__(self, cfg: Config | DictConfig, model_name: str | None = None) -> None:
        self.cfg = cfg
        self.bundle: ModelBundle = load_model_bundle(cfg=cfg, model_name=model_name)
        self.generation = _load_generation_params(cfg)
        self.model = self.bundle.model.eval()

    def generate_summary(self, text: str) -> str:
        if not text or not text.strip():
            raise ValueError("Input text must be non-empty.")

        prompt = _build_prompt(self.cfg, text)
        encoded = self.bundle.tokenizer(prompt, return_tensors="pt")

        model_device = next(self.model.parameters()).device
        encoded = {k: v.to(model_device) for k, v in encoded.items()}

        with torch.no_grad():
            generated = self.model.generate(
                **encoded,
                max_new_tokens=self.generation.max_new_tokens,
                temperature=self.generation.temperature,
                top_p=self.generation.top_p,
                top_k=self.generation.top_k,
                do_sample=self.generation.do_sample,
                repetition_penalty=self.generation.repetition_penalty,
                pad_token_id=self.bundle.tokenizer.pad_token_id,
                eos_token_id=self.bundle.tokenizer.eos_token_id,
            )

        prompt_len = encoded["input_ids"].shape[1]
        generated_tokens = generated[0][prompt_len:]
        return self.bundle.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()


def _compute_rouge(predictions: list[str], references: list[str]) -> tuple[float, float, float]:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    rouge1_scores: list[float] = []
    rouge2_scores: list[float] = []
    rougeL_scores: list[float] = []

    for pred, ref in zip(predictions, references, strict=False):
        scores = scorer.score(ref, pred)
        rouge1_scores.append(float(scores["rouge1"].fmeasure))
        rouge2_scores.append(float(scores["rouge2"].fmeasure))
        rougeL_scores.append(float(scores["rougeL"].fmeasure))

    return (
        statistics.fmean(rouge1_scores) if rouge1_scores else 0.0,
        statistics.fmean(rouge2_scores) if rouge2_scores else 0.0,
        statistics.fmean(rougeL_scores) if rougeL_scores else 0.0,
    )


def _compute_bertscore(predictions: list[str], references: list[str]) -> tuple[float, float, float]:
    try:
        from bert_score import score as bertscore_score
    except ImportError as exc:
        raise RuntimeError(
            "bertscore package is required for BERTScore metric. "
            "Install with: pip install bert-score"
        ) from exc

    precision, recall, f1 = bertscore_score(
        cands=predictions,
        refs=references,
        lang="en",
        rescale_with_baseline=True,
        verbose=False,
    )

    return (
        float(precision.mean().item()),
        float(recall.mean().item()),
        float(f1.mean().item()),
    )


def _evaluate_single_model(
    model_label: str,
    generator: Any,
    rows: list[dict[str, Any]],
) -> ModelEvaluationResult:
    predictions: list[str] = []
    references: list[str] = []

    total = len(rows)
    for idx, row in enumerate(rows, start=1):
        source = str(row.get("input", "") or "")
        target = str(row.get("output", "") or "")

        if not source.strip() or not target.strip():
            LOGGER.debug("Skipping row %s due to empty input/output.", idx)
            continue

        summary = generator.generate_summary(source)
        predictions.append(summary)
        references.append(target)

        if idx % 10 == 0 or idx == total:
            LOGGER.info("%s generation progress: %s/%s", model_label, idx, total)

    if not predictions:
        raise RuntimeError(f"No predictions generated for model '{model_label}'.")

    rouge1, rouge2, rougeL = _compute_rouge(predictions, references)
    p, r, f1 = _compute_bertscore(predictions, references)

    return ModelEvaluationResult(
        name=model_label,
        rouge1=rouge1,
        rouge2=rouge2,
        rougeL=rougeL,
        bertscore_precision=p,
        bertscore_recall=r,
        bertscore_f1=f1,
    )


def _format_comparison_table(results: list[ModelEvaluationResult]) -> str:
    headers = [
        "Model",
        "ROUGE-1",
        "ROUGE-2",
        "ROUGE-L",
        "BERTScore-P",
        "BERTScore-R",
        "BERTScore-F1",
    ]

    rows = [
        [
            res.name,
            f"{res.rouge1:.4f}",
            f"{res.rouge2:.4f}",
            f"{res.rougeL:.4f}",
            f"{res.bertscore_precision:.4f}",
            f"{res.bertscore_recall:.4f}",
            f"{res.bertscore_f1:.4f}",
        ]
        for res in results
    ]

    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt_row(items: list[str]) -> str:
        return " | ".join(item.ljust(widths[i]) for i, item in enumerate(items))

    sep = "-+-".join("-" * w for w in widths)
    content = [fmt_row(headers), sep]
    content.extend(fmt_row(r) for r in rows)
    return "\n".join(content)


def compare_models(
    cfg: Config | DictConfig,
    model_name: str | None = None,
    adapter_path: str | Path | None = None,
    max_samples: int | None = None,
) -> list[ModelEvaluationResult]:
    test_path_raw = _cfg_select(cfg, "data.test_path", "")
    if not str(test_path_raw).strip():
        raise ConfigError("Hydra key data.test_path is required for evaluation")
    test_path = _resolve_path(_project_root(cfg), str(test_path_raw))
    rows = _load_jsonl(test_path)

    if max_samples is not None and max_samples > 0:
        rows = rows[:max_samples]

    LOGGER.info("Loaded %s test samples from %s", len(rows), test_path)

    base_engine = BaseModelInferenceEngine(cfg=cfg, model_name=model_name)
    lora_engine = InferenceEngine(cfg=cfg, model_name=model_name, adapter_path=adapter_path)

    base_result = _evaluate_single_model("base_model", base_engine, rows)
    lora_result = _evaluate_single_model("lora_model", lora_engine, rows)

    results = [base_result, lora_result]

    table = _format_comparison_table(results)
    LOGGER.info("Comparison results:\n%s", table)

    metrics_dir = (_project_root(cfg) / "evaluation" / "reports").resolve()
    metrics_dir.mkdir(parents=True, exist_ok=True)

    json_out = metrics_dir / "compare_models_metrics.json"
    with json_out.open("w", encoding="utf-8") as f:
        json.dump([r.__dict__ for r in results], f, ensure_ascii=False, indent=2)

    txt_out = metrics_dir / "compare_models_table.txt"
    txt_out.write_text(table + "\n", encoding="utf-8")

    LOGGER.info("Saved metrics JSON to: %s", json_out)
    LOGGER.info("Saved comparison table to: %s", txt_out)

    print(table)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare base model vs LoRA model on ROUGE and BERTScore.")
    parser.add_argument("--project-root", type=str, default=None, help="Project root containing .env and conf/")
    parser.add_argument("--model-name", type=str, default=None, help="Hydra model name override")
    parser.add_argument("--adapter-path", type=str, default=None, help="LoRA adapter directory path")
    parser.add_argument("--max-samples", type=int, default=None, help="Evaluate only the first N samples")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    cfg = get_config(project_root=args.project_root, required_env_vars=["APP_ENV"])
    setup_logging(
        log_level=str(cfg.get("logging.level", "INFO")),
        log_file=str(cfg.get("logging.file", "")) or None,
    )

    compare_models(
        cfg=cfg,
        model_name=args.model_name,
        adapter_path=args.adapter_path,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
