# PathoSummarize AI

Industrial and research-oriented project for fine-tuning Large Language Models with LoRA/QLoRA to generate patient journey summaries from clinical records.

## 1. Project Presentation

PathoSummarize AI is designed to bridge R&D experimentation and production deployment:
- Fine-tuning instruction-following LLMs (Mistral / Llama) with LoRA.
- Optional QLoRA for memory-efficient training.
- Structured dataset building for clinical summarization.
- Base vs LoRA model evaluation with ROUGE and BERTScore.
- Optional RAG layer (FAISS or ChromaDB) for retrieval-augmented summarization.
- Deployment stack including API and Streamlit UI.

Primary objective:
Generate concise, factual, chronology-aware patient summaries while keeping configuration reproducible and modular.

## 2. Architecture and Configuration Strategy

### 2.1 Clear Separation: .env vs Hydra Config

Environment and secrets are isolated from machine learning configurations.

- .env includes only secrets and runtime credentials:
  - HF_TOKEN
  - WANDB_API_KEY
  - optional service tokens and private endpoints

- Hydra configs in conf/ include all ML/runtime experiment parameters:
  - conf/model/*.yaml for model families
  - conf/training/*.yaml for LoRA/QLoRA training strategy
  - conf/data/*.yaml for dataset schema and paths
  - conf/experiment/*.yaml for experiment-level metadata

This separation ensures secure secret handling and reproducible ML experiments.

### 2.2 Repository Structure

- .env
- conf/
  - config.yaml
  - model/mistral.yaml
  - model/llama.yaml
  - training/lora.yaml
  - training/qlora.yaml
  - data/mimic.yaml
  - experiment/exp_lora.yaml
- src/
  - train.py
  - utils/config.py
  - data/build_dataset.py
  - models/load_model.py
  - models/lora_config.py
  - models/trainer.py
  - models/inference.py
  - evaluation/compare_models.py
  - rag/embedding.py
  - rag/vector_store.py
  - rag/retriever.py
- app/streamlit_app.py
- Dockerfile
- docker-compose.yml

## 3. Installation

## 3.1 Requirements

- Python 3.10+
- CUDA-enabled GPU recommended for training/inference at scale
- Hugging Face account/token for gated models when needed

## 3.2 Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows PowerShell

pip install --upgrade pip
```

If you have a requirements file:

```bash
pip install -r requirements.txt
```

If not, install core dependencies manually:

```bash
pip install \
  torch transformers peft datasets accelerate \
  python-dotenv pyyaml streamlit fastapi "uvicorn[standard]" \
  rouge-score bert-score sentence-transformers \
  faiss-cpu chromadb
```

## 3.3 Environment Variables

Create/update .env with your environment values. Minimum required:
- APP_ENV=dev
- HF_TOKEN=...

## 4. Dataset Pipeline

The dataset builder transforms raw medical data into instruction-tuning pairs:

```json
{ "input": "...", "output": "..." }
```

Implemented in:
- src/data/build_dataset.py

Capabilities:
- Load raw files from JSONL / JSON / CSV.
- Clean and normalize clinical text.
- Apply quality checks (empty fields, minimum lengths, duplicate filtering).
- Split into train/validation/test.
- Export JSONL datasets to paths defined in Hydra data config.

Example run:

```bash
python src/data/build_dataset.py --project-root . --raw-path data/raw/patient_records.jsonl
```

## 5. LoRA and QLoRA Overview

LoRA (Low-Rank Adaptation) fine-tunes only small adapter matrices rather than all model weights.
Benefits:
- lower memory footprint
- faster training
- easier experimentation and versioning

QLoRA extends this by loading base weights in quantized precision (typically 4-bit) while training LoRA adapters.
Benefits:
- enables larger models on limited GPU memory
- reduced infrastructure costs

In this project:
- model loading: src/models/load_model.py
- LoRA config/application: src/models/lora_config.py
- training workflow: src/models/trainer.py

### Training run

```bash
python src/train.py
python src/train.py model=mistral training=lora
python src/train.py -m training=lora,qlora model=mistral,llama
```

Checkpoints and final LoRA adapters are stored under models/.
Hydra run artifacts are stored automatically in outputs/ and multirun/.

### Why Hydra Over Classic YAML

Hydra provides composition, override, and sweep capabilities that static YAML stacks cannot provide safely at scale.

For research ML codebases, Hydra is preferred because it enables:
- strict reproducibility (full resolved config per run)
- parameterized sweeps without hand-written scripts
- clean separation of concerns across model/training/data/experiment
- deterministic run directories with automatic tracking lineage

## 6. API Usage

The inference layer exposes a reusable function:
- generate_summary(text)

Implemented in:
- src/models/inference.py

The Docker API target expects:
- api/main.py with FastAPI app object (api.main:app)

Example expected endpoint behavior:
- POST /summarize with patient text
- returns generated summary and metadata

Example direct Python usage:

```python
from src.models.inference import generate_summary

summary = generate_summary(
    text="Patient history and clinical trajectory...",
    project_root=".",
)
print(summary)
```

## 7. Streamlit Usage

A lightweight UI is provided in:
- app/streamlit_app.py

Features:
- patient text input
- generate button
- summary display
- direct integration with inference.py

Run locally:

```bash
streamlit run app/streamlit_app.py
```

Default URL:
- http://localhost:8501

## 8. Model Evaluation

Base vs LoRA comparison is implemented in:
- src/evaluation/compare_models.py

Metrics:
- ROUGE-1 / ROUGE-2 / ROUGE-L
- BERTScore (P / R / F1)

Output artifacts:
- comparison table in console
- evaluation/reports/compare_models_table.txt
- evaluation/reports/compare_models_metrics.json

Example run:

```bash
python src/evaluation/compare_models.py --project-root . --model-name mistral_7b_instruct --adapter-path models/<run_name>/final
```

## 9. RAG Extension

RAG modules are available under src/rag/:
- embedding.py
- vector_store.py
- retriever.py

Supported vector stores:
- FAISS
- ChromaDB

RAG can be used to augment patient input with retrieved context before calling generate_summary.

## 10. Deployment (API + Streamlit)

Docker assets:
- Dockerfile (multi-target: api / streamlit)
- docker-compose.yml

CPU mode:

```bash
docker compose up --build
```

GPU mode (if NVIDIA runtime is available):

```bash
docker compose --profile gpu up --build
```

Services:
- API: http://localhost:8000
- Streamlit: http://localhost:8501

## 11. Expected Results

With proper data quality and LoRA tuning, expected outcomes include:
- better factual alignment than base model on clinical summarization prompts
- improved ROUGE/BERTScore for domain-specific summaries
- shorter iteration loops for new experiments via adapter-based training
- lower compute cost compared to full fine-tuning

Operationally expected:
- reproducible runs from Hydra-composed configs
- clear logs and traceable artifacts
- clean path from experimentation to deployment

## 12. Industrial / Research Best Practices

- Keep secrets out of Git and out of YAML.
- Version all experiment YAMLs and artifacts metadata.
- Evaluate both automatic metrics and domain expert review.
- Add data governance controls for PHI/PII handling.
- Prefer adapter checkpoints for model lifecycle management.
- Use staged environments (dev/staging/prod) for safer releases.

## 13. Current Status

Implemented in this repository:
- configuration manager
- dataset builder
- LoRA/QLoRA model loading and training
- inference engine
- model comparison evaluation
- RAG modules
- Streamlit UI
- containerized deployment templates

Typical next steps:
- add api/main.py FastAPI entrypoint
- add tests (unit/integration/e2e)
- add CI/CD workflows for linting, tests, and image publishing
