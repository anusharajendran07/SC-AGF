# IntelliFusionGuard (SC-AGF v2)

Configuration-driven, multilingual-ready smishing detection platform implementing a unified API, model registry, calibrated inference, dynamic web dashboard, consent-aware feedback adjudication, and drift monitoring.

## Architecture
- `config/`: Declarative YAML/JSON configuration (zero hardcoded thresholds, lexicons, TLDs, phone rules, model names, or examples).
- `src/ifg/config/`: Typed environment-aware settings & root-anchored paths.
- `src/ifg/data/`: Unicode preprocessing, near-duplicate cluster auditing, 3-class taxonomy (`ham`/`spam`/`smishing`), matched-pair synthetic generator, dataset validator CLI, and unlabeled external data guard.
- `src/ifg/ml/`: Global parser-backed feature extraction, canonical `SCAGF` architecture (`text`, `concat`, `gated`, `residual_film`), checkpoint registry with SHA-256 metadata, calibration (temperature scaling + cost threshold), deterministic multi-seed training, evaluation/comparison/robustness, counterfactuals, drift monitor, and feedback promotion.
- `src/ifg/api/`: Single unified FastAPI server with lifespan model loading, `/health/live` & `/health/ready`, batched inference, RBAC auth, CSRF protection, sliding-window rate limiting, SQLAlchemy DB layer (SQLite-WAL / PostgreSQL), PII-redacting structured JSON logs, and dynamic results API.
- `src/ifg/web/`: Single zero-hardcoding offline-safe web dashboard (inspector, evidence spans/signals/gate, attribution, counterfactuals, feedback & reviewer queue, history export/delete, dynamic results & Wilson CIs).

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
# Optional extras: .[ml] for DeBERTa/mDeBERTa training, .[global-parsers] for phonenumbers+tldextract, .[prod] for Postgres+Redis+Prometheus
cp .env.example .env
```

### Validate & Audit Data
```bash
PYTHONPATH=src python -m ifg.data.validate
PYTHONPATH=src python -m ifg.data.audit --write-v2
PYTHONPATH=src python -m ifg.data.generate_extra
```

### Train, Calibrate & Compare (requires `.[ml]`)
```bash
PYTHONPATH=src python -m ifg.ml.train --mode text --seed 42 --tag text_s42
PYTHONPATH=src python -m ifg.ml.train --mode gated --seed 42 --tag gated_s42 --extra
PYTHONPATH=src python -m ifg.ml.train --mode residual_film --seed 42 --tag film_s42 --extra
PYTHONPATH=src python -m ifg.ml.compare text_s42 gated_s42 film_s42
```

For offline Hugging Face assets, pre-populate `HF_HOME` and set `IFG_HF_OFFLINE=true`.

### Run the Live Web App
```bash
PYTHONPATH=src uvicorn ifg.api.main:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000`. Readiness probe: `GET /health/ready` (returns `503` if no model is loaded).

### Run with Docker Compose
```bash
docker compose up --build
```

### Run Tests
```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Important Limitations
- Synthetic datasets (`D_edge_starter.csv`, `sarcastic_hard.csv`, `train_extra.csv`, `heldout_families.csv`) are development/diagnostic sets only (`verified=0`) and must not be reported as independent real-world benchmarks.
- `analysisdataset.csv` has unverified ground-truth column semantics and is strictly treated as unlabeled (predicted-positive rates only).
- Raw model softmax scores are labeled as **scores**, not calibrated probabilities, unless `metadata.calibrated` is `true` for the loaded checkpoint.
