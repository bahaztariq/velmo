<p align="center">
  <img src="docs/brand/kerniq-mark.svg" alt="Kerniq" width="96">
</p>

<h1 align="center">Kerniq</h1>

<p align="center">Your self-hosted workspace for Machine Learning and Deep Learning.</p>

<p align="center">
  <img src="docs/screenshots/overview.png" alt="Kerniq dashboard: live CPU, memory, GPU and storage, with recent projects and datasets" width="100%">
</p>

Kerniq runs on your own Linux server or GPU box. The browser is the management
interface; all datasets, models and computation stay on your infrastructure.

> **Status:** Phases 1 to 3 (foundation, CLI, classic ML, deep learning) are done. Only what is
> listed under "Implemented" below actually works today.

## Implemented

- Monorepo skeleton (`apps/api`, `apps/frontend`, `infrastructure/`)
- FastAPI API with `/api/health` and `/api/ready` (checks PostgreSQL and Redis)
- Alembic migrations, run automatically when the API container starts
- Docker Compose stack: PostgreSQL, Redis, API, frontend (nginx)
  - Only the dashboard port is published, on `127.0.0.1` by default
  - Health checks, restart policies, persistent data under `~/.kerniq/`

- `install.sh`: checks distro, architecture, RAM, disk, Docker, Compose, NVIDIA
  driver and Container Toolkit; supports `--dry-run`; never overwrites config;
  keeps the previous version in `~/.kerniq/backups/` for rollback
- `kerniq` CLI: `launch studio [-p PORT] [--host ADDR]`, `stop studio`,
  `restart studio`, `status`, `doctor`, `logs [-f]`, `update`, `uninstall [--purge]`

- Accounts: first user becomes admin; sessions in HttpOnly cookies; argon2 passwords
- Workspaces with owner/admin/member roles; projects with archive, duplicate, delete
- Datasets: CSV, TSV, JSON, JSONL, Parquet, Excel, text and image .zip; streamed to
  disk, profiled (types, missing values, image classes, text stats), versioned,
  paginated previews
- Import from Hugging Face and Kaggle with no API keys for public data
- Live hardware stats (CPU, RAM, disk, and NVIDIA GPUs via a GPU monitor service)
- Dashboard: overview, projects, datasets, compute and settings

| Dataset view | Pick from Hugging Face or Kaggle |
|---|---|
| ![Dataset fields and preview](docs/screenshots/dataset.png) | ![Dataset picker](docs/screenshots/picker.png) |

### Classic ML (Phase 2)

- EDA on a bounded random sample (stats, histograms, box plots, scatter, Pearson and
  Spearman correlation, outliers, class balance). Charts say when they use a sample.
- Visual preprocessing builder (React Flow) with before/after previews: duplicates,
  drop/filter, imputation (mean, median, mode, KNN), one-hot/ordinal encoding,
  scaling, log transform, derived features, feature selection, IQR clipping and
  removal, SMOTE, and custom Python that runs in the worker, never in the API
- No data leakage by construction: split first, fit preprocessing on training rows
  only, resample (SMOTE, outlier removal) training rows only
- 28 algorithms: scikit-learn, XGBoost, LightGBM and CatBoost for classification and
  regression; K-Means, DBSCAN, hierarchical, Gaussian mixture; PCA, t-SNE, UMAP;
  Isolation Forest, One-Class SVM
- Train/validation/test split, stratification, k-fold cross-validation, and grid,
  random or Bayesian (Optuna) hyperparameter search
- Classic ML worker (Celery) in its own image; jobs survive page reloads; live
  progress over WebSockets; cancel, rerun with the same seed, delete
- Evaluation: confusion matrix, ROC and PR curves, per-class F1, residuals,
  predicted vs actual, cluster projections, explained variance, feature importance,
  boosting curves; experiment comparison
- Model files: joblib (with preprocessing), pickle and ONNX export; a prediction
  form on each run; notifications when runs finish or fail
- UI built on [BoardUI](https://www.boardui.com) components, re-tinted to the Kerniq palette

| Run results | Preprocessing builder |
|---|---|
| ![Run results](docs/screenshots/run.png) | ![Preprocessing builder](docs/screenshots/preprocess.png) |
| **EDA** | **Comparing runs** |
| ![EDA](docs/screenshots/eda.png) | ![Experiment comparison](docs/screenshots/experiments.png) |

### Deep learning (Phase 3)

- Visual network builder (React Flow): dense, conv 1D/2D, pooling, global pooling,
  residual blocks, normalization, dropout, embedding, simple RNN, LSTM, GRU and
  self-attention layers, with output shapes and parameter counts checked by the API
  as you edit. Templates: MLP, small CNN, LeNet-5, VGG-style
- Save networks per project and reuse them
- Train the same network with PyTorch or Keras (TensorFlow backend), each in its own
  worker image, on tables or on a .zip of images in class folders
- Optimizers (AdamW, Adam, SGD, RMSprop, Nadam, Adamax, Adagrad, Adadelta, RAdam),
  schedules (step, cosine, cosine with restarts, exponential, on plateau), losses
  (cross-entropy, focal, MSE, MAE, Huber), class weights, weight init, weight decay,
  gradient clipping, label smoothing, mixed precision (PyTorch on GPU), early stopping,
  image augmentation (flips, rotation, brightness, contrast, zoom)
- Live loss, accuracy and learning rate curves; best and last checkpoints every epoch;
  pause and resume from the last checkpoint; NaN losses fail the run with a clear message
- Exports: TorchScript, ONNX and safetensors (PyTorch); SavedModel (Keras). Predictions
  from table rows or an uploaded image
- The CLI starts the GPU workers when it finds an NVIDIA GPU and the Container Toolkit,
  and CPU workers otherwise

> GPU training paths (CUDA, mixed precision, multi-GPU hosts) are written but have not
> been run on real GPU hardware yet, and the PyTorch and Keras worker images were not
> rebuilt for an end-to-end Docker run on this machine. The engines' own tests pass on CPU.

### Code for everything

Every visual setup has a **View or edit as code** button: the classic model setup, the
network builder, preprocessing pipelines and every finished run. It shows a standalone
scikit-learn, PyTorch or Keras script that follows the same steps as the workers (tests
check that the scikit-learn and PyTorch scripts reach the same scores), and the setup as
JSON that you can edit and load back into the form.

![Model setup as a scikit-learn script](docs/screenshots/code.png)

The full checklist of what is built, partial or planned is in [docs/COVERAGE.md](docs/COVERAGE.md).

## Planned

- Phase 4: LLM fine-tuning, including model downloads from Hugging Face and Kaggle
- Phase 5: AutoML, Code Studio, deployment

## Install

```bash
curl -fsSL https://kerniq.ai/install.sh | bash      # or: bash install.sh --dry-run
kerniq launch studio --port 8988
```

While the repository is private, install from a local checkout instead:

```bash
git clone https://github.com/bahaztariq/kerniq && cd kerniq
KERNIQ_SOURCE_DIR=$PWD bash install.sh
```

## Development

```bash
# API
cd apps/api && uv sync && uv run pytest
uv run uvicorn kerniq_api.main:app --reload    # http://localhost:8000/api/docs

# Frontend
cd apps/frontend && npm install && npm run dev  # http://localhost:5173

# Full stack
cp .env.example .env    # set KERNIQ_DB_PASSWORD and KERNIQ_SECRET_KEY
COMPOSE_PROFILES=cpu docker compose --env-file .env up -d --build --wait   # or gpu
open http://localhost:8988
```

## Layout

```
apps/api/          FastAPI server (lightweight, no ML dependencies)
apps/frontend/     React + TypeScript + Vite dashboard
apps/cli/          kerniq command-line tool (Typer + Rich)
engines/classic-ml Classic ML worker (scikit-learn, XGBoost, LightGBM, CatBoost)
engines/torch      PyTorch worker
engines/keras      Keras / TensorFlow worker
install.sh         One-line installer
infrastructure/    Dockerfiles and scripts
docker-compose.yml Service definitions used by the CLI
```
