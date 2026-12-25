<p align="center">
  <img src="docs/brand/velmo-mark.svg" alt="Velmo" width="96">
</p>

<h1 align="center">Velmo</h1>

<p align="center">Your self-hosted workspace for Machine Learning and Deep Learning.</p>

<p align="center">
  <img src="docs/screenshots/overview.png" alt="Velmo overview: training runs over time, run outcomes, runs by engine, stored data, recent runs and live hardware" width="100%">
</p>

Velmo runs on your own Linux server or GPU box. The browser is the management
interface; all datasets, models and computation stay on your infrastructure.

> **Status:** All five phases are built: foundation and CLI, classic ML, deep learning, LLM
> fine-tuning, and AutoML, Code Studio, deployment, GPU scheduling and team roles. What is
> partial or still missing is listed item by item in [docs/COVERAGE.md](docs/COVERAGE.md).

## Start a project

Choose a workflow in **Build** to create a project or reopen a compatible one.
Each project has six tabs. Settings and Code Studio are in the header.

| Tab | What you can do |
|---|---|
| Overview | Resume work or switch workflows |
| Data | Import datasets, preview rows and explore statistics |
| Pipelines | Prepare tabular data, configure network inputs or format LLM examples |
| Build | Choose a pipeline, configure the model and launch training |
| Experiments | Monitor training, compare runs and review results |
| Models | Test, export and deploy a completed model |

### Reuse a preprocessing pipeline

In a Machine Learning or AutoML project, open **Pipelines**. Choose a dataset,
name the pipeline and add transformations. **Preview** shows the data before
and after processing. Choose **Save pipeline**, then **Use saved pipeline in Build**.

In **Build**, the preprocessing menu lists pipelines saved for the selected
dataset. You can also choose recommended preprocessing or no preprocessing.
**Edit pipeline** and **+ New pipeline** open the visual editor. Save changes
before returning to Build. Each run keeps the steps it trained with.

Deep Learning projects use Pipelines for input features and image transforms.
LLM projects use it to format training examples. These settings belong to the
current setup and are separate from saved tabular pipelines.

### Test and export a model

After training, open **Models → Test model** and choose a completed run. For tabular
predictions, enter values or load an example and edit it before choosing
**Predict**. Image models accept an upload, forecasters have a forecast form,
and fine-tuned language models open a chat.

![Test a completed model with editable input values](docs/screenshots/test-model.png)

Use **Models → Export** to download the saved files, convert to supported
formats, or save the configuration. For supported runs, **View Python code**
opens the training script. **Models → Deploy** manages prediction endpoints.

![Export a saved model and training setup](docs/screenshots/export.png)

For a first tabular model, choose **AutoML**, upload a CSV and use **Build** to select the column
to predict. Set a time budget, then choose **Run AutoML**. The **Experiments → Leaderboard** view
compares candidates using cross-validation. For manual control, use **Machine
Learning**. Preprocessing, validation and algorithm settings are visible together.

The browser remembers your last view per workflow and working dataset on this
device. Save pipelines and architectures before leaving their editors. Unsaved
form edits are temporary. The project overview lets you switch workflows.

Use **Manage** for experiments, trained models, deployments and training jobs.
**Home** shows live hardware usage, with per-GPU and per-core details. Under
**Infrastructure**, Storage ranks datasets by the space their versions occupy.

## Implemented

- Monorepo skeleton (`apps/api`, `apps/frontend`, `infrastructure/`)
- FastAPI API with `/api/health` and `/api/ready` (checks PostgreSQL and Redis)
- Alembic migrations, run automatically when the API container starts
- Docker Compose stack: PostgreSQL, Redis, API, frontend (nginx)
  - Only the dashboard port is published, on `127.0.0.1` by default
  - Health checks, restart policies, persistent data under `~/.velmo/`

- `install.sh`: checks distro, architecture, RAM, disk, Docker, Compose, NVIDIA
  driver and Container Toolkit; supports `--dry-run`; never overwrites config;
  keeps the previous version in `~/.velmo/backups/` for rollback
- `velmo` CLI: `launch studio [-p PORT] [--host ADDR]`, `stop studio`,
  `restart studio`, `status`, `doctor`, `logs [-f]`, `update`, `uninstall [--purge]`

- Accounts: first user becomes admin; sessions in HttpOnly cookies; argon2 passwords
- Workspaces with owner/admin/member roles; projects with archive, duplicate, delete
- Datasets: CSV, TSV, JSON, JSONL, Parquet, Excel, text and image .zip; streamed to
  disk, profiled (types, missing values, image classes, text stats), versioned,
  paginated previews
- Import from Hugging Face and Kaggle with no API keys for public data
- Live hardware stats (CPU, RAM, disk, and NVIDIA GPUs via a GPU monitor service)
- Home dashboard with training activity, recent runs, dataset storage and hardware usage

![Dataset preview with Explore and Build model actions](docs/screenshots/dataset.png)

### Classic ML (Phase 2)

- EDA on a bounded random sample (stats, histograms, box plots, scatter, Pearson and
  Spearman correlation, outliers, class balance). Charts say when they use a sample.
- Visual preprocessing builder (React Flow) with before/after previews: duplicates,
  drop/filter, imputation (mean, median, mode, KNN), one-hot/ordinal encoding,
  scaling, log transform, derived features, feature selection, IQR clipping and
  removal, SMOTE, and custom Python that runs in the worker, never in the API
- Export the cleaned dataset a pipeline makes: download it as CSV or Parquet, or save
  it as a new dataset in the project
- No data leakage by construction: split first, fit preprocessing on training rows
  only, resample (SMOTE, outlier removal) training rows only
- 28 algorithms: scikit-learn, XGBoost, LightGBM and CatBoost for classification and
  regression; K-Means, DBSCAN, hierarchical, Gaussian mixture; PCA, t-SNE, UMAP;
  Isolation Forest, One-Class SVM
- Train/validation/test split, stratification, k-fold cross-validation, and grid,
  random or Bayesian (Optuna) hyperparameter search
- Classic ML worker (Celery) in its own image; jobs survive page reloads; live
  progress over WebSockets; cancel, rerun with the same seed, delete. Previews, exports
  and predictions have a worker of their own, so a long run never holds them up
- Evaluation: confusion matrix, ROC and PR curves, per-class F1, residuals,
  predicted vs actual, cluster projections, explained variance, feature importance,
  boosting curves; experiment comparison
- Model files: joblib (with preprocessing), pickle and ONNX export; a prediction
  form on each run; notifications when runs finish or fail
- UI built on [BoardUI](https://www.boardui.com) components, re-tinted to the Velmo palette

| Algorithm and target | Preprocessing builder |
|---|---|
| ![Model setup](docs/screenshots/model.png) | ![Preprocessing builder](docs/screenshots/preprocess.png) |
| **Explore data** | **Run results** |
| ![EDA](docs/screenshots/eda.png) | ![Run metrics and charts](docs/screenshots/run.png) |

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

![Network architecture editor](docs/screenshots/neural.png)

### Code for everything

Every visual setup has a **View or edit as code** button: the classic model setup, the
network builder, preprocessing pipelines and every finished run. It shows a standalone
scikit-learn, PyTorch or Keras script that follows the same steps as the workers (tests
check that the scikit-learn and PyTorch scripts reach the same scores), and the setup as
JSON that you can edit and load back into the form.

![Model setup as a scikit-learn script](docs/screenshots/code.png)

The full checklist of what is built, partial or missing is in [docs/COVERAGE.md](docs/COVERAGE.md).

### LLM fine-tuning (Phase 4)

- **Base models:** add a Hugging Face model by name (downloaded in the background into a
  shared cache) or use a model folder on the server.
- **Data:** chat, ShareGPT, Alpaca, prompt and completion, plain text and preference formats,
  detected from the columns, with column mapping, a system prompt and a live preview.
- **Training:** SFT or DPO; LoRA (rsLoRA, DoRA), QLoRA or full fine-tuning; Transformers + TRL
  or Unsloth. Every training setting is in the form, and a "Will it fit?" check compares the
  memory estimate with the real GPU before launch.
- **Results:** loss, eval loss and perplexity charts, sample answers, and a chat to test the
  model next to its base model. Export the adapter, a merged model or GGUF.

| Open a fine-tuning project | Add a base model |
|---|---|
| ![LLM Fine-tuning in Build](docs/screenshots/finetune.png) | ![Base model setup](docs/screenshots/finetune-setup.png) |

QLoRA, Unsloth and GGUF need an NVIDIA GPU or llama.cpp and were not run on the build machine.

### AutoML, Code Studio, deployment and teams (Phase 5)

- **AutoML:** suggests preprocessing with a reason for each step, cross-validates candidate
  models on the training rows only within a time budget, and shows a leaderboard.
- **Code Studio:** write Python scripts and run them on the classic, PyTorch, TensorFlow or
  fine-tuning worker, with time and memory limits, live output, logged metrics and saved files.
- **Deployment:** serve a model behind `POST /serve/{id}/predict` with its own API key, see
  request counts, copy curl, Python or JavaScript snippets, or download a Docker bundle.
- **GPU scheduling:** pick a GPU or let Velmo choose one with enough free memory; jobs wait
  for a free card instead of crashing.
- **Teams:** owner, admin, member and viewer roles, and notes on runs.

| AutoML settings | Ranked candidates |
|---|---|
| ![Target and budget](docs/screenshots/automl.png) | ![AutoML leaderboard](docs/screenshots/leaderboard.png) |
| **Code Studio** | **Deployment monitoring** |
| ![Code Studio](docs/screenshots/code-studio.png) | ![Deploy a model](docs/screenshots/deploy.png) |


## Install

```bash
curl -fsSL https://raw.githubusercontent.com/bahaztariq/velmo/main/install.sh | bash
velmo launch studio --port 8988
```

If your terminal can't find `velmo`, run `export PATH="$HOME/.local/bin:$PATH"` first.

To install from a local checkout instead:

```bash
git clone https://github.com/bahaztariq/velmo && cd velmo
VELMO_SOURCE_DIR=$PWD bash install.sh             # add --dry-run to only look
velmo launch studio --port 8988
```

### Updating from Kerniq

Velmo was called Kerniq. Run the installer as above, then `velmo launch studio`. It updates the
install you have: the data stays in `~/.kerniq`, and your accounts, projects, trained models,
sessions, API tokens and backups keep working. The settings are copied to `config/velmo.env`.

- The old containers run until the new images are built, then the new ones replace them. Let
  training finish first, or those runs start again.
- The `kerniq` command still works and runs `velmo`. Scripts with `import kerniq` still run too.
- To free disk space once you're happy, remove the old images:
  `docker image ls 'kerniq/*' -q | sort -u | xargs docker image rm -f`

## Development

```bash
# API
cd apps/api && uv sync && uv run pytest
uv run uvicorn velmo_api.main:app --reload    # http://localhost:8000/api/docs

# Frontend
cd apps/frontend && npm install && npm run dev  # http://localhost:5173

# Full stack
cp .env.example .env    # set VELMO_DB_PASSWORD and VELMO_SECRET_KEY
COMPOSE_PROFILES=cpu docker compose --env-file .env up -d --build --wait   # or gpu
open http://localhost:8988
```

## Layout

```
apps/api/          FastAPI server (lightweight, no ML dependencies)
apps/frontend/     React + TypeScript + Vite dashboard
apps/cli/          velmo command-line tool (Typer + Rich)
engines/classic-ml Classic ML worker (scikit-learn, XGBoost, LightGBM, CatBoost)
engines/torch      PyTorch worker
engines/keras      Keras / TensorFlow worker
install.sh         One-line installer
infrastructure/    Dockerfiles and scripts
docker-compose.yml Service definitions used by the CLI
```

## License

Velmo is open source under the [MIT License](LICENSE). It includes components from BoardUI, also under MIT:
see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
