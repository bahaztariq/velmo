# Velmo feature checklist

Everything Velmo does today, and what it does not do yet, across ETL, EDA,
classic ML, deep learning, LLM fine-tuning and the platform around them.

How to read the marks:

- ✅ **In the app**: works, and was tested here (automated tests, and most of it also by hand in the browser).
- 🟡 **Partial**: some of it works. What is missing, or what could not be tested here, is written next to it.
- ❌ **Missing**: not in the app yet.

What this machine could not test: it has no GPU, Hugging Face downloads are
blocked from it, and the PyTorch, Keras and fine-tuning worker images were not
rebuilt in Docker here (their engine tests pass outside Docker, and fine-tuning
ran end to end on a host worker). Those items are marked 🟡 even where the code
is complete.

Totals: 143 in the app, 12 partial, 12 missing.

## 1. Getting data in (ETL: extract and load)

| Item | Status |
|---|---|
| Upload CSV and TSV | ✅ |
| Upload Parquet | ✅ |
| Upload JSON and JSON Lines | ✅ |
| Upload Excel (.xlsx) | ✅ |
| Image folders in a .zip (folder name is the class) | ✅ |
| Plain text files | ✅ stored and profiled |
| Import public datasets from Hugging Face without a key | 🟡 built; Hugging Face is blocked from this machine, so not run here |
| Import public datasets from Kaggle without a key | ✅ |
| Dataset versions (each change makes a new version) | ✅ |
| Column types detected, with a profile per version | ✅ |
| Upload size limit and checks on file type | ✅ |
| Read from SQL databases (Postgres, MySQL, ...) | ✅ any SQLAlchemy URL; password stored encrypted |
| Read from S3, GCS or Azure storage | 🟡 S3 and S3-compatible stores; GCS and Azure only through a signed or SAS link |
| Scheduled re-imports | ✅ hourly, daily or weekly, plus refresh now |
| Data from a URL (any CSV link) | ✅ |
| Audio and video data | ❌ |

## 2. Exploring data (EDA)

| Item | Status |
|---|---|
| Column summary: type, missing share, unique values, min, max, mean | ✅ |
| Missing values by column | ✅ |
| Outlier counts (IQR) per column | ✅ |
| Histogram, KDE, ECDF | ✅ |
| Box plot, violin plot, strip plot, split by a group | ✅ |
| Bar chart: counts, or mean with 95% interval, with a hue column | ✅ |
| Line chart (binned, with a band) | ✅ |
| Scatter plot with a colour column | ✅ |
| Regression plot with confidence band | ✅ |
| Joint plot and pair plot | ✅ |
| Correlation heatmap (Pearson, Spearman) and clustered heatmap | ✅ |
| Value counts | ✅ |
| Your own seaborn and matplotlib charts in Code Studio, saved as files | ✅ |
| Very large tables | ✅ plots use a bounded sample, and the page says so |
| Automatic data-quality warnings (drift, constant columns, leakage hints) | ✅ constant, duplicate, ID-like and leakage checks, plus drift between versions |
| Time-series EDA (seasonality, autocorrelation plots) | ✅ resampled trend, seasonality and autocorrelation |
| Text EDA (word counts, top tokens) | ✅ lengths, word counts, top tokens |
| Image EDA (class counts, sample grid, image sizes) | ✅ class counts, sample grid, image sizes |

## 3. Preparing data (ETL: transform, no code)

| Item | Status |
|---|---|
| Remove duplicates, drop columns, filter rows with a query | ✅ |
| Drop rows or columns over a missing-value threshold | ✅ |
| Fill gaps forward, backward or by interpolation (time order) | ✅ |
| Fill missing values: mean, median, most frequent, constant, KNN, iterative, with missing flags | ✅ |
| Encode categories: one-hot (drop first, max categories), ordinal, target, frequency | ✅ |
| Scaling: standard, min-max, robust, max-abs | ✅ |
| Row normalization (L1, L2, max) | ✅ |
| Make distributions normal: Yeo-Johnson, Box-Cox, quantile (normal or uniform) | ✅ |
| Log transform | ✅ |
| New feature from a formula | ✅ |
| Date and time parts (year to second, weekday, weekend flag) | ✅ |
| Polynomial and interaction features | ✅ |
| Binning (uniform, quantile, k-means) | ✅ |
| Text to TF-IDF features | ✅ |
| Feature selection: F-test, mutual information, chi-squared, variance, correlation, L1 model, tree importance, RFE | ✅ |
| Outliers: cap or remove by IQR, z-score or percentiles | ✅ |
| Class balancing: SMOTE, Borderline-SMOTE, ADASYN, SMOTE-Tomek, random over and under, NearMiss | ✅ |
| Custom Python step (runs on a worker, never on the web server) | ✅ |
| Download the cleaned dataset (CSV, Parquet) or save it as a new dataset | ✅ |
| No leakage: split first, every learned step fitted on training rows only | ✅ |
| Preview before and after each step | ✅ |
| Save, reuse and export pipelines as a Python script | ✅ |
| Automatic preprocessing suggestions with reasons (AutoML) | ✅ |
| Join or merge two datasets | ✅ |
| Group-by and aggregate | ✅ |
| Pivot and unpivot | ✅ |
| Text cleaning (lowercase, strip, regex replace) | ✅ |
| Change column type (number, text or category, date, true/false) | ✅ |
| Lag and rolling-window features for time series | ✅ |

## 4. Classic machine learning

| Item | Status |
|---|---|
| Classification: 21 algorithms (linear, SVM, KNN, naive Bayes, LDA and QDA, trees, forests, boosting incl. XGBoost, LightGBM, CatBoost, MLP) | ✅ |
| Regression: 19 algorithms | ✅ |
| Clustering: 10 algorithms (K-Means, DBSCAN, HDBSCAN, OPTICS, spectral, BIRCH, hierarchical, Gaussian mixture, ...) | ✅ |
| Dimensionality reduction: 8 (PCA, kernel PCA, SVD, ICA, NMF, Isomap, t-SNE, UMAP) | ✅ |
| Anomaly detection: 4 (Isolation Forest, One-Class SVM, LOF, Elliptic Envelope) | ✅ |
| Every hyperparameter in the form, with library defaults | ✅ |
| Splits: random (stratified), time order, group | ✅ |
| Cross-validation: k-fold, stratified, repeated, group, time series | ✅ |
| Hyperparameter search: grid, random, Bayesian (Optuna) | ✅ |
| Choice of metric for folds and search (10 classification, 7 regression) | ✅ |
| AutoML: suggested preprocessing, candidate models cross-validated on training rows, time budget, leaderboard | ✅ |
| Results: confusion matrix, per-class scores, ROC and PR curves, residuals, feature importance, boosting curves, cluster and embedding plots | ✅ |
| Compare runs, reproduce a run, cancel a run | ✅ |
| Export: pickle (joblib) and ONNX | ✅ |
| Predict from the run page (JSON rows) | ✅ |
| Batch prediction on an uploaded file | ✅ an uploaded file or an existing dataset; the result is a new dataset |
| SHAP explanations and partial dependence | ✅ global and per-row SHAP, beeswarm, partial dependence |
| Probability calibration and decision threshold tuning | ✅ sigmoid or isotonic; threshold tuned on validation data |
| Voting and stacking ensembles | ✅ |
| Time-series forecasting models (ARIMA, Prophet style) | ✅ seasonal naive, ETS, ARIMA and lag boosting, scored against a seasonal naive baseline, with intervals; no Prophet |
| Multi-label and multi-output targets | 🟡 multi-output regression works; multi-label classification is not built |

## 5. Deep learning

| Item | Status |
|---|---|
| Visual network builder with live shapes and parameter counts | ✅ |
| Dense, activation (11 kinds), dropout, batch norm, layer norm, flatten | ✅ |
| Conv 2D, max and average pool 2D, global pools, residual block, spatial dropout | ✅ |
| Conv 1D, pools 1D, simple RNN, LSTM, GRU (bidirectional), self-attention, embedding | ✅ |
| Templates (MLP, small CNN, LeNet-5, VGG-style); save and load your own | ✅ |
| PyTorch and Keras (TensorFlow) engines | ✅ engine tests pass |
| Optimizers: AdamW, Adam, SGD with momentum, RMSprop, Nadam, Adamax, Adagrad, Adadelta, RAdam | ✅ |
| Schedules: constant, step, cosine, cosine with restarts, exponential, reduce on plateau | ✅ |
| Losses: cross-entropy with label smoothing, focal, MSE, MAE, Huber | ✅ |
| Class weights, weight init, gradient clipping, weight decay, early stopping | ✅ |
| Image augmentation: flips, rotation, brightness, contrast, zoom | ✅ |
| Tabular input (preprocessing fitted on training rows) and image input | ✅ |
| Live loss and accuracy curves, pause and resume, checkpoints, best epoch kept | ✅ |
| Export: TorchScript, ONNX, safetensors (PyTorch); SavedModel (Keras) | ✅ |
| Pick a GPU and a free-memory minimum per run | ✅ |
| Full Docker runs of the PyTorch and Keras workers | 🟡 images not rebuilt here |
| GPU training and mixed precision | 🟡 no GPU here |
| Text models (tokenizer and embedding input) | 🟡 the embedding layer exists; no text data path |
| Pretrained backbones and transfer learning (ResNet, EfficientNet, ...) | ❌ |
| Object detection and segmentation | ❌ |
| Multi-GPU training of one model (DDP) | ❌ |

## 6. LLM fine-tuning

| Item | Status |
|---|---|
| Model cache: add a Hugging Face model by name, download in the background, retry, remove | 🟡 built; Hugging Face is blocked here |
| Use a model from a local folder | ✅ |
| Dataset formats: chat (messages or ShareGPT), Alpaca, prompt and completion, plain text, preference | ✅ |
| Format detection, column mapping, system prompt, live preview of training examples | ✅ |
| Methods: SFT and DPO (7 DPO losses, beta) | ✅ SFT run end to end here; DPO covered by engine tests |
| Techniques: LoRA (rank, alpha, dropout, target modules, rsLoRA, DoRA), full fine-tuning | ✅ |
| QLoRA (4-bit) | 🟡 NVIDIA GPU only; not run here |
| Backends: Transformers + PEFT + TRL | ✅ |
| Backend: Unsloth | 🟡 NVIDIA GPU only; not run here |
| Training settings: epochs or max steps, LR, batch, gradient accumulation, max length, warmup, 7 schedulers, 7 optimizers, gradient checkpointing, packing | ✅ |
| "Will it fit?" memory estimate against the real GPU before launch | ✅ |
| Eval split, live loss, eval loss and perplexity charts | ✅ |
| Sample answers during training | ✅ |
| Chat with the fine-tuned model, side by side with the base model | ✅ |
| Export: LoRA adapter, merged model (safetensors) | ✅ |
| Export: GGUF (f16, q8_0, ...) | 🟡 needs llama.cpp's converter in the image; not run here |
| Benchmarks (MMLU and similar) after training | ❌ |
| Reward modelling, PPO, GRPO, ORPO, KTO | ❌ |
| Multi-GPU fine-tuning (DeepSpeed, FSDP) | ❌ |
| Push the result to the Hugging Face Hub | ❌ |

## 7. Code Studio (doing it in code)

| Item | Status |
|---|---|
| Every model setup as a standalone scikit-learn script with the same numbers | ✅ |
| Every network as a standalone PyTorch or Keras script | ✅ |
| Preprocessing pipeline as a script | ✅ |
| Edit any setup as JSON and load it back into the form | ✅ |
| Write and run Python scripts on a chosen environment (classic, PyTorch, TensorFlow, fine-tuning) | ✅ classic tested here |
| Limits per script: time, memory, CPU; cancel; server passwords removed from the environment | ✅ |
| Live output, log metrics with `velmo.log_metric`, save files with `velmo.output_path` | ✅ |
| Templates: explore, train with scikit-learn, seaborn chart, PyTorch loop, blank | ✅ |
| Jupyter notebooks (cells, inline charts) | ❌ |
| Install extra pip packages per script | 🟡 built and tested (wheels only, cached per package set); not run on the Docker stack here |

## 8. Deployment and serving

| Item | Status |
|---|---|
| Deploy a classic model as an HTTP endpoint | ✅ |
| API key per deployment (shown once, stored hashed), rotate key | ✅ |
| Stop, start and delete; request count and last-used time | ✅ |
| Ready-made curl, Python and JavaScript snippets | ✅ |
| Download a Docker bundle (serve.py, Dockerfile, model, example) | ✅ |
| Serve deep learning and fine-tuned models from the app | 🟡 the built-in endpoint routes them to their workers; not run here because those images were not rebuilt |
| Rate limits per key | ✅ requests per minute per deployment, 429 with Retry-After |
| Model monitoring (drift, latency charts) | ✅ traffic, errors, p50/p95 latency, input drift (PSI) against the training data |
| A/B and canary releases | ❌ |

## 9. Running jobs and hardware

| Item | Status |
|---|---|
| Live CPU, memory, GPU and storage readings (real, never made up) | ✅ |
| Separate queues and worker images per engine | ✅ |
| Cancel, pause and resume | ✅ |
| GPU placement: pick a device or auto, wait for free memory, one job per GPU process | ✅ logic tested; 🟡 not run on real GPUs |
| Several machines as one cluster | ❌ |

## 10. Platform

| Item | Status |
|---|---|
| CLI: launch, stop, restart, status, doctor, logs, update, uninstall | ✅ |
| One-line installer | ✅ |
| CPU and GPU Docker Compose profiles | ✅ |
| Sign up (first user), sign in, sign out; HttpOnly session cookie | ✅ |
| Add users from Settings (sign-up closed after the first user) | ✅ |
| Password reset and email | ✅ email link when SMTP is set; admin link or `velmo reset-password` otherwise |
| Single sign-on (Google, GitHub, OIDC) | ❌ |
| Two-factor sign-in | ✅ TOTP with recovery codes; admins can reset it |
| Workspaces, switcher, invite members | ✅ |
| Roles: owner, admin, member, viewer (viewer can look but not change) | ✅ |
| Projects with task types (classic ML, computer vision, LLM fine-tuning, ...) | ✅ |
| Experiments list, filters, compare, reproduce | ✅ |
| Team notes on runs, with a notification to whoever ran it | ✅ |
| Notifications bell | ✅ |
| Quick search (Ctrl K) over projects, datasets and runs | ✅ |
| Top navigation header; overview of charts from real data | ✅ |
| Light mode (default) and dark mode | ✅ |
| Personal API tokens for scripting the REST API | ✅ |
| Audit log | ✅ sign-ins and every change; admins only |
| Backups and restore from the CLI | ✅ `velmo backup` and `velmo restore` (database, files, secret key) |
