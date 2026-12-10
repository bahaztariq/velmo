# What Kerniq covers

The goal: train classic ML or deep learning models with or without writing a
line of code, with every common choice available in the forms, and a code path
for everything the forms do.

Status words used below:

- **Built**: in the app and covered by automated tests.
- **Built, untested**: in the app, but not run end to end here (the reason is given).
- **Partial**: some of it works; what is missing is listed.
- **Planned**: not in the app yet.

## Data

| Item | Status |
|---|---|
| Upload CSV, TSV, Parquet, JSON, JSON Lines, Excel | Built |
| Image folders in a .zip (folder name = class) | Built |
| Text files | Built (stored and profiled; no text model yet) |
| Import from Hugging Face and Kaggle without an API key | Built |
| Dataset versions and profiles | Built |
| Databases, S3 or other remote sources | Planned |

## Exploring data (EDA)

| Item | Status |
|---|---|
| Column summary, missing values, outlier counts | Built |
| Histogram, KDE, ECDF | Built |
| Box plot, violin plot, strip plot (by group) | Built |
| Bar chart (counts, or mean with 95% interval, with hue) | Built |
| Line chart (binned, with band), scatter with colour | Built |
| Regression plot with confidence band, joint plot, pair plot | Built |
| Correlation heatmap (Pearson, Spearman), clustered heatmap | Built |
| Value counts | Built |
| Very large tables | Partial: plots use a bounded sample, and the page says so |

## Preparing data (no code)

| Item | Status |
|---|---|
| Remove duplicates, drop columns, filter rows (query) | Built |
| Drop rows or columns over a missing-value threshold | Built |
| Fill gaps forward, backward or by interpolation (time order) | Built |
| Fill missing values: mean, median, most frequent, constant, KNN, iterative, with missing flags | Built |
| Encode categories: one-hot (with drop and max categories), ordinal, target, frequency | Built |
| Scale: standard, min-max, robust, max-abs | Built |
| Normalize rows (L1, L2, max) | Built |
| Make distributions normal: Yeo-Johnson, Box-Cox, quantile (normal or uniform) | Built |
| Log transform | Built |
| Create a feature from a formula | Built |
| Date and time parts (year to second, weekend flag) | Built |
| Polynomial and interaction features | Built |
| Binning (uniform, quantile, k-means) | Built |
| Text to TF-IDF features | Built |
| Feature selection: F-test, mutual information, chi-squared, variance, correlation, L1 model, tree importance, RFE | Built |
| Outliers: cap or remove by IQR, z-score or percentiles | Built |
| Class balancing: SMOTE, Borderline-SMOTE, ADASYN, SMOTE-Tomek, random over/under, NearMiss | Built |
| Custom Python step (runs in the worker, never the API) | Built |
| No leakage: split first, every learned step fitted on training rows only | Built |
| Preview before and after, save and reuse pipelines | Built |

## Classic machine learning (no code)

| Item | Status |
|---|---|
| Classification: 21 algorithms (linear, SVM, KNN, naive Bayes, LDA/QDA, trees, forests, boosting incl. XGBoost, LightGBM, CatBoost, MLP) | Built |
| Regression: 19 algorithms | Built |
| Clustering: 10 algorithms (K-Means, DBSCAN, HDBSCAN, OPTICS, spectral, BIRCH, hierarchical, Gaussian mixture, ...) | Built |
| Dimensionality reduction: 8 (PCA, kernel PCA, SVD, ICA, NMF, Isomap, t-SNE, UMAP) | Built |
| Anomaly detection: 4 (Isolation Forest, One-Class SVM, LOF, Elliptic Envelope) | Built |
| Every hyperparameter of each algorithm in the form, with library defaults | Built |
| Splits: random (stratified), time order, group | Built |
| Cross-validation: k-fold, stratified, repeated, group, time series | Built |
| Search: grid, random, Bayesian (Optuna) over chosen hyperparameters | Built |
| Metric choice for folds and search (10 classification, 7 regression) | Built |
| Results: confusion matrix, per-class scores, ROC and PR curves, residuals, feature importance, boosting curves, cluster and embedding plots | Built |
| Compare runs, reproduce a run, cancel | Built |
| Export: pickle (joblib), ONNX | Built |
| Predict from the run page (JSON rows) | Built |
| Batch prediction on an uploaded file | Planned |
| SHAP explanations, partial dependence | Planned |
| Probability calibration, decision threshold tuning | Planned |
| Voting and stacking ensembles | Planned |
| Time-series forecasting models (ARIMA, Prophet style) | Planned |
| Multi-label and multi-output targets | Planned |

## Deep learning (no code)

| Item | Status |
|---|---|
| Visual network builder with live shapes and parameter counts | Built |
| Layers: dense, activation (11 kinds), dropout, batch norm, layer norm, flatten | Built |
| Layers: conv 2D, max/average pool 2D, global average/max pool, residual block, spatial dropout | Built |
| Layers: reshape to sequence, conv 1D, max/average pool 1D, simple RNN, LSTM, GRU (bidirectional), self-attention, embedding | Built |
| Templates: MLP, small CNN, LeNet-5, VGG-style; save and load your own networks | Built |
| PyTorch and Keras (TensorFlow) engines | Built |
| Optimizers: AdamW, Adam, SGD with momentum, RMSprop, Nadam, Adamax, Adagrad, Adadelta, RAdam (PyTorch) | Built |
| Schedules: constant, step, cosine, cosine with restarts, exponential, reduce on plateau | Built |
| Losses: cross-entropy (label smoothing), focal, MSE, MAE, Huber | Built |
| Class weights, weight init (Xavier, Kaiming, orthogonal), gradient clipping, weight decay, early stopping | Built |
| Image augmentation: flips, rotation, brightness, contrast, zoom | Built |
| Tabular input (imputation, one-hot, scaling fitted on training rows) and image input | Built |
| Live loss and accuracy curves, pause and resume, checkpoints, best epoch kept | Built |
| Export: TorchScript, ONNX, safetensors (PyTorch); SavedModel (Keras) | Built |
| Full Docker runs of the PyTorch and Keras workers | Built, untested: the images are large and were not rebuilt on this machine; engine tests pass outside Docker |
| GPU training and mixed precision | Built, untested: no GPU here |
| Text models (tokenizer + embedding input) | Partial: the embedding layer exists, but there is no text data path yet |
| Pretrained backbones and transfer learning (ResNet, EfficientNet, ...) | Planned |
| Object detection and segmentation | Planned |
| Multi-GPU training | Planned |

## Doing it in code

| Item | Status |
|---|---|
| Model setup as a standalone scikit-learn script (same split, same preprocessing, same numbers as the worker) | Built |
| Network as a standalone PyTorch script (same numbers as the worker on CPU) | Built |
| Network as a standalone Keras script (same network and parameter count) | Built |
| Preprocessing pipeline as a script that writes the prepared train, validation and test files | Built |
| Edit any setup as JSON and load it back into the form | Built |
| Code view of any finished run | Built |
| Code Studio: write and run your own notebooks and scripts on the workers | Planned (Phase 5) |

## LLM fine-tuning (Phase 4)

| Item | Status |
|---|---|
| Pick a base model from Hugging Face without a key | Partial: the picker exists; training does not |
| LoRA / QLoRA supervised fine-tuning, chat templates, evaluation | Planned |

## Running and serving (Phase 5)

| Item | Status |
|---|---|
| Live CPU, memory, GPU and storage dashboard | Built |
| Job queues per engine, cancel, pause and resume | Built |
| Serving a model behind an HTTP endpoint | Planned |
| GPU scheduling across several jobs | Planned |
