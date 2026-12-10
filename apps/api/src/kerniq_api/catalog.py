"""Algorithms and preprocessing steps Kerniq offers, as plain data.

The API serves this to the UI for forms; the classic-ML worker uses the same
entries (by import path) to build estimators. No ML imports here.
"""

# Hyperparameter spec: (name, type, default, extra). type: int | float | choice | bool
# extra: {"min","max","log","choices"} used by the UI and by random/Bayesian search.

def P(name, kind, default, **extra):
    return {"name": name, "type": kind, "default": default, **extra}


ALGORITHMS: dict[str, dict] = {
    # ---- classification
    "logistic_regression": {"task": "classification", "label": "Logistic Regression", "cls": "sklearn.linear_model:LogisticRegression",
                            "params": [P("C", "float", 1.0, min=1e-4, max=100, log=True), P("max_iter", "int", 1000, min=100, max=10000)]},
    "decision_tree": {"task": "classification", "label": "Decision Tree", "cls": "sklearn.tree:DecisionTreeClassifier",
                      "params": [P("max_depth", "int", None, min=1, max=50), P("min_samples_leaf", "int", 1, min=1, max=100),
                                 P("criterion", "choice", "gini", choices=["gini", "entropy", "log_loss"])]},
    "random_forest": {"task": "classification", "label": "Random Forest", "cls": "sklearn.ensemble:RandomForestClassifier",
                      "params": [P("n_estimators", "int", 200, min=10, max=2000), P("max_depth", "int", None, min=1, max=50),
                                 P("min_samples_leaf", "int", 1, min=1, max=50), P("n_jobs", "int", -1)]},
    "svm": {"task": "classification", "label": "Support Vector Machine", "cls": "sklearn.svm:SVC",
            "params": [P("C", "float", 1.0, min=1e-3, max=100, log=True), P("kernel", "choice", "rbf", choices=["rbf", "linear", "poly", "sigmoid"]),
                       P("probability", "bool", True)]},
    "knn": {"task": "classification", "label": "K-Nearest Neighbors", "cls": "sklearn.neighbors:KNeighborsClassifier",
            "params": [P("n_neighbors", "int", 5, min=1, max=100), P("weights", "choice", "uniform", choices=["uniform", "distance"])]},
    "naive_bayes": {"task": "classification", "label": "Gaussian Naive Bayes", "cls": "sklearn.naive_bayes:GaussianNB",
                    "params": [P("var_smoothing", "float", 1e-9, min=1e-12, max=1e-3, log=True)]},
    "gradient_boosting": {"task": "classification", "label": "Gradient Boosting", "cls": "sklearn.ensemble:GradientBoostingClassifier",
                          "params": [P("n_estimators", "int", 200, min=10, max=2000), P("learning_rate", "float", 0.1, min=1e-3, max=1, log=True),
                                     P("max_depth", "int", 3, min=1, max=20)]},
    "xgboost": {"task": "classification", "label": "XGBoost", "cls": "xgboost:XGBClassifier",
                "params": [P("n_estimators", "int", 300, min=10, max=3000), P("learning_rate", "float", 0.1, min=1e-3, max=1, log=True),
                           P("max_depth", "int", 6, min=1, max=20), P("subsample", "float", 1.0, min=0.3, max=1.0)]},
    "lightgbm": {"task": "classification", "label": "LightGBM", "cls": "lightgbm:LGBMClassifier",
                 "params": [P("n_estimators", "int", 300, min=10, max=3000), P("learning_rate", "float", 0.1, min=1e-3, max=1, log=True),
                            P("num_leaves", "int", 31, min=4, max=512), P("verbose", "int", -1)]},
    "catboost": {"task": "classification", "label": "CatBoost", "cls": "catboost:CatBoostClassifier",
                 "params": [P("iterations", "int", 500, min=10, max=5000), P("learning_rate", "float", 0.1, min=1e-3, max=1, log=True),
                            P("depth", "int", 6, min=1, max=12), P("verbose", "int", 0)]},
    # ---- regression
    "linear_regression": {"task": "regression", "label": "Linear Regression", "cls": "sklearn.linear_model:LinearRegression", "params": []},
    "ridge": {"task": "regression", "label": "Ridge", "cls": "sklearn.linear_model:Ridge", "params": [P("alpha", "float", 1.0, min=1e-4, max=100, log=True)]},
    "lasso": {"task": "regression", "label": "Lasso", "cls": "sklearn.linear_model:Lasso", "params": [P("alpha", "float", 1.0, min=1e-4, max=100, log=True)]},
    "elastic_net": {"task": "regression", "label": "ElasticNet", "cls": "sklearn.linear_model:ElasticNet",
                    "params": [P("alpha", "float", 1.0, min=1e-4, max=100, log=True), P("l1_ratio", "float", 0.5, min=0.0, max=1.0)]},
    "decision_tree_regressor": {"task": "regression", "label": "Decision Tree Regressor", "cls": "sklearn.tree:DecisionTreeRegressor",
                                "params": [P("max_depth", "int", None, min=1, max=50), P("min_samples_leaf", "int", 1, min=1, max=100)]},
    "random_forest_regressor": {"task": "regression", "label": "Random Forest Regressor", "cls": "sklearn.ensemble:RandomForestRegressor",
                                "params": [P("n_estimators", "int", 200, min=10, max=2000), P("max_depth", "int", None, min=1, max=50), P("n_jobs", "int", -1)]},
    "xgboost_regressor": {"task": "regression", "label": "XGBoost Regressor", "cls": "xgboost:XGBRegressor",
                          "params": [P("n_estimators", "int", 300, min=10, max=3000), P("learning_rate", "float", 0.1, min=1e-3, max=1, log=True),
                                     P("max_depth", "int", 6, min=1, max=20)]},
    "gradient_boosting_regressor": {"task": "regression", "label": "Gradient Boosting Regressor", "cls": "sklearn.ensemble:GradientBoostingRegressor",
                                    "params": [P("n_estimators", "int", 200, min=10, max=2000), P("learning_rate", "float", 0.1, min=1e-3, max=1, log=True),
                                               P("max_depth", "int", 3, min=1, max=20)]},
    # ---- clustering
    "kmeans": {"task": "clustering", "label": "K-Means", "cls": "sklearn.cluster:KMeans",
               "params": [P("n_clusters", "int", 8, min=2, max=100), P("n_init", "int", 10, min=1, max=50)]},
    "dbscan": {"task": "clustering", "label": "DBSCAN", "cls": "sklearn.cluster:DBSCAN",
               "params": [P("eps", "float", 0.5, min=0.01, max=10), P("min_samples", "int", 5, min=1, max=100)]},
    "hierarchical": {"task": "clustering", "label": "Hierarchical Clustering", "cls": "sklearn.cluster:AgglomerativeClustering",
                     "params": [P("n_clusters", "int", 8, min=2, max=100), P("linkage", "choice", "ward", choices=["ward", "complete", "average", "single"])]},
    "gaussian_mixture": {"task": "clustering", "label": "Gaussian Mixture", "cls": "sklearn.mixture:GaussianMixture",
                         "params": [P("n_components", "int", 8, min=1, max=100), P("covariance_type", "choice", "full", choices=["full", "tied", "diag", "spherical"])]},
    # ---- dimensionality reduction
    "pca": {"task": "dimensionality_reduction", "label": "PCA", "cls": "sklearn.decomposition:PCA", "params": [P("n_components", "int", 2, min=1, max=100)]},
    "tsne": {"task": "dimensionality_reduction", "label": "t-SNE", "cls": "sklearn.manifold:TSNE",
             "params": [P("n_components", "int", 2, min=1, max=3), P("perplexity", "float", 30.0, min=2, max=100)]},
    "umap": {"task": "dimensionality_reduction", "label": "UMAP", "cls": "umap:UMAP",
             "params": [P("n_components", "int", 2, min=1, max=100), P("n_neighbors", "int", 15, min=2, max=200), P("min_dist", "float", 0.1, min=0.0, max=1.0)]},
    # ---- anomaly detection
    "isolation_forest": {"task": "anomaly_detection", "label": "Isolation Forest", "cls": "sklearn.ensemble:IsolationForest",
                         "params": [P("n_estimators", "int", 200, min=10, max=2000), P("contamination", "choice", "auto", choices=["auto", "0.01", "0.05", "0.1"])]},
    "one_class_svm": {"task": "anomaly_detection", "label": "One-Class SVM", "cls": "sklearn.svm:OneClassSVM",
                      "params": [P("nu", "float", 0.05, min=0.001, max=0.5), P("kernel", "choice", "rbf", choices=["rbf", "linear", "poly", "sigmoid"])]},
}

TASKS = ["classification", "regression", "clustering", "dimensionality_reduction", "anomaly_detection"]
SUPERVISED = {"classification", "regression"}

PREPROCESSING_STEPS: dict[str, dict] = {
    "drop_duplicates": {"label": "Remove duplicates", "group": "Cleaning", "stage": "rows", "params": []},
    "drop_columns": {"label": "Drop columns", "group": "Cleaning", "stage": "rows", "params": [P("columns", "columns", [])]},
    "filter_rows": {"label": "Filter rows", "group": "Cleaning", "stage": "rows",
                    "params": [P("query", "text", "", placeholder="age >= 18 and country == 'MA'")]},
    "impute": {"label": "Fill missing values", "group": "Missing values", "stage": "fit",
               "params": [P("columns", "columns", []), P("strategy", "choice", "median", choices=["mean", "median", "most_frequent", "knn"]),
                          P("k", "int", 5, min=1, max=50)]},
    "encode": {"label": "Encode categories", "group": "Encoding", "stage": "fit",
               "params": [P("columns", "columns", []), P("method", "choice", "onehot", choices=["onehot", "ordinal", "label"])]},
    "scale": {"label": "Scale numbers", "group": "Scaling", "stage": "fit",
              "params": [P("columns", "columns", []), P("method", "choice", "standard", choices=["standard", "minmax", "robust", "maxabs"])]},
    "normalize": {"label": "Normalize rows (L1, L2, max)", "group": "Scaling", "stage": "fit",
                  "params": [P("columns", "columns", []), P("norm", "choice", "l2", choices=["l2", "l1", "max"])]},
    "power_transform": {"label": "Make distributions normal", "group": "Scaling", "stage": "fit",
                        "params": [P("columns", "columns", []),
                                   P("method", "choice", "yeo-johnson", choices=["yeo-johnson", "box-cox", "quantile-normal", "quantile-uniform"])]},
    "log_transform": {"label": "Log transform", "group": "Feature engineering", "stage": "fit", "params": [P("columns", "columns", [])]},
    "create_feature": {"label": "Create feature", "group": "Feature engineering", "stage": "rows",
                       "params": [P("name", "text", ""), P("expression", "text", "", placeholder="income / (age + 1)")]},
    "select_features": {"label": "Select best features", "group": "Feature engineering", "stage": "fit",
                        "params": [P("k", "int", 10, min=1, max=1000)]},
    "clip_outliers": {"label": "Cap outliers", "group": "Outliers", "stage": "fit",
                      "params": [P("columns", "columns", []), P("method", "choice", "iqr", choices=["iqr", "zscore", "percentile"]),
                                 P("factor", "float", 1.5, min=0.5, max=10), P("lower_pct", "float", 1.0, min=0.0, max=49.0),
                                 P("upper_pct", "float", 99.0, min=51.0, max=100.0)]},
    "remove_outliers": {"label": "Remove outlier rows", "group": "Outliers", "stage": "train_rows",
                        "params": [P("columns", "columns", []), P("method", "choice", "iqr", choices=["iqr", "zscore", "percentile"]),
                                   P("factor", "float", 1.5, min=0.5, max=10), P("lower_pct", "float", 1.0, min=0.0, max=49.0),
                                   P("upper_pct", "float", 99.0, min=51.0, max=100.0)]},
    "smote": {"label": "Balance classes (SMOTE)", "group": "Sampling", "stage": "train_rows", "params": [P("k_neighbors", "int", 5, min=1, max=50)]},
    "custom_python": {"label": "Custom Python", "group": "Custom", "stage": "rows",
                      "params": [P("code", "code", "def transform(df):\n    # df is a pandas DataFrame\n    return df\n")]},
}
