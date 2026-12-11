"""Algorithms and preprocessing steps Kerniq offers, as plain data.

The API serves this to the UI for forms; the classic-ML worker uses the same
entries (by import path) to build estimators. No ML imports here.
"""

# Hyperparameter spec: (name, type, default, extra). type: int | float | choice | bool
# extra: {"min","max","log","choices"} used by the UI and by random/Bayesian search.

def P(name, kind, default, **extra):
    return {"name": name, "type": kind, "default": default, **extra}


# Shared hyperparameter groups. "default" in a choice keeps the library default; "none" passes None.
CW = P("class_weight", "choice", "none", choices=["none", "balanced"])
TREE = [P("max_depth", "int", None, min=1, max=50), P("min_samples_split", "int", 2, min=2, max=200),
        P("min_samples_leaf", "int", 1, min=1, max=100), P("max_features", "choice", "default", choices=["default", "sqrt", "log2", "0.5", "0.8", "1.0"]),
        P("ccp_alpha", "float", 0.0, min=0.0, max=0.1)]
FOREST = [P("n_estimators", "int", 200, min=10, max=2000), *TREE[:4], P("bootstrap", "bool", True), P("n_jobs", "int", -1)]
GBM = [P("n_estimators", "int", 200, min=10, max=2000), P("learning_rate", "float", 0.1, min=1e-3, max=1, log=True),
       P("max_depth", "int", 3, min=1, max=20), P("subsample", "float", 1.0, min=0.3, max=1.0),
       P("min_samples_leaf", "int", 1, min=1, max=100), P("max_features", "choice", "default", choices=["default", "sqrt", "log2", "1.0"]),
       P("n_iter_no_change", "int", None, min=1, max=100)]
HGB = [P("max_iter", "int", 200, min=10, max=3000), P("learning_rate", "float", 0.1, min=1e-3, max=1, log=True),
       P("max_leaf_nodes", "int", 31, min=4, max=512), P("max_depth", "int", None, min=1, max=50),
       P("min_samples_leaf", "int", 20, min=1, max=500), P("l2_regularization", "float", 0.0, min=0.0, max=10.0),
       P("early_stopping", "choice", "auto", choices=["auto", "True", "False"])]
XGB = [P("n_estimators", "int", 300, min=10, max=3000), P("learning_rate", "float", 0.1, min=1e-3, max=1, log=True),
       P("max_depth", "int", 6, min=1, max=20), P("min_child_weight", "float", 1.0, min=0.0, max=20.0),
       P("subsample", "float", 1.0, min=0.3, max=1.0), P("colsample_bytree", "float", 1.0, min=0.3, max=1.0),
       P("gamma", "float", 0.0, min=0.0, max=10.0), P("reg_alpha", "float", 0.0, min=0.0, max=10.0), P("reg_lambda", "float", 1.0, min=0.0, max=10.0),
       P("tree_method", "choice", "hist", choices=["hist", "exact", "approx"]), P("device", "choice", "cpu", choices=["cpu", "cuda"])]
LGBM = [P("n_estimators", "int", 300, min=10, max=3000), P("learning_rate", "float", 0.1, min=1e-3, max=1, log=True),
        P("num_leaves", "int", 31, min=4, max=512), P("max_depth", "int", -1, min=-1, max=50), P("min_child_samples", "int", 20, min=1, max=500),
        P("subsample", "float", 1.0, min=0.3, max=1.0), P("subsample_freq", "int", 0, min=0, max=10), P("colsample_bytree", "float", 1.0, min=0.3, max=1.0),
        P("reg_alpha", "float", 0.0, min=0.0, max=10.0), P("reg_lambda", "float", 0.0, min=0.0, max=10.0),
        P("boosting_type", "choice", "gbdt", choices=["gbdt", "dart", "rf"]), P("verbose", "int", -1)]
CAT = [P("iterations", "int", 500, min=10, max=5000), P("learning_rate", "float", 0.1, min=1e-3, max=1, log=True),
       P("depth", "int", 6, min=1, max=12), P("l2_leaf_reg", "float", 3.0, min=0.0, max=30.0),
       P("border_count", "int", 254, min=8, max=255), P("bagging_temperature", "float", 1.0, min=0.0, max=10.0),
       P("task_type", "choice", "CPU", choices=["CPU", "GPU"]), P("verbose", "int", 0)]
SVM = [P("C", "float", 1.0, min=1e-3, max=100, log=True), P("kernel", "choice", "rbf", choices=["rbf", "linear", "poly", "sigmoid"]),
       P("degree", "int", 3, min=2, max=6), P("gamma", "choice", "scale", choices=["scale", "auto"]), P("max_iter", "int", -1)]
KNN = [P("n_neighbors", "int", 5, min=1, max=100), P("weights", "choice", "uniform", choices=["uniform", "distance"]),
       P("algorithm", "choice", "auto", choices=["auto", "ball_tree", "kd_tree", "brute"]), P("metric", "choice", "minkowski", choices=["minkowski", "euclidean", "manhattan", "chebyshev", "cosine"]),
       P("p", "int", 2, min=1, max=5), P("leaf_size", "int", 30, min=5, max=200)]
MLP = [P("hidden_layer_sizes", "text", "100", placeholder="Units per layer, e.g. 128,64"), P("activation", "choice", "relu", choices=["relu", "tanh", "logistic", "identity"]),
       P("solver", "choice", "adam", choices=["adam", "sgd", "lbfgs"]), P("alpha", "float", 1e-4, min=1e-6, max=1, log=True),
       P("learning_rate_init", "float", 1e-3, min=1e-5, max=1, log=True), P("batch_size", "int", None, min=1, max=4096),
       P("max_iter", "int", 300, min=10, max=5000), P("early_stopping", "bool", False)]
ADA = [P("n_estimators", "int", 50, min=10, max=2000), P("learning_rate", "float", 1.0, min=1e-3, max=5, log=True)]

ALGORITHMS: dict[str, dict] = {
    # ---- classification
    "logistic_regression": {"task": "classification", "label": "Logistic Regression", "cls": "sklearn.linear_model:LogisticRegression",
                            "params": [P("C", "float", 1.0, min=1e-4, max=100, log=True), P("l1_ratio", "float", 0.0, min=0.0, max=1.0),
                                       P("solver", "choice", "lbfgs", choices=["lbfgs", "saga", "liblinear", "newton-cg", "newton-cholesky", "sag"]),
                                       P("fit_intercept", "bool", True), CW, P("max_iter", "int", 1000, min=100, max=10000), P("tol", "float", 1e-4, min=1e-8, max=1e-1, log=True)]},
    "ridge_classifier": {"task": "classification", "label": "Ridge Classifier", "cls": "sklearn.linear_model:RidgeClassifier",
                         "params": [P("alpha", "float", 1.0, min=1e-4, max=100, log=True), CW]},
    "sgd_classifier": {"task": "classification", "label": "SGD Classifier", "cls": "sklearn.linear_model:SGDClassifier",
                       "params": [P("loss", "choice", "hinge", choices=["hinge", "log_loss", "modified_huber", "squared_hinge", "perceptron"]),
                                  P("penalty", "choice", "l2", choices=["l2", "l1", "elasticnet"]), P("alpha", "float", 1e-4, min=1e-6, max=1, log=True),
                                  P("l1_ratio", "float", 0.15, min=0.0, max=1.0), P("learning_rate", "choice", "optimal", choices=["optimal", "constant", "invscaling", "adaptive"]),
                                  P("eta0", "float", 0.01, min=1e-5, max=1, log=True), P("max_iter", "int", 1000, min=100, max=10000), CW]},
    "linear_svc": {"task": "classification", "label": "Linear SVM", "cls": "sklearn.svm:LinearSVC",
                   "params": [P("C", "float", 1.0, min=1e-3, max=100, log=True), P("loss", "choice", "squared_hinge", choices=["squared_hinge", "hinge"]),
                              P("max_iter", "int", 2000, min=100, max=20000), CW]},
    "svm": {"task": "classification", "label": "Support Vector Machine", "cls": "sklearn.svm:SVC", "params": [*SVM, P("probability", "bool", True), CW]},
    "knn": {"task": "classification", "label": "K-Nearest Neighbors", "cls": "sklearn.neighbors:KNeighborsClassifier", "params": KNN},
    "naive_bayes": {"task": "classification", "label": "Gaussian Naive Bayes", "cls": "sklearn.naive_bayes:GaussianNB",
                    "params": [P("var_smoothing", "float", 1e-9, min=1e-12, max=1e-3, log=True)]},
    "bernoulli_nb": {"task": "classification", "label": "Bernoulli Naive Bayes", "cls": "sklearn.naive_bayes:BernoulliNB",
                     "params": [P("alpha", "float", 1.0, min=1e-3, max=10, log=True), P("binarize", "float", 0.0)]},
    "multinomial_nb": {"task": "classification", "label": "Multinomial Naive Bayes (counts, non-negative)", "cls": "sklearn.naive_bayes:MultinomialNB",
                       "params": [P("alpha", "float", 1.0, min=1e-3, max=10, log=True)]},
    "lda": {"task": "classification", "label": "Linear Discriminant Analysis", "cls": "sklearn.discriminant_analysis:LinearDiscriminantAnalysis",
            "params": [P("solver", "choice", "svd", choices=["svd", "lsqr", "eigen"])]},
    "qda": {"task": "classification", "label": "Quadratic Discriminant Analysis", "cls": "sklearn.discriminant_analysis:QuadraticDiscriminantAnalysis",
            "params": [P("reg_param", "float", 0.0, min=0.0, max=1.0)]},
    "decision_tree": {"task": "classification", "label": "Decision Tree", "cls": "sklearn.tree:DecisionTreeClassifier",
                      "params": [*TREE, P("criterion", "choice", "gini", choices=["gini", "entropy", "log_loss"]), CW]},
    "random_forest": {"task": "classification", "label": "Random Forest", "cls": "sklearn.ensemble:RandomForestClassifier",
                      "params": [*FOREST, P("criterion", "choice", "gini", choices=["gini", "entropy", "log_loss"]), CW]},
    "extra_trees": {"task": "classification", "label": "Extra Trees", "cls": "sklearn.ensemble:ExtraTreesClassifier",
                    "params": [*FOREST[:5], P("bootstrap", "bool", False), P("n_jobs", "int", -1), CW]},
    "adaboost": {"task": "classification", "label": "AdaBoost", "cls": "sklearn.ensemble:AdaBoostClassifier", "params": ADA},
    "gradient_boosting": {"task": "classification", "label": "Gradient Boosting", "cls": "sklearn.ensemble:GradientBoostingClassifier", "params": GBM},
    "hist_gradient_boosting": {"task": "classification", "label": "Histogram Gradient Boosting", "cls": "sklearn.ensemble:HistGradientBoostingClassifier",
                               "params": [*HGB, CW]},
    "xgboost": {"task": "classification", "label": "XGBoost", "cls": "xgboost:XGBClassifier", "params": [*XGB, P("scale_pos_weight", "float", 1.0, min=0.01, max=100, log=True)]},
    "lightgbm": {"task": "classification", "label": "LightGBM", "cls": "lightgbm:LGBMClassifier", "params": [*LGBM, CW]},
    "catboost": {"task": "classification", "label": "CatBoost", "cls": "catboost:CatBoostClassifier",
                 "params": [*CAT, P("auto_class_weights", "choice", "none", choices=["none", "Balanced", "SqrtBalanced"])]},
    "mlp_classifier": {"task": "classification", "label": "Neural network (scikit-learn MLP)", "cls": "sklearn.neural_network:MLPClassifier", "params": MLP},
    # ---- regression
    "linear_regression": {"task": "regression", "label": "Linear Regression", "cls": "sklearn.linear_model:LinearRegression",
                          "params": [P("fit_intercept", "bool", True), P("positive", "bool", False)]},
    "ridge": {"task": "regression", "label": "Ridge", "cls": "sklearn.linear_model:Ridge",
              "params": [P("alpha", "float", 1.0, min=1e-4, max=100, log=True), P("solver", "choice", "auto", choices=["auto", "svd", "cholesky", "lsqr", "sparse_cg", "sag", "saga"]), P("fit_intercept", "bool", True)]},
    "lasso": {"task": "regression", "label": "Lasso", "cls": "sklearn.linear_model:Lasso",
              "params": [P("alpha", "float", 1.0, min=1e-4, max=100, log=True), P("max_iter", "int", 1000, min=100, max=100000), P("selection", "choice", "cyclic", choices=["cyclic", "random"])]},
    "elastic_net": {"task": "regression", "label": "ElasticNet", "cls": "sklearn.linear_model:ElasticNet",
                    "params": [P("alpha", "float", 1.0, min=1e-4, max=100, log=True), P("l1_ratio", "float", 0.5, min=0.0, max=1.0), P("max_iter", "int", 1000, min=100, max=100000)]},
    "bayesian_ridge": {"task": "regression", "label": "Bayesian Ridge", "cls": "sklearn.linear_model:BayesianRidge",
                       "params": [P("max_iter", "int", 300, min=50, max=5000), P("alpha_1", "float", 1e-6, min=1e-9, max=1e-2, log=True), P("lambda_1", "float", 1e-6, min=1e-9, max=1e-2, log=True)]},
    "huber": {"task": "regression", "label": "Huber (robust to outliers)", "cls": "sklearn.linear_model:HuberRegressor",
              "params": [P("epsilon", "float", 1.35, min=1.0, max=5.0), P("alpha", "float", 1e-4, min=1e-6, max=1, log=True), P("max_iter", "int", 1000, min=100, max=10000)]},
    "sgd_regressor": {"task": "regression", "label": "SGD Regressor", "cls": "sklearn.linear_model:SGDRegressor",
                      "params": [P("loss", "choice", "squared_error", choices=["squared_error", "huber", "epsilon_insensitive", "squared_epsilon_insensitive"]),
                                 P("penalty", "choice", "l2", choices=["l2", "l1", "elasticnet"]), P("alpha", "float", 1e-4, min=1e-6, max=1, log=True),
                                 P("learning_rate", "choice", "invscaling", choices=["invscaling", "constant", "optimal", "adaptive"]), P("max_iter", "int", 1000, min=100, max=10000)]},
    "svr": {"task": "regression", "label": "Support Vector Regression", "cls": "sklearn.svm:SVR", "params": [*SVM, P("epsilon", "float", 0.1, min=0.0, max=5.0)]},
    "knn_regressor": {"task": "regression", "label": "K-Nearest Neighbors Regressor", "cls": "sklearn.neighbors:KNeighborsRegressor", "params": KNN},
    "decision_tree_regressor": {"task": "regression", "label": "Decision Tree Regressor", "cls": "sklearn.tree:DecisionTreeRegressor",
                                "params": [*TREE, P("criterion", "choice", "squared_error", choices=["squared_error", "friedman_mse", "absolute_error", "poisson"])]},
    "random_forest_regressor": {"task": "regression", "label": "Random Forest Regressor", "cls": "sklearn.ensemble:RandomForestRegressor",
                                "params": [*FOREST, P("criterion", "choice", "squared_error", choices=["squared_error", "absolute_error", "friedman_mse", "poisson"])]},
    "extra_trees_regressor": {"task": "regression", "label": "Extra Trees Regressor", "cls": "sklearn.ensemble:ExtraTreesRegressor",
                              "params": [*FOREST[:5], P("bootstrap", "bool", False), P("n_jobs", "int", -1)]},
    "adaboost_regressor": {"task": "regression", "label": "AdaBoost Regressor", "cls": "sklearn.ensemble:AdaBoostRegressor",
                           "params": [*ADA, P("loss", "choice", "linear", choices=["linear", "square", "exponential"])]},
    "gradient_boosting_regressor": {"task": "regression", "label": "Gradient Boosting Regressor", "cls": "sklearn.ensemble:GradientBoostingRegressor",
                                    "params": [*GBM, P("loss", "choice", "squared_error", choices=["squared_error", "absolute_error", "huber", "quantile"])]},
    "hist_gradient_boosting_regressor": {"task": "regression", "label": "Histogram Gradient Boosting Regressor", "cls": "sklearn.ensemble:HistGradientBoostingRegressor",
                                         "params": [*HGB, P("loss", "choice", "squared_error", choices=["squared_error", "absolute_error", "poisson", "gamma"])]},
    "xgboost_regressor": {"task": "regression", "label": "XGBoost Regressor", "cls": "xgboost:XGBRegressor",
                          "params": [*XGB, P("objective", "choice", "reg:squarederror", choices=["reg:squarederror", "reg:absoluteerror", "reg:pseudohubererror", "reg:squaredlogerror", "count:poisson"])]},
    "lightgbm_regressor": {"task": "regression", "label": "LightGBM Regressor", "cls": "lightgbm:LGBMRegressor",
                           "params": [*LGBM, P("objective", "choice", "regression", choices=["regression", "regression_l1", "huber", "poisson", "quantile"])]},
    "catboost_regressor": {"task": "regression", "label": "CatBoost Regressor", "cls": "catboost:CatBoostRegressor",
                           "params": [*CAT, P("loss_function", "choice", "RMSE", choices=["RMSE", "MAE", "Huber:delta=1.0", "Quantile", "Poisson"])]},
    "mlp_regressor": {"task": "regression", "label": "Neural network (scikit-learn MLP)", "cls": "sklearn.neural_network:MLPRegressor", "params": MLP},
    # ---- clustering
    "kmeans": {"task": "clustering", "label": "K-Means", "cls": "sklearn.cluster:KMeans",
               "params": [P("n_clusters", "int", 8, min=2, max=100), P("n_init", "int", 10, min=1, max=50), P("init", "choice", "k-means++", choices=["k-means++", "random"]),
                          P("max_iter", "int", 300, min=10, max=5000), P("algorithm", "choice", "lloyd", choices=["lloyd", "elkan"])]},
    "mini_batch_kmeans": {"task": "clustering", "label": "Mini-batch K-Means (large data)", "cls": "sklearn.cluster:MiniBatchKMeans",
                          "params": [P("n_clusters", "int", 8, min=2, max=100), P("batch_size", "int", 1024, min=64, max=100000), P("n_init", "int", 3, min=1, max=50)]},
    "dbscan": {"task": "clustering", "label": "DBSCAN", "cls": "sklearn.cluster:DBSCAN",
               "params": [P("eps", "float", 0.5, min=0.01, max=10), P("min_samples", "int", 5, min=1, max=100),
                          P("metric", "choice", "euclidean", choices=["euclidean", "manhattan", "cosine", "chebyshev"])]},
    "hdbscan": {"task": "clustering", "label": "HDBSCAN", "cls": "sklearn.cluster:HDBSCAN",
                "params": [P("min_cluster_size", "int", 5, min=2, max=1000), P("min_samples", "int", None, min=1, max=100),
                           P("cluster_selection_method", "choice", "eom", choices=["eom", "leaf"])]},
    "optics": {"task": "clustering", "label": "OPTICS", "cls": "sklearn.cluster:OPTICS",
               "params": [P("min_samples", "int", 5, min=2, max=100), P("xi", "float", 0.05, min=0.001, max=0.5)]},
    "mean_shift": {"task": "clustering", "label": "Mean Shift", "cls": "sklearn.cluster:MeanShift", "params": [P("bandwidth", "float", None, min=0.01, max=100)]},
    "spectral": {"task": "clustering", "label": "Spectral Clustering", "cls": "sklearn.cluster:SpectralClustering",
                 "params": [P("n_clusters", "int", 8, min=2, max=100), P("affinity", "choice", "rbf", choices=["rbf", "nearest_neighbors"])]},
    "birch": {"task": "clustering", "label": "BIRCH", "cls": "sklearn.cluster:Birch",
              "params": [P("n_clusters", "int", 3, min=2, max=100), P("threshold", "float", 0.5, min=0.01, max=10)]},
    "hierarchical": {"task": "clustering", "label": "Hierarchical Clustering", "cls": "sklearn.cluster:AgglomerativeClustering",
                     "params": [P("n_clusters", "int", 8, min=2, max=100), P("linkage", "choice", "ward", choices=["ward", "complete", "average", "single"]),
                                P("metric", "choice", "euclidean", choices=["euclidean", "manhattan", "cosine"])]},
    "gaussian_mixture": {"task": "clustering", "label": "Gaussian Mixture", "cls": "sklearn.mixture:GaussianMixture",
                         "params": [P("n_components", "int", 8, min=1, max=100), P("covariance_type", "choice", "full", choices=["full", "tied", "diag", "spherical"]),
                                    P("n_init", "int", 1, min=1, max=20), P("max_iter", "int", 100, min=10, max=5000)]},
    # ---- dimensionality reduction
    "pca": {"task": "dimensionality_reduction", "label": "PCA", "cls": "sklearn.decomposition:PCA",
            "params": [P("n_components", "int", 2, min=1, max=100), P("whiten", "bool", False), P("svd_solver", "choice", "auto", choices=["auto", "full", "randomized", "arpack"])]},
    "kernel_pca": {"task": "dimensionality_reduction", "label": "Kernel PCA", "cls": "sklearn.decomposition:KernelPCA",
                   "params": [P("n_components", "int", 2, min=1, max=100), P("kernel", "choice", "rbf", choices=["rbf", "poly", "sigmoid", "cosine", "linear"])]},
    "truncated_svd": {"task": "dimensionality_reduction", "label": "Truncated SVD", "cls": "sklearn.decomposition:TruncatedSVD", "params": [P("n_components", "int", 2, min=1, max=100)]},
    "fast_ica": {"task": "dimensionality_reduction", "label": "Independent components (FastICA)", "cls": "sklearn.decomposition:FastICA",
                 "params": [P("n_components", "int", 2, min=1, max=100), P("max_iter", "int", 400, min=50, max=5000)]},
    "nmf": {"task": "dimensionality_reduction", "label": "NMF (non-negative data)", "cls": "sklearn.decomposition:NMF",
            "params": [P("n_components", "int", 2, min=1, max=100), P("max_iter", "int", 400, min=50, max=5000)]},
    "isomap": {"task": "dimensionality_reduction", "label": "Isomap", "cls": "sklearn.manifold:Isomap",
               "params": [P("n_components", "int", 2, min=1, max=10), P("n_neighbors", "int", 5, min=2, max=100)]},
    "tsne": {"task": "dimensionality_reduction", "label": "t-SNE", "cls": "sklearn.manifold:TSNE",
             "params": [P("n_components", "int", 2, min=1, max=3), P("perplexity", "float", 30.0, min=2, max=100),
                        P("learning_rate", "choice", "auto", choices=["auto", "10", "100", "1000"]), P("max_iter", "int", 1000, min=250, max=5000)]},
    "umap": {"task": "dimensionality_reduction", "label": "UMAP", "cls": "umap:UMAP",
             "params": [P("n_components", "int", 2, min=1, max=100), P("n_neighbors", "int", 15, min=2, max=200), P("min_dist", "float", 0.1, min=0.0, max=1.0),
                        P("metric", "choice", "euclidean", choices=["euclidean", "manhattan", "cosine", "correlation"])]},
    # ---- anomaly detection
    "isolation_forest": {"task": "anomaly_detection", "label": "Isolation Forest", "cls": "sklearn.ensemble:IsolationForest",
                         "params": [P("n_estimators", "int", 200, min=10, max=2000), P("contamination", "choice", "auto", choices=["auto", "0.01", "0.05", "0.1"]),
                                    P("max_samples", "choice", "auto", choices=["auto", "0.5", "1.0"])]},
    "one_class_svm": {"task": "anomaly_detection", "label": "One-Class SVM", "cls": "sklearn.svm:OneClassSVM",
                      "params": [P("nu", "float", 0.05, min=0.001, max=0.5), P("kernel", "choice", "rbf", choices=["rbf", "linear", "poly", "sigmoid"]), P("gamma", "choice", "scale", choices=["scale", "auto"])]},
    "local_outlier_factor": {"task": "anomaly_detection", "label": "Local Outlier Factor", "cls": "sklearn.neighbors:LocalOutlierFactor",
                             "params": [P("n_neighbors", "int", 20, min=2, max=200), P("contamination", "choice", "auto", choices=["auto", "0.01", "0.05", "0.1"]), P("novelty", "bool", True)]},
    "elliptic_envelope": {"task": "anomaly_detection", "label": "Elliptic Envelope (Gaussian data)", "cls": "sklearn.covariance:EllipticEnvelope",
                          "params": [P("contamination", "float", 0.1, min=0.001, max=0.5)]},
}

# Ensembles combine other algorithms from this catalog, each with its library defaults.
_CLF_BASE = ["logistic_regression", "random_forest", "extra_trees", "hist_gradient_boosting", "xgboost", "lightgbm", "catboost",
             "knn", "svm", "naive_bayes", "decision_tree", "gradient_boosting", "mlp_classifier", "lda"]
_REG_BASE = ["ridge", "lasso", "elastic_net", "random_forest_regressor", "extra_trees_regressor", "hist_gradient_boosting_regressor",
             "xgboost_regressor", "lightgbm_regressor", "catboost_regressor", "knn_regressor", "svr", "gradient_boosting_regressor",
             "mlp_regressor", "linear_regression"]
ALGORITHMS.update({
    "voting_classifier": {"task": "classification", "label": "Voting ensemble", "cls": "sklearn.ensemble:VotingClassifier", "ensemble": True,
                          "params": [P("estimators", "multi", ["logistic_regression", "random_forest", "hist_gradient_boosting"], choices=_CLF_BASE),
                                     P("voting", "choice", "soft", choices=["soft", "hard"])]},
    "stacking_classifier": {"task": "classification", "label": "Stacking ensemble", "cls": "sklearn.ensemble:StackingClassifier", "ensemble": True,
                            "params": [P("estimators", "multi", ["random_forest", "hist_gradient_boosting", "knn"], choices=_CLF_BASE),
                                       P("final_estimator", "choice", "logistic_regression", choices=["logistic_regression", "random_forest", "hist_gradient_boosting"]),
                                       P("cv", "int", 5, min=2, max=10), P("passthrough", "bool", False)]},
    "voting_regressor": {"task": "regression", "label": "Voting ensemble (average)", "cls": "sklearn.ensemble:VotingRegressor", "ensemble": True,
                         "params": [P("estimators", "multi", ["ridge", "random_forest_regressor", "hist_gradient_boosting_regressor"], choices=_REG_BASE)]},
    "stacking_regressor": {"task": "regression", "label": "Stacking ensemble", "cls": "sklearn.ensemble:StackingRegressor", "ensemble": True,
                           "params": [P("estimators", "multi", ["random_forest_regressor", "hist_gradient_boosting_regressor", "knn_regressor"], choices=_REG_BASE),
                                      P("final_estimator", "choice", "ridge", choices=["ridge", "linear_regression", "random_forest_regressor"]),
                                      P("cv", "int", 5, min=2, max=10), P("passthrough", "bool", False)]},
})

# Forecasting models live in the classic engine (kerniq_classic.forecast); "forecast" marks them for the form and the API.
ALGORITHMS.update({
    "seasonal_naive": {"task": "forecasting", "label": "Seasonal naive (baseline)", "cls": "kerniq_classic.forecast:SeasonalNaive", "forecast": True,
                       "params": []},
    "ets": {"task": "forecasting", "label": "Exponential smoothing (ETS)", "cls": "kerniq_classic.forecast:ETS", "forecast": True,
            "params": [P("trend", "choice", "add", choices=["none", "add", "mul"]), P("damped", "bool", True),
                       P("seasonal", "choice", "add", choices=["none", "add", "mul"])]},
    "arima": {"task": "forecasting", "label": "ARIMA (seasonal)", "cls": "kerniq_classic.forecast:ARIMA", "forecast": True,
              "params": [P("p", "int", 1, min=0, max=5), P("d", "int", 1, min=0, max=2), P("q", "int", 1, min=0, max=5),
                         P("P", "int", 0, min=0, max=2), P("D", "int", 0, min=0, max=1), P("Q", "int", 0, min=0, max=2)]},
    "lag_gbm": {"task": "forecasting", "label": "Gradient boosting on lags", "cls": "kerniq_classic.forecast:LagGBM", "forecast": True,
                "params": [P("lags", "int", 12, min=1, max=120), P("max_iter", "int", 300, min=10, max=2000),
                           P("learning_rate", "float", 0.05, min=0.001, max=1.0, log=True)]},
})
FORECAST_FREQS = ["h", "D", "W", "MS", "QS", "YS"]

TASKS = ["classification", "regression", "forecasting", "clustering", "dimensionality_reduction", "anomaly_detection"]
SUPERVISED = {"classification", "regression"}

PREPROCESSING_STEPS: dict[str, dict] = {
    "drop_duplicates": {"label": "Remove duplicates", "group": "Cleaning", "stage": "rows", "params": []},
    "drop_columns": {"label": "Drop columns", "group": "Cleaning", "stage": "rows", "params": [P("columns", "columns", [])]},
    "filter_rows": {"label": "Filter rows", "group": "Cleaning", "stage": "rows",
                    "params": [P("query", "text", "", placeholder="age >= 18 and country == 'MA'")]},
    "drop_missing": {"label": "Drop missing values", "group": "Missing values", "stage": "rows",
                     "params": [P("columns", "columns", []), P("axis", "choice", "rows", choices=["rows", "columns"]),
                                P("max_missing_pct", "float", 0.0, min=0.0, max=100.0)]},
    "fill_forward": {"label": "Fill gaps from neighbours (time order)", "group": "Missing values", "stage": "rows",
                     "params": [P("columns", "columns", []), P("direction", "choice", "forward", choices=["forward", "backward", "interpolate"]),
                                P("order_by", "text", "", placeholder="Optional column to sort by first")]},
    "impute": {"label": "Fill missing values", "group": "Missing values", "stage": "fit",
               "params": [P("columns", "columns", []), P("strategy", "choice", "median", choices=["mean", "median", "most_frequent", "constant", "knn", "iterative"]),
                          P("fill_value", "text", "", placeholder="Value for the constant strategy"), P("k", "int", 5, min=1, max=50),
                          P("add_indicator", "bool", False)]},
    "encode": {"label": "Encode categories", "group": "Encoding", "stage": "fit",
               "params": [P("columns", "columns", []), P("method", "choice", "onehot", choices=["onehot", "ordinal", "label", "target", "frequency"]),
                          P("max_categories", "int", 50, min=2, max=1000), P("drop", "choice", "none", choices=["none", "first", "if_binary"])]},
    "scale": {"label": "Scale numbers", "group": "Scaling", "stage": "fit",
              "params": [P("columns", "columns", []), P("method", "choice", "standard", choices=["standard", "minmax", "robust", "maxabs"],
                                                                choice_labels={"standard": "standard (z-score)"})]},
    "normalize": {"label": "Normalize rows (L1, L2, max)", "group": "Scaling", "stage": "fit",
                  "params": [P("columns", "columns", []), P("norm", "choice", "l2", choices=["l2", "l1", "max"])]},
    "power_transform": {"label": "Make distributions normal", "group": "Scaling", "stage": "fit",
                        "params": [P("columns", "columns", []),
                                   P("method", "choice", "yeo-johnson", choices=["yeo-johnson", "box-cox", "quantile-normal", "quantile-uniform"])]},
    "log_transform": {"label": "Log transform", "group": "Feature engineering", "stage": "fit", "params": [P("columns", "columns", [])]},
    "create_feature": {"label": "Create feature", "group": "Feature engineering", "stage": "rows",
                       "params": [P("name", "text", ""), P("expression", "text", "", placeholder="income / (age + 1)")]},
    "datetime_features": {"label": "Date and time parts", "group": "Feature engineering", "stage": "rows",
                          "params": [P("columns", "columns", []), P("parts", "choice", "date", choices=["date", "date+time", "all"]), P("drop_original", "bool", True)]},
    "polynomial": {"label": "Polynomial and interaction features", "group": "Feature engineering", "stage": "fit",
                   "params": [P("columns", "columns", []), P("degree", "int", 2, min=2, max=4), P("interaction_only", "bool", False)]},
    "binning": {"label": "Bin numbers into ranges", "group": "Feature engineering", "stage": "fit",
                "params": [P("columns", "columns", []), P("n_bins", "int", 5, min=2, max=100), P("strategy", "choice", "quantile", choices=["quantile", "uniform", "kmeans"])]},
    "text_tfidf": {"label": "Text to TF-IDF features", "group": "Feature engineering", "stage": "fit",
                   "params": [P("columns", "columns", []), P("max_features", "int", 500, min=10, max=50000), P("ngram_max", "int", 1, min=1, max=3),
                              P("min_df", "int", 1, min=1, max=100)]},
    "select_features": {"label": "Select features", "group": "Feature selection", "stage": "fit",
                        "params": [P("method", "choice", "f_test", choices=["f_test", "mutual_info", "chi2", "variance", "correlation", "l1_model", "tree_importance", "rfe"]),
                                   P("k", "int", 10, min=1, max=1000), P("threshold", "float", 0.0, min=0.0, max=1.0)]},
    "clip_outliers": {"label": "Cap outliers", "group": "Outliers", "stage": "fit",
                      "params": [P("columns", "columns", []), P("method", "choice", "iqr", choices=["iqr", "zscore", "percentile"], choice_labels={"iqr": "IQR", "zscore": "z-score"}),
                                 P("factor", "float", 1.5, min=0.5, max=10), P("lower_pct", "float", 1.0, min=0.0, max=49.0),
                                 P("upper_pct", "float", 99.0, min=51.0, max=100.0)]},
    "remove_outliers": {"label": "Remove outlier rows", "group": "Outliers", "stage": "train_rows",
                        "params": [P("columns", "columns", []), P("method", "choice", "iqr", choices=["iqr", "zscore", "percentile"], choice_labels={"iqr": "IQR", "zscore": "z-score"}),
                                   P("factor", "float", 1.5, min=0.5, max=10), P("lower_pct", "float", 1.0, min=0.0, max=49.0),
                                   P("upper_pct", "float", 99.0, min=51.0, max=100.0)]},
    "smote": {"label": "Balance classes", "group": "Sampling", "stage": "train_rows",
              "params": [P("method", "choice", "smote", choices=["smote", "borderline_smote", "adasyn", "smote_tomek", "random_over", "random_under", "near_miss"]),
                         P("k_neighbors", "int", 5, min=1, max=50)]},
    "join": {"label": "Join another dataset", "group": "Combine and reshape", "stage": "rows",
             "params": [P("dataset", "dataset", ""), P("left_on", "text", "", placeholder="Key column in this dataset, e.g. customer_id"),
                        P("right_on", "text", "", placeholder="Key column in the other dataset (blank: same name)"),
                        P("how", "choice", "left", choices=["left", "inner", "outer"]), P("suffix", "text", "_right")]},
    "group_aggregate": {"label": "Group and aggregate", "group": "Combine and reshape", "stage": "rows",
                        "params": [P("group_by", "columns", []),
                                   P("aggregations", "text", "", placeholder="amount:sum, amount:mean, order_id:count")]},
    "pivot": {"label": "Pivot (long to wide)", "group": "Combine and reshape", "stage": "rows",
              "params": [P("index", "columns", []), P("columns_from", "text", "", placeholder="Column whose values become new columns"),
                         P("values", "text", "", placeholder="Column with the values to fill in"),
                         P("aggfunc", "choice", "mean", choices=["mean", "sum", "count", "min", "max", "first"])]},
    "unpivot": {"label": "Unpivot (wide to long)", "group": "Combine and reshape", "stage": "rows",
                "params": [P("id_columns", "columns", []), P("value_columns", "columns", []), P("var_name", "text", "variable"),
                           P("value_name", "text", "value")]},
    "text_clean": {"label": "Clean text", "group": "Cleaning", "stage": "rows",
                   "params": [P("columns", "columns", []), P("lowercase", "bool", True), P("strip", "bool", True),
                              P("remove_punctuation", "bool", False), P("remove_digits", "bool", False), P("collapse_spaces", "bool", True),
                              P("pattern", "text", "", placeholder="Optional regex to replace, e.g. https?://\\S+"),
                              P("replacement", "text", "")]},
    "lag_features": {"label": "Lag and rolling features (time series)", "group": "Feature engineering", "stage": "rows",
                     "params": [P("columns", "columns", []), P("order_by", "text", "", placeholder="Time column to sort by"),
                                P("group_by", "text", "", placeholder="Optional series id, e.g. store_id"),
                                P("lags", "text", "1", placeholder="1, 7"), P("windows", "text", "", placeholder="3, 7"),
                                P("stats", "choice", "mean", choices=["mean", "mean+std", "mean+std+min+max"])]},
    "custom_python": {"label": "Custom Python", "group": "Custom", "stage": "rows",
                      "params": [P("code", "code", "def transform(df):\n    # df is a pandas DataFrame\n    return df\n")]},
}

AGGREGATIONS = ["sum", "mean", "median", "min", "max", "count", "nunique", "std", "first", "last"]

# Scoring names (scikit-learn scorer strings) offered for cross-validation and search.
SCORING: dict[str, list[str]] = {
    "classification": ["f1_weighted", "f1_macro", "accuracy", "balanced_accuracy", "precision_weighted", "recall_weighted",
                       "roc_auc_ovr_weighted", "average_precision", "neg_log_loss", "matthews_corrcoef"],
    "regression": ["neg_root_mean_squared_error", "neg_mean_absolute_error", "r2", "neg_mean_absolute_percentage_error",
                   "neg_median_absolute_error", "explained_variance", "neg_mean_squared_log_error"],
}
SPLIT_METHODS = ["random", "time", "group"]
CV_STRATEGIES = ["auto", "kfold", "stratified", "repeated", "group", "timeseries"]



# AutoML's default candidates (the classic engine skips SVM and KNN above 20k training rows).
AUTOML_CANDIDATES = {
    "classification": ["logistic_regression", "random_forest", "extra_trees", "hist_gradient_boosting", "xgboost", "lightgbm", "knn", "svm"],
    "regression": ["ridge", "random_forest_regressor", "extra_trees_regressor", "hist_gradient_boosting_regressor", "xgboost_regressor",
                   "lightgbm_regressor", "knn_regressor", "svr"],
}
