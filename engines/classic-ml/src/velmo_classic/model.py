"""The saved model bundle: preprocessing + estimator, usable on raw input rows."""

from __future__ import annotations

import pandas as pd


class VelmoModel:
    def __init__(self, task, features, row_steps, preprocessor, estimator, target_encoder, target):
        self.task = task
        self.features = features
        # Steps that work row by row are replayed on new input. Joined tables are kept inside the model,
        # so predictions look up the same values the model was trained with.
        replayed = ("create_feature", "drop_columns", "text_clean", "join", "change_type", "datetime_features")
        self.row_steps = [s for s in row_steps if s["type"] in replayed]
        # Every input row needs a prediction, so unreadable values become missing here instead of dropping the row.
        self.row_steps = [{**s, "params": {**s["params"], "if_invalid": "missing"}}
                          if s["type"] == "change_type" and s.get("params", {}).get("if_invalid") == "drop_rows" else s for s in self.row_steps]
        from velmo_classic.preprocess import load_tables

        self.tables = load_tables(self.row_steps)
        self.preprocessor = preprocessor
        self.estimator = estimator
        self.target_encoder = target_encoder
        self.target = target

    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        from velmo_classic.preprocess import apply_row_steps

        df = apply_row_steps(df.copy(), self.row_steps, getattr(self, "tables", None))
        missing = [c for c in self.features if c not in df.columns]
        if missing:
            raise ValueError(f"Missing input columns: {', '.join(missing)}")
        return self.preprocessor.transform(df[self.features])

    def predict(self, df: pd.DataFrame) -> list:
        X = self._prepare(df)
        if self.task in ("classification", "regression", "anomaly_detection"):
            pred = self.estimator.predict(X)
        elif self.task == "clustering":
            pred = self.estimator.predict(X) if hasattr(self.estimator, "predict") else self.estimator.fit_predict(X)
        else:
            pred = self.estimator.transform(X) if hasattr(self.estimator, "transform") else self.estimator.fit_transform(X)
            return [list(map(float, r)) for r in pred]
        if self.task == "classification" and self.target_encoder.le is not None:
            return [str(v) for v in self.target_encoder.le.inverse_transform(pred.astype(int))]
        return [v.item() if hasattr(v, "item") else v for v in pred]

    def predict_proba(self, df: pd.DataFrame) -> list[dict] | None:
        if self.task != "classification" or not hasattr(self.estimator, "predict_proba"):
            return None
        proba = self.estimator.predict_proba(self._prepare(df))
        classes = self.target_encoder.classes or [str(c) for c in getattr(self.estimator, "classes_", range(proba.shape[1]))]
        return [dict(zip(classes, map(float, row), strict=False)) for row in proba]


KerniqModel = VelmoModel  # the class's old name, in models saved before the rename


class MultiTargetModel(VelmoModel):
    """Several numeric targets predicted together; each prediction is a {target: value} mapping."""

    def predict(self, df: pd.DataFrame) -> list:
        pred = self.estimator.predict(self._prepare(df))
        return [{t: float(v) for t, v in zip(self.target, row, strict=True)} for row in pred]

    def predict_proba(self, df: pd.DataFrame):
        return None
