"""Export a trained classic model to other formats."""

from __future__ import annotations

import pickle
from pathlib import Path

import joblib
import numpy as np


class ExportError(Exception):
    pass


def to_pickle(model_path: Path, out: Path) -> Path:
    bundle = joblib.load(model_path)
    with out.open("wb") as fh:
        pickle.dump(bundle, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return out


def to_onnx(model_path: Path, out: Path) -> tuple[Path, dict]:
    """ONNX export of the estimator. Inputs are the *preprocessed* numeric features, so
    the preprocessing pipeline runs before the ONNX graph (its feature list is stored in meta)."""
    bundle = joblib.load(model_path)
    est = bundle.estimator
    n_features = len(bundle.preprocessor.output_columns_)
    from skl2onnx.common.data_types import FloatTensorType

    initial = [("input", FloatTensorType([None, n_features]))]
    name = type(est).__module__.split(".")[0]
    if name in ("xgboost", "lightgbm"):
        from onnxmltools.convert.common.data_types import FloatTensorType as MLFloat

        initial = [("input", MLFloat([None, n_features]))]
    try:
        if name == "xgboost":
            import copy

            from onnxmltools.convert import convert_xgboost

            est = copy.deepcopy(est)
            est.get_booster().feature_names = None  # the converter wants f0, f1, ...
            onx = convert_xgboost(est, initial_types=initial, target_opset=15)
        elif name == "lightgbm":
            from onnxmltools.convert import convert_lightgbm

            onx = convert_lightgbm(est, initial_types=initial, target_opset=15, zipmap=False)
        elif name == "catboost":
            est.save_model(str(out), format="onnx")
            return out, {"inputs": bundle.preprocessor.output_columns_}
        else:
            from skl2onnx import to_onnx as sk_to_onnx

            options = {id(est): {"zipmap": False}} if hasattr(est, "predict_proba") else None
            onx = sk_to_onnx(est, initial_types=initial, target_opset=17, options=options)
    except Exception as exc:  # noqa: BLE001
        raise ExportError(f"{type(est).__name__} can't be converted to ONNX: {exc}") from exc
    out.write_bytes(onx.SerializeToString())
    return out, {"inputs": bundle.preprocessor.output_columns_}


def verify_onnx(model_path: Path, onnx_path: Path, sample) -> float:
    """Run the ONNX model next to the original and return the share of matching predictions."""
    import onnxruntime as ort

    bundle = joblib.load(model_path)
    Xdf = bundle.preprocessor.transform(sample[bundle.features])
    X = Xdf.to_numpy(dtype=np.float32)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = np.asarray(sess.run(None, {sess.get_inputs()[0].name: X})[0]).reshape(len(X), -1)[:, 0]
    want = np.asarray(bundle.estimator.predict(Xdf)).reshape(-1)
    if bundle.task == "regression":
        return float(np.mean(np.isclose(got, want, rtol=1e-3, atol=1e-3)))
    return float(np.mean(got.astype(str) == want.astype(str)) if got.dtype.kind not in "iuf" else np.mean(got == want))
