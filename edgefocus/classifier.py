"""TensorFlow Lite fatigue classifier used at the edge (and by the cloud baseline).

The interpreter is loaded from whichever runtime is installed, in this order:
``ai_edge_litert`` (the current name of TFLite runtime, has aarch64 wheels for
Raspberry Pi OS), the legacy ``tflite_runtime``, then full TensorFlow.
Feature standardisation is baked into the model, so callers pass raw window
features in the order given by the metadata JSON.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np


def _load_interpreter(model_path: str, num_threads: int):
    """Create a TFLite interpreter *without* the default XNNPACK delegate.

    MediaPipe ships its own TFLite/XNNPACK runtime in the same process; letting
    LiteRT initialise a second XNNPACK instance crashed the process (segfault)
    on Windows. The fatigue model has only a few dozen weights, so the builtin
    kernels are just as fast.
    """
    try:
        from ai_edge_litert.interpreter import Interpreter, OpResolverType
        backend = "ai_edge_litert"
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter, OpResolverType
            backend = "tflite_runtime"
        except ImportError:
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter
            OpResolverType = tf.lite.experimental.OpResolverType
            backend = "tensorflow"
    interp = Interpreter(model_path=model_path, num_threads=num_threads,
                         experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    return interp, backend


class FatigueClassifier:
    def __init__(self, model_path: str, meta_path: str, num_threads: int = 1):
        self.meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        self.feature_names: list[str] = self.meta["features"]
        self.classes: list[str] = self.meta["classes"]
        self.severity = np.asarray(self.meta.get("severity", np.linspace(0, 1, len(self.classes))),
                                   dtype=np.float32)
        self.interp, self.backend = _load_interpreter(model_path, num_threads)
        self.interp.allocate_tensors()
        self._in = self.interp.get_input_details()[0]
        self._out = self.interp.get_output_details()[0]
        self.last_ms = 0.0

    def _quant_in(self, x: np.ndarray) -> np.ndarray:
        if self._in["dtype"] == np.float32:
            return x.astype(np.float32)
        scale, zero = self._in["quantization"]
        return np.clip(np.round(x / scale + zero), np.iinfo(self._in["dtype"]).min,
                       np.iinfo(self._in["dtype"]).max).astype(self._in["dtype"])

    def _dequant_out(self, y: np.ndarray) -> np.ndarray:
        if self._out["dtype"] == np.float32:
            return y
        scale, zero = self._out["quantization"]
        return (y.astype(np.float32) - zero) * scale

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """``x`` is (n_features,) or (batch, n_features). Returns class probabilities."""
        x = np.atleast_2d(np.asarray(x, dtype=np.float32))
        out = []
        t0 = time.perf_counter()
        for row in x:   # model is exported with batch size 1 for the edge
            self.interp.set_tensor(self._in["index"], self._quant_in(row[None, :]))
            self.interp.invoke()
            out.append(self._dequant_out(self.interp.get_tensor(self._out["index"]))[0])
        self.last_ms = (time.perf_counter() - t0) * 1000 / max(len(x), 1)
        return np.asarray(out)

    def fatigue_score(self, probs: np.ndarray) -> float:
        """Expected severity in [0, 1]: 0 = alert, 1 = drowsy."""
        return float(np.dot(probs, self.severity))
