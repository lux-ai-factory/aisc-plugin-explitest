"""Generate deterministic test fixtures under tests/files/<case>/.

Each case folder is self-contained: an ONNX classification model, train + test
CSV datasets, a features+target+date datashape payload, and a webapp-importable
``config.json`` built from the real ``ConfigForm`` model.

Regenerate with:

    uv run python tests/generate_files.py

A tests/conftest.py hook regenerates missing fixtures automatically at
collection time, so a fresh clone only needs ``uv sync && pytest``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402  # sys.path patched above for standalone runs
import pandas as pd  # noqa: E402

from explitest_plugin.config_form import ConfigForm  # noqa: E402

FILES = Path(__file__).resolve().parent / "files"

RNG = np.random.default_rng(42)

N_FEATURES = 4


def _onnx_model_bytes(n_features: int = N_FEATURES, n_classes: int = 2) -> bytes:
    """Build a small synthetic ONNX linear classifier (same shape tests need)."""
    from onnx import TensorProto, helper

    X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, n_features])
    Y = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [None, n_classes])

    W = (RNG.standard_normal((n_features, n_classes)) * 0.1).astype(np.float32)
    b = np.zeros(n_classes, dtype=np.float32)

    W_init = helper.make_tensor(
        "W", TensorProto.FLOAT, [n_features, n_classes], W.flatten().tolist()
    )
    b_init = helper.make_tensor("b", TensorProto.FLOAT, [n_classes], b.tolist())

    matmul = helper.make_node("MatMul", ["input", "W"], ["matmul_out"])
    add = helper.make_node("Add", ["matmul_out", "b"], ["logits"])

    graph = helper.make_graph([matmul, add], "synthetic_model", [X], [Y], [W_init, b_init])

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 9  # onnxruntime 1.25 rejects onnx>=1.23 default IR 14
    return model.SerializeToString()


def _dataset_bytes(
    n_features: int = N_FEATURES, n_rows: int = 30, include_date: bool = False
) -> bytes:
    """Deterministic binary classification CSV (feat0..N, target, optional date)."""
    data: dict[str, object] = {}
    for i in range(n_features):
        data[f"feat{i}"] = RNG.uniform(0, 100, n_rows)
    data["target"] = RNG.integers(0, 2, n_rows)
    if include_date:
        data["date"] = pd.date_range("2020-01-01", periods=n_rows, freq="D")
    return pd.DataFrame(data).to_csv(index=False).encode("utf-8")


def _datashape_payload(df: pd.DataFrame) -> dict:
    """Derive a datashape payload (features/target/date) from a test DataFrame."""
    features = []
    for col_name in df.columns:
        col_data = df[col_name]
        dtype = str(col_data.dtype)
        if pd.api.types.is_datetime64_any_dtype(col_data):
            semantic_type = "datetime"
        elif pd.api.types.is_object_dtype(col_data) or pd.api.types.is_string_dtype(col_data):
            semantic_type = "categorical"
        elif col_data.nunique() <= 20:
            semantic_type = "categorical"
        else:
            semantic_type = "numeric"

        role = "feature"
        if col_name == "target":
            role = "target"
        elif col_name == "date":
            role = "date"

        entry: dict = {
            "name": col_name,
            "dtype": dtype,
            "semantic_type": semantic_type,
            "role": role,
            "null_count": int(col_data.isna().sum()),
            "unique_count": int(col_data.nunique()),
        }
        if semantic_type == "numeric":
            entry.update(
                {
                    "min": float(col_data.min()),
                    "max": float(col_data.max()),
                    "mean": float(col_data.mean()),
                    "std": float(col_data.std()),
                }
            )
        else:
            categories = [c for c in col_data.dropna().unique().tolist()]
            entry["categories"] = categories
            entry["category_mapping"] = {str(c): str(c) for c in categories}
        features.append(entry)
    return {"features": features}


def _write_case(name: str, *, test_csv: bytes, datashape: dict) -> None:
    out = FILES / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.onnx").write_bytes(_onnx_model_bytes())
    (out / "train.csv").write_bytes(_dataset_bytes())
    (out / "test.csv").write_bytes(test_csv)
    (out / "datashape.json").write_text(json.dumps(datashape) + "\n")
    (out / "config.json").write_text(json.dumps(ConfigForm().model_dump(), indent=2) + "\n")


def main() -> None:
    FILES.mkdir(parents=True, exist_ok=True)

    # default: happy path — test set carries the date axis.
    test_csv = _dataset_bytes(include_date=True)
    _write_case("default", test_csv=test_csv, datashape=_datashape_payload(_frame(test_csv)))

    # malformed: invalid test CSV bytes -> provider error path.
    _write_case(
        "malformed",
        test_csv=b"not a csv or parquet",
        datashape=_datashape_payload(_frame(test_csv)),
    )

    print(f"Generated cases under {FILES}")


def _frame(csv_bytes: bytes) -> pd.DataFrame:
    import io

    return pd.read_csv(io.BytesIO(csv_bytes))


if __name__ == "__main__":
    main()
