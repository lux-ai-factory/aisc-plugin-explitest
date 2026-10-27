from datetime import datetime
from typing import Any, cast

from aisc_plugin_interface import (
    BaseEvaluationPlugin,
    evaluation_input,
    InputType,
    MetricVisualization,
    ChartType,
)

from .config_form import ConfigForm
from .data_input_provider import DataFrameProvider, dataframe_iter
from .model_input_provider import OnnxInputProvider, OnnxModelSession
from .utils import add_metrics, group_metrics


@add_metrics
@evaluation_input(
    name="datashape",
    label="Data Shape",
    input_type=InputType.DATASHAPE,
    required=False,
)
@evaluation_input(
    name="test-dataset",
    label="Test Dataset",
    input_provider_class=DataFrameProvider,
    input_type=InputType.DATASET,
    required=True,
)
@evaluation_input(
    name="train-dataset",
    label="Train Dataset",
    input_provider_class=DataFrameProvider,
    input_type=InputType.DATASET,
    required=True,
)
@evaluation_input(
    name="model",
    label="Model",
    input_provider_class=OnnxInputProvider,
    input_type=InputType.MODEL,
    required=True,
)
class ExpliTestPlugin(BaseEvaluationPlugin[ConfigForm]):
    plugin_name = "Explainability"

    description = (
        "Evaluates the quality of model explanations (XAI) produced by multiple "
        "explainers on a trained ONNX model, reporting faithfulness, robustness, "
        "complexity and performance per explainer.\n\n"
        "**Try it:** upload train/test datasets and an ONNX model, and attach the "
        "project's **Data Shape** so the target column is resolved automatically."
    )

    ui_icon = "search_insights"

    xai_metric_names = [
        "Faithfulness",
        "Robustness",
        "Complexity",
        "Performance",
    ]

    explainer_names = [
        "tabular_ablation",
        "feature_ablation",
        # "shapley_sampling",
        "lime_tabular",
        # "kernel_shap",
        # "sampling_shap",
        "shap",
    ]

    @classmethod
    def metric_names(cls) -> list[str]:
        return cls.xai_metric_names

    @staticmethod
    def _datashape_features(payload: Any) -> list[dict[str, Any]]:
        """Normalize a datashape payload to a list of feature dicts.

        Accepts a full ``DataShape`` payload and the default features-only
        payload the platform emits (``{"features": [...]}``).
        """
        if not isinstance(payload, dict):
            return []
        raw_features = payload.get("features")
        if not isinstance(raw_features, list):
            return []
        return [cast("dict[str, Any]", f) for f in raw_features if isinstance(f, dict)]

    def _read_datashape(self) -> tuple[str, str | None, list[str]]:
        """Resolve (target, date, feature columns) from the datashape input.

        The datashape component's ``json_value`` is the feature schema: a full
        ``DataShape`` payload or the default features-only payload
        (``{"features": [...]}``).  Feature ``role`` designates the target, the
        optional date axis, and the model features.

        Returns:
            Tuple of (target column, date column or None, feature columns).

        Raises:
            ValueError: If the datashape input is missing or has no target.
        """
        payload = self.get_input_data("datashape")
        if payload is None:
            raise ValueError(
                "The Data Shape input is required for evaluation. "
                "Create a data shape from the uploaded dataset on the project "
                "Settings page and attach it as an evaluation input."
            )

        features = self._datashape_features(payload)
        if not features:
            raise ValueError(
                "The Data Shape input carries no features; a data shape must be "
                "derived from a dataset on the project Settings page."
            )

        target_col = next(
            (str(f.get("name")) for f in features if f.get("role") == "target"),
            None,
        )
        if target_col is None:
            raise ValueError(
                "The Data Shape must designate a target feature (a feature with role 'target')."
            )

        date_feature = next((str(f.get("name")) for f in features if f.get("role") == "date"), None)
        columns_features = [str(f.get("name")) for f in features if f.get("role") == "feature"]

        return target_col, date_feature, columns_features

    def compute_performance(self, x_test, y_true, model, date=None):
        import numpy as np
        from sklearn.metrics import f1_score

        if date is None:
            date = datetime.now()

        y_pred = np.argmax(model.predict(x_test, probabilities=True), axis=1)
        per_score = f1_score(y_true, y_pred, zero_division=0, average="weighted")

        return [
            {
                "Performance": {
                    "score": per_score,
                    "time": date,
                    "dimensions": {"explainer": explainer},
                }
            }
            for explainer in self.explainer_names
        ]

    def xai_metrics(self, x_train, x_test, y_true, model, date=None):
        import numpy as np
        import pandas as pd
        from .trustworthiness_xai import (
            evaluate_tabular_model,
            rank_and_select_top_k,
            _infer_metric_category,
            EXPLAINER_NAMES,
        )

        if date is None:
            date = datetime.now()

        it_explainer_names = self.progress_bar(
            EXPLAINER_NAMES,
            desc="Evaluating each Explainer",
            start=1,
            total=len(EXPLAINER_NAMES),
        )

        _, summary_rows = evaluate_tabular_model(
            model=model,
            bg_tab=x_train,
            x_tab=x_test,
            explainer_names=it_explainer_names,  # ty: ignore[invalid-argument-type]
        )

        explainability_metrics = pd.DataFrame(summary_rows)

        # save xai metrics as artifact
        artifact = explainability_metrics.copy()
        artifact.insert(
            artifact.columns.get_loc("metric") + 1,
            "metric_category",
            artifact["metric"].map(_infer_metric_category),
        )

        self.upload_artifact(
            "xai_metrics.csv",
            artifact.to_csv(index=False).encode("utf-8"),
        )
        del artifact

        _, top_k_aggregated_metrics, _ = rank_and_select_top_k(
            explainability_metrics,
            coeffs={"F": 1.0, "R": 1.0, "C": 1.0, "P": 1.0},
            k=100,
        )

        values = (
            top_k_aggregated_metrics[["explainer", *self.xai_metric_names[:-1]]]
            .replace({np.nan: None})
            .to_dict(orient="records")
        )

        metrics = []
        for row in values:
            explainer = row.pop("explainer", None)
            metrics.extend(
                {
                    metric_name: {
                        "score": score,
                        "time": date,
                        "dimensions": {"explainer": explainer},
                    }
                }
                for metric_name, score in row.items()
                if explainer in self.explainer_names
            )

        return metrics

    def evaluate(self, config_data: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
        import pandas as pd
        from onnxruntime import InferenceSession
        from sklearn.model_selection import train_test_split

        config = self.validate_config_form_data(config_data)

        target_col, date_feature, columns_features = self._read_datashape()
        frequency = config.frequency
        window_size = config.window_size

        try:
            df_train = self.get_input_data("train-dataset")
        except Exception:
            self.logger.exception("Failed to load train dataset")
            raise
        assert isinstance(df_train, pd.DataFrame)

        try:
            df_test = self.get_input_data("test-dataset")
        except Exception:
            self.logger.exception("Failed to load test dataset")
            raise
        assert isinstance(df_test, pd.DataFrame)

        x_train = df_train[columns_features]
        x_test = df_test[columns_features]
        y_true = df_test[target_col].to_numpy()

        dates_masks = list(dataframe_iter(df_test, date_feature, frequency, window_size))
        default_date = dates_masks[-1][0] or datetime.now()

        session = self.get_input_data("model")
        assert isinstance(session, InferenceSession)
        model_session = OnnxModelSession(session)

        # Performance metrics
        metrics = self.compute_performance(x_test, y_true, model_session, date=default_date)

        # NOTE: only a subset of the test set is considered
        subset_size = min(
            max(int(0.0001 * len(y_true)), 100),
            len(y_true) - len(set(y_true)),
        )

        x_test, _, y_true, _ = train_test_split(
            x_test,
            y_true,
            train_size=subset_size,
            stratify=y_true,
            random_state=42,
        )

        # XAI
        metrics.extend(
            self.xai_metrics(
                x_train[:50],
                x_test,
                y_true,
                model_session,
                date=default_date,
            )
        )

        return group_metrics(metrics)

    def get_metric_visualizations(self, config_data: dict) -> list[MetricVisualization]:
        return [
            MetricVisualization(
                chart_type=ChartType.RADAR,
                title="Explainability Metrics",
                description="Explainability metrics for each explainer.",
                metrics=self.xai_metric_names,
                group_by_dimensions=["explainer"],
            ),
        ]
