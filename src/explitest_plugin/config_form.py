from typing import Literal

from pydantic import BaseModel, Field

# from: trustworthiness_xai.EXPLAINER_NAMES (supported by get_explainer_kwargs)
Explainer = Literal[
    "tabular_ablation",
    "occlusion",
    "feature_ablation",
    "shapley_sampling",
    "lime_tabular",
    "kernel_shap",
    "sampling_shap",
    "shap",
]

# Default selection = the explainers enabled before this config field existed
# (the previously uncommented values in plugin.ExpliTestPlugin).
DEFAULT_EXPLAINERS: list[Explainer] = [
    "tabular_ablation",
    "feature_ablation",
    "lime_tabular",
    "shap",
]


class ConfigForm(BaseModel):
    """Plugin configuration for explainability evaluation.

    The data shape (features, target, date) is an AI component owned by the
    project and consumed as a ``datashape`` evaluation input at run time — it is
    intentionally NOT part of the plugin configuration.
    """

    frequency: str = Field(
        default="",
        title="Frequency",
        description="Data frequency of batch starts for time-series analysis (e.g., '30D', '1M')",
        examples=["30D", "1M", "7D"],
    )

    window_size: str = Field(
        default="",
        title="Window Size",
        description="Analysis window size (e.g., '90 days', '3 months')",
        examples=["90 days", "3 months"],
    )

    explainer_names: list[Explainer] = Field(
        default=list(DEFAULT_EXPLAINERS),
        title="Explainer",
        description="Explainer algorithms to evaluate on the uploaded model.",
        json_schema_extra={"uniqueItems": True},
    )

    subset_size: int = Field(
        default=100,
        title="Subset Size",
        description="Test samples to keep for evaluation (capped to what the data allows).",
        ge=1,
    )

    background_size: int = Field(
        default=50,
        title="Background Size",
        description="Number of training rows used as the explainers' background dataset.",
        ge=1,
    )
