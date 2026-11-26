"""Integration tests for ExpliTestPlugin, driven by generated case fixtures.

Each case folder under ``tests/files/`` (from ``tests/generate_files.py``) has
an ONNX model, train/test CSVs, a features+target+date datashape payload and a
webapp-importable ``config.json``.
"""

import json

import pytest
from aisc_plugin_interface import ChartType, Measure, MetricVisualization

from tests.conftest import CASES, load_case

EXPLAINABILITY_METRICS = ["Faithfulness", "Robustness", "Complexity", "Performance"]
INPUT_NAMES = ["datashape", "test-dataset", "train-dataset", "model"]


def _set_inputs(plugin, case_data: dict) -> None:
    """Wire every generated input (model, datasets, datashape) into the plugin."""
    plugin.set_input_content("model", case_data["model"])
    plugin.set_input_content("train-dataset", case_data["train"])
    plugin.set_input_content("test-dataset", case_data["test"])
    plugin.set_input_content("datashape", json.dumps(case_data["datashape"]).encode("utf-8"))


class TestExpliTestPluginMetadata:
    """Metadata and config contract (no data needed)."""

    def test_plugin_metadata(self, plugin):
        assert plugin.plugin_name == "Explainability"
        assert set(plugin.get_metrics()) == set(EXPLAINABILITY_METRICS)
        assert {input_def.name for input_def in plugin.input_definitions} == set(INPUT_NAMES)

    def test_config_defaults(self, plugin):
        config = plugin.config_type()
        assert config.frequency == ""
        assert config.window_size == ""
        assert config.explainer_names == [
            "tabular_ablation",
            "feature_ablation",
            "lime_tabular",
            "shap",
        ]
        assert config.subset_size == 100
        assert config.background_size == 50
        assert plugin.validate_config_form_data({}).model_dump() == {
            "frequency": "",
            "window_size": "",
            "explainer_names": [
                "tabular_ablation",
                "feature_ablation",
                "lime_tabular",
                "shap",
            ],
            "subset_size": 100,
            "background_size": 50,
        }

    def test_explainer_names_checkbox_config(self, plugin):
        # explainer_names is a multi-select checkbox over the full supported set,
        # defaulted to the previously enabled explainers (see config_form.py).
        schema = plugin.get_config_form_schema()
        prop = schema["properties"]["explainer_names"]
        assert prop["items"]["enum"] == [
            "tabular_ablation",
            "occlusion",
            "feature_ablation",
            "shapley_sampling",
            "lime_tabular",
            "kernel_shap",
            "sampling_shap",
            "shap",
        ]
        assert prop["uniqueItems"] is True
        assert prop["default"] == [
            "tabular_ablation",
            "feature_ablation",
            "lime_tabular",
            "shap",
        ]
        assert plugin.form_ui_schema == {"explainer_names": {"ui:widget": "checkboxes"}}

    def test_metric_visualizations_radar(self, plugin):
        charts = plugin.get_metric_visualizations({})
        assert isinstance(charts, list)
        assert len(charts) >= 1
        radar = charts[0]
        assert isinstance(radar, MetricVisualization)
        assert radar.chart_type == ChartType.RADAR
        assert set(radar.metrics) == set(EXPLAINABILITY_METRICS)


class TestExpliTestPluginEvaluate:
    """Case-driven evaluate() runs."""

    def test_missing_datashape_input_raises(self, plugin):
        case_data = load_case("default")
        plugin.set_input_content("model", case_data["model"])
        plugin.set_input_content("train-dataset", case_data["train"])
        plugin.set_input_content("test-dataset", case_data["test"])

        with pytest.raises(ValueError, match="Data Shape"):
            plugin.evaluate({})

    def test_evaluate_with_custom_explainers(self, plugin):
        case_data = load_case("default")
        _set_inputs(plugin, case_data)
        config = {**case_data["config"], "explainer_names": ["shap"]}

        results = plugin.evaluate(config)

        assert plugin.explainer_names == ["shap"]
        for metric in EXPLAINABILITY_METRICS:
            assert metric in results
            assert len(results[metric]) > 0, f"No measures for metric: {metric}"

    @pytest.mark.parametrize("case", CASES)
    def test_evaluate(self, plugin, case):
        case_data = load_case(case)
        _set_inputs(plugin, case_data)
        config = case_data["config"]

        if case == "malformed":
            # Invalid dataset bytes must surface as a provider error, not crash.
            with pytest.raises(Exception):
                plugin.evaluate(config)
            return

        results = plugin.evaluate(config)

        assert isinstance(results, dict)
        for metric in EXPLAINABILITY_METRICS:
            assert metric in results, f"Missing metric: {metric}"
            assert isinstance(results[metric], list)
            assert len(results[metric]) > 0, f"No measures for metric: {metric}"
            for item in results[metric]:
                assert "score" in item

        measures = plugin.export_metrics(results)
        assert len(measures) > 0
        assert all(isinstance(m, Measure) for m in measures)
        assert {m.name for m in measures} == set(EXPLAINABILITY_METRICS)
