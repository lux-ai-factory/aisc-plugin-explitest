"""Smoke tests: plugin importable without heavy deps; export_metrics(None) == [].

Note: the model/dataset inputs are trivially lazy here — heavy libs (onnxruntime,
sklearn, shap/lime) are only imported inside evaluate(). The plugin class itself
imports only aisc_plugin_interface + stdlib at module level.
"""


class TestSmoke:
    """Plugin must be importable and safe before any evaluation run."""

    def test_plugin_importable(self):
        from explitest_plugin import ExpliTestPlugin

        assert ExpliTestPlugin() is not None

    def test_export_metrics_none(self):
        """export_metrics with no prior run returns [] for every metric."""
        from explitest_plugin import ExpliTestPlugin

        plugin = ExpliTestPlugin()
        for result in plugin.export_metrics(None):
            assert result == []
