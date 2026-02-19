import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pipelines.run_core_analysis as run_core_analysis
import pipelines.run_llm_data_pipeline as run_llm_data_pipeline


class TestRunLlmDataPipeline(unittest.TestCase):
    def test_default_pipeline_invokes_expected_steps(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            outdir = Path(tmpdir) / "out"
            analysis_outdir = Path(tmpdir) / "analysis"
            argv = [
                "run_llm_data_pipeline.py",
                "--outdir",
                str(outdir),
                "--analysis-outdir",
                str(analysis_outdir),
            ]
            with mock.patch("sys.argv", argv), mock.patch("pipelines.run_llm_data_pipeline._run") as run_mock:
                run_llm_data_pipeline.main()

        self.assertEqual(run_mock.call_count, 4)
        commands = [call.args[0] for call in run_mock.call_args_list]
        self.assertIn("collect_benchmarks.py", " ".join(commands[0]))
        self.assertIn("llm_normalize_records.py", " ".join(commands[1]))
        self.assertIn("llm_join_benchmarks.py", " ".join(commands[2]))
        self.assertIn("compile_reporting_matrix.py", " ".join(commands[3]))

    def test_skip_flags_reduce_pipeline_to_compile_step(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            outdir = Path(tmpdir) / "out"
            analysis_outdir = Path(tmpdir) / "analysis"
            argv = [
                "run_llm_data_pipeline.py",
                "--outdir",
                str(outdir),
                "--analysis-outdir",
                str(analysis_outdir),
                "--skip-parse",
                "--skip-normalize",
                "--skip-join",
            ]
            with mock.patch("sys.argv", argv), mock.patch("pipelines.run_llm_data_pipeline._run") as run_mock:
                run_llm_data_pipeline.main()

        self.assertEqual(run_mock.call_count, 1)
        cmd = run_mock.call_args_list[0].args[0]
        self.assertIn("compile_reporting_matrix.py", " ".join(cmd))
        self.assertIn(str(outdir / "benchmark_records.csv"), cmd)


class TestRunCoreAnalysisPipeline(unittest.TestCase):
    def test_default_core_analysis_invokes_all_steps(self) -> None:
        argv = ["run_core_analysis.py", "--n-boot", "7", "--window-days", "45"]
        with mock.patch("sys.argv", argv), mock.patch("pipelines.run_core_analysis._run") as run_mock:
            run_core_analysis.main()

        self.assertEqual(run_mock.call_count, 5)
        commands = [call.args[0] for call in run_mock.call_args_list]
        command_text = [" ".join(cmd) for cmd in commands]
        self.assertIn("run_overlap_uncertainty.py", command_text[0])
        self.assertIn("run_eci_prediction_uncertainty.py", command_text[1])
        self.assertIn("run_metr_horizon_uncertainty.py", command_text[2])
        self.assertIn("run_bias_qc.py", command_text[3])
        self.assertIn("make_plots.py", command_text[4])

    def test_skip_overlap_excludes_overlap_step(self) -> None:
        argv = ["run_core_analysis.py", "--skip-overlap"]
        with mock.patch("sys.argv", argv), mock.patch("pipelines.run_core_analysis._run") as run_mock:
            run_core_analysis.main()

        self.assertEqual(run_mock.call_count, 4)
        command_text = [" ".join(call.args[0]) for call in run_mock.call_args_list]
        self.assertFalse(any("run_overlap_uncertainty.py" in text for text in command_text))


if __name__ == "__main__":
    unittest.main()
