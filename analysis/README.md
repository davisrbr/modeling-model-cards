# Analysis Overview

Core analysis entrypoint:

```bash
uv run --python .venv/bin/python python pipelines/run_core_analysis.py --n-boot 200
```

Compatibility wrapper:

```bash
uv run --python .venv/bin/python python analysis/run_all.py --n-boot 200
```

Core scripts:

- `analysis/run_overlap_uncertainty.py`
- `analysis/run_eci_prediction_uncertainty.py`
- `analysis/run_metr_horizon_uncertainty.py`
- `analysis/run_bias_qc.py`
- `analysis/make_plots.py`

Extended robustness scripts:

- `analysis/run_defensibility_checks.py`
- `analysis/run_overlap_and_self_other_checks.py`
- `analysis/run_eci_metadata_importance.py`

Report:

- `analysis/model_generated_report.md`
