from __future__ import annotations

try:
    from analysis.run_metr_horizon_uncertainty import (
        HorizonDataset,
        _build_dataset as build_metr_dataset,
        _read_metr_horizons_external as read_metr_horizons_external,
        _read_metr_horizons_from_yaml as read_metr_horizons_from_yaml,
        _select_features as select_features,
    )
except ModuleNotFoundError:  # pragma: no cover
    from run_metr_horizon_uncertainty import (  # type: ignore
        HorizonDataset,
        _build_dataset as build_metr_dataset,
        _read_metr_horizons_external as read_metr_horizons_external,
        _read_metr_horizons_from_yaml as read_metr_horizons_from_yaml,
        _select_features as select_features,
    )


__all__ = [
    "HorizonDataset",
    "build_metr_dataset",
    "read_metr_horizons_external",
    "read_metr_horizons_from_yaml",
    "select_features",
]
