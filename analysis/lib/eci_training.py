from __future__ import annotations

try:
    from analysis.run_eci_prediction_uncertainty import (
        _add_epoch_provider_column as add_epoch_provider_column,
        _add_metadata_features as add_metadata_features,
        _add_missingness_indicators as add_missingness_indicators,
        _build_eci_training_set as build_eci_training_set,
        _fit_preprocessor as fit_preprocessor,
        _transform as transform_with_preprocessor,
    )
except ModuleNotFoundError:  # pragma: no cover
    from run_eci_prediction_uncertainty import (  # type: ignore
        _add_epoch_provider_column as add_epoch_provider_column,
        _add_metadata_features as add_metadata_features,
        _add_missingness_indicators as add_missingness_indicators,
        _build_eci_training_set as build_eci_training_set,
        _fit_preprocessor as fit_preprocessor,
        _transform as transform_with_preprocessor,
    )


__all__ = [
    "add_epoch_provider_column",
    "add_metadata_features",
    "add_missingness_indicators",
    "build_eci_training_set",
    "fit_preprocessor",
    "transform_with_preprocessor",
]
