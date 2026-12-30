"""Regain paper-code package."""

from .api import RegainResult, fit_regain
from .formulation import RegainProblem, SplitData

__all__ = [
    "fit_regain",
    "RegainResult",
    "ExpRegain",
    "FrozenPredictorForecaster",
    "SyntheticAuxOracleForecaster",
    "RegainProblem",
    "SplitData",
]


def __getattr__(name):
    if name in {"ExpRegain", "FrozenPredictorForecaster", "SyntheticAuxOracleForecaster"}:
        from .experiment import ExpRegain, FrozenPredictorForecaster, SyntheticAuxOracleForecaster

        exports = {
            "ExpRegain": ExpRegain,
            "FrozenPredictorForecaster": FrozenPredictorForecaster,
            "SyntheticAuxOracleForecaster": SyntheticAuxOracleForecaster,
        }
        return exports[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
