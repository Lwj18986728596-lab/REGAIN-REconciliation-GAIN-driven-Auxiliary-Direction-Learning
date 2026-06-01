"""Regain paper-code package."""

from .formulation import RegainProblem, SplitData

__all__ = [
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
