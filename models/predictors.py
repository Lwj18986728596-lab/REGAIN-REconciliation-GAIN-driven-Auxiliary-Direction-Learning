"""Compatibility wrapper for the relocated predictor implementations."""

from regain import predictors as _predictors

for _name in dir(_predictors):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_predictors, _name)

__all__ = [_name for _name in globals() if not _name.startswith("__")]
