"""Compatibility wrapper for the relocated Regain implementation."""

from regain import formulation as _formulation

for _name in dir(_formulation):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_formulation, _name)

__all__ = [_name for _name in globals() if not _name.startswith("__")]
