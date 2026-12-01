"""V2D-Ego: utilities for the trajectory bundles produced by the V2D-Ego pipeline.

The pipeline writes one ``result.npz`` per video. It contains per-frame world
transforms for the camera, the manipulated object and both wrists, plus MANO
hand parameters and gravity alignment metadata. This package reads that bundle,
checks the invariants the pipeline promises (rigid transforms, frame counts,
validity masks) and converts it to a portable long-format CSV.

It has no dependency beyond NumPy and does not import the pipeline itself, so it
can be used by anyone who receives a bundle.
"""

from .trajectory import (
    ResultBundle,
    validate,
    rigid_errors,
    to_records,
    write_csv,
)

__all__ = [
    "ResultBundle",
    "validate",
    "rigid_errors",
    "to_records",
    "write_csv",
]

__version__ = "0.1.0"
