"""Typed construction failures shared by samplers and campaign recorders."""


class SceneConstraintRejected(ValueError):
    """A finite candidate violates declared scene constraints, not dependencies."""
