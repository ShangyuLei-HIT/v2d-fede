from .base import (
    AdapterCapabilities,
    AdapterError,
    AdapterUnavailable,
    CheckpointRecord,
    EaLAdapter,
    NativeAction,
    ObservationSample,
    action_digest,
)


def __getattr__(name: str):
    # Keep ``adapters.base`` usable without importing concrete adapters.  The
    # Fake adapter imports the detector module, so eager package imports would
    # create a cycle for offline detector users.
    if name in {"FakeAdapter", "FakeWorldAdapter"}:
        from .fake import FakeAdapter, FakeWorldAdapter

        return {"FakeAdapter": FakeAdapter, "FakeWorldAdapter": FakeWorldAdapter}[name]
    if name == "IsaacLogisticsAdapter":
        from .isaac_logistics import IsaacLogisticsAdapter

        return IsaacLogisticsAdapter
    raise AttributeError(name)

__all__ = [
    "AdapterCapabilities",
    "AdapterError",
    "AdapterUnavailable",
    "CheckpointRecord",
    "EaLAdapter",
    "FakeAdapter",
    "FakeWorldAdapter",
    "IsaacLogisticsAdapter",
    "NativeAction",
    "ObservationSample",
    "action_digest",
]
