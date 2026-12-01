"""Formal generation namespace for capability manifests."""

from fede.cap_generation.manifest import (
    Capability,
    CapabilityManifest,
    manifest_from_facade,
    render_manifest,
)

__all__ = ["Capability", "CapabilityManifest", "manifest_from_facade", "render_manifest"]
