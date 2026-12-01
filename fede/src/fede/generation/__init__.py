"""CaP generation public namespace.

``cap_generation`` is retained as the implementation package for backwards
compatibility; this namespace is the formal FEDE API from the v2 plan.
"""

from .feedback import Feedback, FeedbackTier
from .generator import CandidateGenerator, GeneratedCandidate
from .manifest import CapabilityManifest, render_manifest
from .prompts import PromptBuilder, prompt_hash

__all__ = [
    "CandidateGenerator",
    "CapabilityManifest",
    "Feedback",
    "FeedbackTier",
    "GeneratedCandidate",
    "PromptBuilder",
    "prompt_hash",
    "render_manifest",
]
