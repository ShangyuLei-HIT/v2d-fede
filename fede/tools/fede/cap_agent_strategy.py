"""Versioned Agent evidence strategy; updates take effect in the next round."""
from __future__ import annotations


def development_instructions(context):
    """Baseline strategy, snapshotted together with the generator entry point."""
    return {
        "strategy_version": "continuous-agent-0",
        "goal": "Produce a complete task program using the published native API and authored primitives.",
        "physical_evidence": "Use fresh api.observe() or get_observation() during execution and native terminal feedback.",
        "repair_policy": "Preserve the supplied parent bundle and earlier successes; propose one evidence-bound repair.",
        "context_mode": context.get("mode", "bootstrap"),
    }
