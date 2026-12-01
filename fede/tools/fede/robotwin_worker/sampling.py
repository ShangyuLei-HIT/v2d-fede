"""Optional deterministic cache for CuRobo's immutable Halton sample buffer."""

from __future__ import annotations

from copy import deepcopy

_STATS = {"hits": 0, "native_resets": 0}


def install_halton_reset_cache():
    """Reuse fixed samples while restoring the original sampler RNG state.

    This does not skip reset_seed or reuse previous optimisation results.
    CuRobo draws from the precomputed buffer with advanced indexing, so those
    draws are copies. Tensor identity/version guards force the original reset
    if the buffer was replaced or mutated. No installed CuRobo file is edited.
    """
    from curobo.util.sample_lib import HaltonGenerator

    if getattr(HaltonGenerator.reset, "_fede_cached_halton_reset", False):
        return
    original_init, original_reset = HaltonGenerator.__init__, HaltonGenerator.reset

    def snapshot(generator):
        buffer = generator._sample_buffer
        if buffer is None:
            generator._fede_reset_cache = None
            return
        generator._fede_reset_cache = {
            "buffer": buffer,
            "version": buffer._version,
            "shape": tuple(buffer.shape),
            "count": generator._store_buffer,
            "seed": generator._seed,
            "sequencer": deepcopy(generator.sequencer),
        }

    def initialise(generator, *args, **kwargs):
        original_init(generator, *args, **kwargs)
        snapshot(generator)

    def reset(generator):
        cached = getattr(generator, "_fede_reset_cache", None)
        buffer = generator._sample_buffer
        if (
            cached is not None
            and buffer is cached["buffer"]
            and buffer._version == cached["version"]
            and tuple(buffer.shape) == cached["shape"]
            and generator._store_buffer == cached["count"]
            and generator._seed == cached["seed"]
        ):
            generator.sequencer = deepcopy(cached["sequencer"])
            generator._int_gen.manual_seed(generator._seed)
            # Upstream deliberately preserves _index_buffer across reset.
            _STATS["hits"] += 1
        else:
            original_reset(generator)
            snapshot(generator)
            _STATS["native_resets"] += 1

    reset._fede_cached_halton_reset = True
    HaltonGenerator.__init__, HaltonGenerator.reset = initialise, reset


def cache_stats():
    return dict(_STATS)
