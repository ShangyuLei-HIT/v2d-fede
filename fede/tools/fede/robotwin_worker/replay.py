from __future__ import annotations

from fede_runtime.stream import read_stream, replay_prefix


def replay_stream(runtime, stream_path, *, until_tick=None):
    stream = read_stream(stream_path)
    prefix = replay_prefix(stream, until_tick) if until_tick is not None else stream
    return runtime.replay(prefix, until_tick=until_tick)
