"""EaL runtime interface.  Implementations may be fake, RoboTwin, or another simulator."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class EaLRuntime(ABC):
    @abstractmethod
    def hello(self) -> dict[str, Any]: ...
    @abstractmethod
    def start_episode(self, spec: dict[str, Any]) -> dict[str, Any]: ...
    @abstractmethod
    def run_attempt(self, request: dict[str, Any]) -> dict[str, Any]: ...
    @abstractmethod
    def replay(self, request: dict[str, Any]) -> dict[str, Any]: ...
    def close_episode(self) -> dict[str, Any]:
        return {}

    def shutdown(self) -> None:
        return None
