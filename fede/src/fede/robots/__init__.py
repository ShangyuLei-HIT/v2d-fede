"""Source-audited robot assets and capability profiles for EAL embodiments."""

from .registry import asset_status, get_robot_profile, list_robots, require_robot_capabilities

__all__ = ["asset_status", "get_robot_profile", "list_robots", "require_robot_capabilities"]
