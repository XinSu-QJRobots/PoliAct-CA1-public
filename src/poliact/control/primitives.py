"""Backward-compatible re-export facade for composable manipulation primitives."""
from __future__ import annotations

from .contact import follow_path, press_contact, servo_intercept, stage_contact
from .manipulation import grasp, lift_return, pick_place, place, release_recovery
from .observation import _extract_target_geometry, confirm_static, extract_target_geometry, inspect_workspace

__all__ = [
    "_extract_target_geometry",
    "confirm_static",
    "extract_target_geometry",
    "follow_path",
    "grasp",
    "inspect_workspace",
    "lift_return",
    "pick_place",
    "place",
    "press_contact",
    "release_recovery",
    "servo_intercept",
    "stage_contact",
]
