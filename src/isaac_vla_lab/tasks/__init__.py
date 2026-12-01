"""Pluggable manipulation task registry and built-in scene implementations."""

from .base import BaseTask
from .color_tray_sorting import ColorTraySortingTask
from .registry import get_task, list_registered_tasks, register_task

__all__ = [
    "BaseTask",
    "ColorTraySortingTask",
    "get_task",
    "list_registered_tasks",
    "register_task",
]
