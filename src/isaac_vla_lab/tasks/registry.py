"""Task plugin registry mapping scene task identifiers to :class:`BaseTask` implementations."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .base import BaseTask

_TASK_REGISTRY: dict[str, type[BaseTask]] = {}


def register_task(*names: str) -> Callable[[type[BaseTask]], type[BaseTask]]:
    """Class decorator registering a :class:`BaseTask` implementation under one or more IDs.

    Args:
        *names: Task identifier strings (e.g., ``"language_color_tray_sort"`` or
            ``"color_tray_sorting"``) matched against ``scene_cfg["task"]``.

    Returns:
        Decorator returning the unmodified ``BaseTask`` subclass after registration.
    """

    def decorator(cls: type[BaseTask]) -> type[BaseTask]:
        for name in names:
            if name in _TASK_REGISTRY and _TASK_REGISTRY[name] is not cls:
                raise ValueError(f"Task '{name}' is already registered by {_TASK_REGISTRY[name]}")
            _TASK_REGISTRY[name] = cls
        return cls

    return decorator


def get_task(task_or_scene: str | dict[str, Any]) -> BaseTask:
    """Instantiate a registered :class:`BaseTask` by task ID or scene configuration dict.

    Args:
        task_or_scene: Either a task identifier string (e.g., ``"language_color_tray_sort"``)
            or a parsed scene configuration dictionary containing a ``"task"`` key.

    Returns:
        Freshly instantiated :class:`BaseTask` plugin.

    Raises:
        KeyError: If the requested task ID is not registered.
    """
    task_name = task_or_scene["task"] if isinstance(task_or_scene, dict) else str(task_or_scene)
    if task_name not in _TASK_REGISTRY:
        available = ", ".join(sorted(_TASK_REGISTRY))
        raise KeyError(
            f"Unknown manipulation task '{task_name}'. Registered tasks: [{available}]"
        )
    return _TASK_REGISTRY[task_name]()


def list_registered_tasks() -> list[str]:
    """Return sorted list of all registered task identifier strings."""
    return sorted(_TASK_REGISTRY)
