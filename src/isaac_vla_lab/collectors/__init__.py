"""Separated demonstration collectors (Scripted, Mimic, SkillGen), seed annotator, and replay.

Submodules ``base``, ``scripted``, ``seed_annotator``, ``mimic``, ``skillgen``, and ``replay``
run inside ``$ISAAC_PYTHON``, while ``batch_runner`` runs in ``.venv`` to orchestrate workers.
"""

from .batch_runner import run_batch_collection

__all__ = ["run_batch_collection"]
