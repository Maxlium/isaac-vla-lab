"""Isaac VLA Lab: Modular Visuomotor Manipulation Benchmark in Isaac Lab.

Architecture Overview:
    utils/       -> File hashing, atomic JSON persistence, dependency & subprocess runtime helpers
    envs/        -> Shared UR5e + Robotiq 2F-85 articulation, dual cameras, state I/O & HDF5 recorder
    tasks/       -> Pluggable scene & task registry (e.g., color_tray_sorting; extensible to new tasks)
    planning/    -> Live USD-to-URDF derivation, cuRobo MotionGen trajectory planning & local DLS IK
    collectors/  -> Separated demonstration collectors (Scripted, Mimic, SkillGen), replay & batch runner
    datasets/    -> Disjoint initial-layout manifest generation & LeRobot v3 dataset conversion
    policies/    -> Leak-free SmolVLA fine-tuning preparation, training launcher & closed-loop evaluation
"""

__version__ = "0.2.0"
