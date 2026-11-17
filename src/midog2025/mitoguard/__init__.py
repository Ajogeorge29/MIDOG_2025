"""MitoGuard laptop-scale execution of the research methodology.

Modules
-------
common      WSI memmap reading, physical-scale crops, spatial matching, devices.
registry    Gate A: canonical object registry, Track1/Track2 reconciliation, splits.
detector    Gate B: high-recall heatmap proposal detector (CenterNet-style FCN).
features    Frozen foundation-encoder embeddings for local and context crops.
heads       Joint verification/subtype heads, residual context gate, losses.
experiments Gates B-F ablations (A1-A12) on cached embeddings.
finetune    LoRA adaptation of the shared encoder with the hierarchical objective.
evaluate    Spatial matching, end-to-end metrics, bootstrap, calibration.
"""
