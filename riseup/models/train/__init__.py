"""The training engine -- one loop in plain torch, with the variation pushed into hooks.

``engine.Trainer`` owns the loop, the optimiser step, the schedule, validation,
checkpointing and logging. What a step *is* belongs to an objective
(``riseup/models/objectives.py``), so self-supervised pre-training and a later
supervised ``fit`` train through the same code.
"""
