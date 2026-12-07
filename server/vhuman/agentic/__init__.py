"""Gradient-free, agent-driven reconstruction harness (prompt.md Stage 0).

A stage declares typed parameters (spec.py), proposals come from CMA-ES / random / VLM JSON edits (propose.py),
candidates are rendered forward-only by a caller-supplied function, screened by a gate (gate.py), scored by numeric
metrics plus a VLM pairwise tournament (judge.py), and the loop keeps the best, not the last (loop.py). Everything is
logged to agent_log.jsonl and is resumable. No autodiff anywhere.
"""
