"""TurboQuant v3.3 — real architectural cold/hot KV split.

Python reference implementation and empirical study of the cold V-cache format
and its fallback gate. The hot/cold KV cache and the Vulkan kernel that would use
it were not implemented. See `docs/tq3_3-notes.md`.
"""
