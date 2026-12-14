"""Shelf Scanner: turn a photo of a bookshelf into an interactive, searchable shelf."""

import os

# Let PyTorch grow memory in place instead of fragmenting it: SAM 3 and Qwen3-VL share one 15 GB T4 in the app.
# Must be set before CUDA starts, which is why it lives here (every app module imports this package first).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

__version__ = "0.1.0"
