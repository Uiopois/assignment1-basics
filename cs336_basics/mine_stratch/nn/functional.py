"""Compatibility alias for the handout's `functional` module name.

`train.py` imports `functional`, while the implementation lives in `function.py`.
"""

from .function import SiLU, cross_entropy_loss, scaled_dot_product_attention, softmax

__all__ = [
    "SiLU",
    "cross_entropy_loss",
    "scaled_dot_product_attention",
    "softmax",
]
