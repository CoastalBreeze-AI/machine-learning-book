"""Chapter 13 demonstrations: Listings 13.2, 13.6.

Generated from the chapter, so it matches the printed code.
Printed numbers match the book's, except timings.
Run it from the folder that contains demos/ and tinyml/:
    python demos/ch13_demo.py
"""
import os
import sys

# Make tinyml, in the folder above demos/, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 13.2 ----
import numpy as np

keys = np.array([[1.0, 0.0],      # "contract"
                 [0.0, 1.0],      # "support calls"
                 [0.7, 0.7]])     # "tenure"
values = np.array([10.0, 20.0, 30.0])


def soft_lookup(query, keys, values, temperature=1.0):
    """Returns a weighted average of values. Each weight is a softmax of the
    query's dot product with that key, so similar keys count for more."""
    scores = keys @ query / temperature
    weights = np.exp(scores - scores.max())
    weights /= weights.sum()
    return weights @ values, weights


query = np.array([0.9, 0.1])      # closest to the first key
for temperature in (1.0, 0.1, 0.01):
    result, weights = soft_lookup(query, keys, values, temperature)
    print(f"temperature {temperature:<5} weights {np.round(weights, 3)} "
          f"-> {result:.2f}")


# ---- Listing 13.6 ----
import numpy as np
from tinyml.autograd import Tensor
from tinyml.nn import Module, Linear


class LoRALinear(Module):
    """Wraps a pretrained Linear layer with a trainable low-rank update:

        y = x W + b + (alpha / r) * x A B

    W and b are frozen. A (in x r) starts random and B (r x out) starts at
    zero, so before training the layer computes exactly what it did before.
    """

    def __init__(self, base, r=8, alpha=16, rng=None):
        rng = np.random.default_rng(rng)
        # freeze the pretrained layer
        base.weight.requires_grad = False
        if base.bias is not None:
            base.bias.requires_grad = False
        n_in, n_out = base.weight.shape
        self.base, self.scale = base, alpha / r
        self.A = Tensor(rng.normal(0, 1 / np.sqrt(n_in), (n_in, r)),
                        requires_grad=True)
        self.B = Tensor(np.zeros((r, n_out)), requires_grad=True)

    def forward(self, x):
        return self.base(x) + (x @ self.A @ self.B) * self.scale


rng = np.random.default_rng(0)
base = Linear(512, 512, rng)
x = Tensor(rng.normal(size=(4, 512)))
before = base(x).data
layer = LoRALinear(base, r=8, rng=1)
print("unchanged at initialization:", np.allclose(layer(x).data, before))
print("trainable parameters:", layer.num_parameters(),
      "of", 512 * 512 + 512 + layer.num_parameters())
