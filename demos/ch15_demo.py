"""Chapter 15 demonstrations: Listing 15.1.

Generated from the chapter, so it matches the printed code.
Printed numbers match the book's, except timings.
Run it from the folder that contains demos/ and tinyml/:
    python demos/ch15_demo.py
"""
import os
import sys

# Make tinyml, in the folder above demos/, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 15.1 ----
import pickle


class NotAModel:
    """An object whose pickle tells the loader to call a function."""

    def __reduce__(self):
        # pickle will call print(...) while loading. An attacker
        # would
        # name os.system or subprocess.run here instead.
        return (print, ("This ran during pickle.loads. It could have been anything.",))


payload = pickle.dumps(NotAModel())
print(len(payload), "bytes, which look harmless:", payload[:24])
# the "model file" runs code as soon as it is loaded
pickle.loads(payload)
