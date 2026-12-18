"""Safe loader for the organisers' pickles (restricted unpickler: only numpy array rebuilding and builtins)."""
import pickle, glob, os
import numpy as np

class _U(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("numpy._core"):
            module = module.replace("numpy._core", "numpy.core", 1)
        if module.split(".")[0] == "numpy" and name in ("ndarray", "dtype", "_reconstruct", "scalar", "_frombuffer"):
            return super().find_class(module, name)
        if module == "numpy.core.multiarray" and name in ("_reconstruct", "scalar"):
            return super().find_class(module, name)
        if module == "builtins" and name in ("dict", "list", "tuple", "set", "int", "float", "str", "slice"):
            return super().find_class(module, name)
        if module == "collections" and name == "OrderedDict":
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked {module}.{name}")

def load_trace(path):
    with open(path, "rb") as f:
        return _U(f).load()

def load_all(raw):
    out = {}
    for p in sorted(glob.glob(os.path.join(raw, "*_decision_trace_*.pkl"))):
        out[os.path.basename(p)[:-4].replace("_decision_trace_", "")] = load_trace(p)
    return out
