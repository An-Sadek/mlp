import numpy as np

class ActivationLayer:
    _fixed_input = np.array([1, 2, 3])

    def __getattr__(self, name):           # ← most people use __getattr__ here
        try:
            func = getattr(self, name)     # will raise if not found → good
            if callable(func):
                return func(self._fixed_input)
            return func
        except AttributeError:
            raise AttributeError(f"No activation '{name}'")


a = ActivationLayer()
print(a.relu)      # → [1 2 3]
print(a.test)      # → 1