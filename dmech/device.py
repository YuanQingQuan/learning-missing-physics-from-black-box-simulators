"""Optional CUDA execution.

The whole code base was written against CPU tensors and calls ``.numpy()`` in
52 places to hand results to numpy / scipy / matplotlib.  Moving every one of
those call sites is invasive and error-prone, so ``enable_gpu()`` instead

  1. makes CUDA the default device for *newly created* tensors, and
  2. installs a small compatibility shim so ``Tensor.numpy()`` detaches and
     copies to host first.

Nothing else changes: the frozen simulators, the correctors and the training
loops are device-agnostic already.  ``enable_gpu()`` is a no-op when CUDA is
unavailable, so every experiment script runs unchanged on a CPU-only machine.

Whether CUDA actually pays is workload-dependent -- see ``bench_device.py``.
Small 1-D problems (128 cells, ~30 kernel launches per step) are launch-bound
and can be *slower* on a GPU; the 2-D spectral solvers and large batches are
where the throughput is.
"""
from __future__ import annotations
import torch

_ENABLED = False


def available() -> bool:
    return torch.cuda.is_available()


def enable_gpu(verbose: bool = True) -> bool:
    global _ENABLED
    if _ENABLED:
        return True
    if not torch.cuda.is_available():
        if verbose:
            print("[device] CUDA unavailable, staying on CPU", flush=True)
        return False
    torch.set_default_device("cuda")
    _install_numpy_shim()
    _ENABLED = True
    if verbose:
        p = torch.cuda.get_device_properties(0)
        print(f"[device] {p.name}  {p.total_memory/2**30:.1f} GiB  "
              f"torch {torch.__version__}", flush=True)
    return True


def _install_numpy_shim():
    orig = torch.Tensor.numpy
    if getattr(orig, "_dmech_shim", False):
        return

    def numpy(self, *a, **k):
        return orig(self.detach().cpu(), *a, **k)

    numpy._dmech_shim = True
    torch.Tensor.numpy = numpy

    # numpy.asarray / np.array on a CUDA tensor would otherwise raise; route
    # them through the same host copy so scipy and matplotlib keep working.
    import numpy as np
    for name in ("asarray", "array", "ascontiguousarray"):
        f = getattr(np, name)
        if getattr(f, "_dmech_shim", False):
            continue

        def wrap(*a, _f=f, **k):
            if a and isinstance(a[0], torch.Tensor):
                a = (a[0].detach().cpu().numpy(),) + a[1:]
            return _f(*a, **k)

        wrap._dmech_shim = True
        setattr(np, name, wrap)


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def maybe_gpu_from_argv(argv=None) -> bool:
    """Enable CUDA when the experiment was launched with --gpu."""
    import sys
    argv = sys.argv if argv is None else argv
    if "--gpu" in argv:
        return enable_gpu()
    return False
