"""Lazy proxy for comfy.ops.manual_cast to avoid importing comfy.ops at module load time.

comfy.ops may transitively trigger torch.cuda initialization, which crashes
in isolated pixi environments during metadata scans. This proxy defers the
import until first attribute access (i.e., when a nn.Module __init__ runs).
"""


class _LazyOps:
    __slots__ = ()
    _resolved_module = None
    _resolved_mc = None

    def __getattr__(self, name):
        if _LazyOps._resolved_module is None:
            import comfy.ops
            _LazyOps._resolved_module = comfy.ops
            _LazyOps._resolved_mc = comfy.ops.manual_cast
        mc = getattr(_LazyOps._resolved_mc, name, None)
        if mc is not None:
            return mc
        return getattr(_LazyOps._resolved_module, name)


ops = _LazyOps()
