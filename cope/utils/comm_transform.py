# Generic CommTransform plugin protocol for CP ring-attention communication hooks.

import torch.distributed._functional_collectives as fc


### plugin interface for quantization / eviction / merge / recompute transforms
class CommTransform:
    # pre():  (args, kwargs) -> (new_args, new_kwargs, token)
    # post(): (out, token)   -> new_out
    # e.g., pre: quantize/prune, post: dequantize/no-op
    def pre(self, op_name: str, args, kwargs, scope: dict):
        return args, kwargs, None
    def post(self, op_name: str, out, token, scope: dict):
        return out


### No transform
class NullTransform(CommTransform):
    pass


_CURRENT: CommTransform = NullTransform()
_STACK: list[CommTransform] = []


def current_transform() -> CommTransform:
    return _CURRENT


class apply_transform:
    """with apply_transform(SomeCommTransform(...)):"""
    def __init__(self, t: CommTransform):
        self.t = t
    def __enter__(self):
        global _CURRENT
        _STACK.append(_CURRENT)
        _CURRENT = self.t
    def __exit__(self, exc_type, exc, tb):
        global _CURRENT
        _CURRENT = _STACK.pop() if _STACK else NullTransform()
