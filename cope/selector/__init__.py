"""cope.selector — deployable KV-cache management method selector.

Given a deployment context (hardware, LLM architecture, CP degree, collective, sequence length)
and an objective (fastest / most-accurate / fast-accurate), recommend a KV-cache compression method.
"""
from .selector import KVCacheSelector
from . import specs

__version__ = "1.0.0"
__all__ = ["KVCacheSelector", "specs", "__version__"]
