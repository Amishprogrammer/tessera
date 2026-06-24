"""tessera — adaptive, per-block, ratio-first time-series compression."""
from .api import BLOCK_SIZE, decode, encode
from .entropy import DEFAULT as DEFAULT_BACKEND
from .entropy import available as backends

__version__ = "0.1.0"
__all__ = ["encode", "decode", "BLOCK_SIZE", "backends", "DEFAULT_BACKEND", "__version__"]
