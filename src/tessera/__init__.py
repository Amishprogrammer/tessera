"""tessera — general-purpose compression with a numeric/time-series fast-path.

* ``compress`` / ``decompress`` — anything (bytes, str, or int64/float64 columns)
* ``encode`` / ``decode`` — numeric-only aliases (back-compat)
"""
from .api import BLOCK_SIZE, compress, decompress, decode, encode
from .entropy import DEFAULT as DEFAULT_BACKEND
from .entropy import available as backends

__version__ = "0.2.0"
__all__ = [
    "compress",
    "decompress",
    "encode",
    "decode",
    "BLOCK_SIZE",
    "backends",
    "DEFAULT_BACKEND",
    "__version__",
]
