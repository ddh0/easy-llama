# __init__.py
# https://github.com/ddh0/easy-llama/
# MIT License -- Copyright (c) 2024 Dylan Halladay

"""
This is easy-llama, a Python wrapper over the C/C++ API (`libllama`) provided by
[`llama.cpp`](https://github.com/ggml-org/llama.cpp).

It is primarily intended for developers and machine learning hobbyists seeking to integrate
on-device language models (LLMs) into their applications.
"""

# package version (pyproject.toml reads from here)

__version__ = '0.3.0'

# submodules

from . import libllama
from . import sampling
from . import thread
from . import llama
from . import utils

# shorthands, so you can do `ez.Llama` instead of `ez.llama.Llama`, etc.

from .utils    import get_verbose, set_verbose, get_debug, set_debug
from .sampling import SamplerParams, SamplerPreset
from .thread   import Thread, Role
from .llama    import Llama
