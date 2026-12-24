# ----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# ----------------------------------------------------------------------------------------------

"""Several threads making the first einsums call of a process at once.

The runtime starts on first use, and nothing kept two threads from starting it together: both saw
it down, both ran ``einsums::initialize``, and a free-threaded interpreter crashed inside the
logger. With the GIL a second thread could still use tensor classes that were only half patched.

Each case runs in a child interpreter, since start-up happens once per process, and slows the
start-up steps down so that every thread arrives while the first is still inside them.
"""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

# macOS strips DYLD_* for signed binaries; same skip as test_cli_options_python.py.
_sanitizer_active = any(os.environ.get(v) for v in ("ASAN_OPTIONS", "TSAN_OPTIONS", "LSAN_OPTIONS"))

pytestmark = pytest.mark.skipif(
    sys.platform == "darwin" and _sanitizer_active,
    reason="macOS strips DYLD_* for signed binaries, so a child cannot inherit the sanitizer runtime",
)

_PRELUDE = """
import collections, threading, time
import einsums

calls = collections.Counter()

def slow(owner, name):
    step = getattr(owner, name)
    def wrapper(*args):
        calls[name] += 1
        time.sleep(0.05)
        return step(*args)
    setattr(owner, name, wrapper)

def together(body, count=8):
    barrier = threading.Barrier(count)
    errors = []
    def run():
        barrier.wait()
        try:
            body()
        except BaseException as error:
            errors.append(repr(error))
    threads = [threading.Thread(target=run) for _ in range(count)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors, errors
"""


def _run(body):
    result = subprocess.run([sys.executable, "-c", _PRELUDE + body], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_threads_making_the_first_call_start_the_runtime_once():
    _run("""
steps = ["_patch_runtime_tensor_getitem", "_patch_runtime_tensor_setitem", "_patch_numpy_ergonomics"]
slow(einsums._core, "_initialize_from_rc")
for name in steps:
    slow(einsums, name)

def first_call():
    tensor = einsums.zeros([2, 3])
    tensor[0, :] = 1.0
    assert tensor.shape == (2, 3)
    assert tensor[0, 1] == 1.0

together(first_call)
assert calls == {name: 1 for name in ["_initialize_from_rc", *steps]}, calls
""")


def test_threads_reaching_the_graph_module_first_patch_it_once():
    _run("""
import einsums.graph
slow(einsums.graph, "_dtype_from_backing")

def first_use():
    assert hasattr(einsums.graph.Graph.declare_tensor, "__wrapped__")

together(first_use)
# declare_tensor and declare_tensor_over, once each.
assert calls == {"_dtype_from_backing": 2}, calls
""")
