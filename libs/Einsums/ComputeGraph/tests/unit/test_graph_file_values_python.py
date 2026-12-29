# ----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# ----------------------------------------------------------------------------------------------

"""A saved graph with a wrong value in it is reported, whichever value it is.

``test_hyp_ir_mutation_python.py`` draws changes to a file's integers. This walks every value of every
golden file once instead: each is replaced by a value of every other JSON type and, where it is a key of
an object, removed. The files between them hold every kind of node the schema describes, so the sweep
reaches each field the reader reads.

The index letters of a node get cases of their own, because a wrong letter is still a string. A file
naming an output index that neither operand has used to load and compute something else.
"""
from __future__ import annotations

import copy
import glob
import json
import os
import re

import numpy as np
import pytest

import einsums
import einsums.graph as cg

_GOLDENS = sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "goldens", "*.eig.json")))

# These name something the process has to provide first: an index space, a stored tensor, a registered
# descriptor. They do not load on their own, so changing them shows nothing.
_NEEDS_SETUP = {"v1_11_0_backing", "v1_12_0_write_backing", "v1_6_0_partial_spaces", "v1_8_0_registered_descriptor"}

_REPLACEMENTS = {"null": None, "bool": True, "int": 7, "float": 1.5, "str": "zz", "list": [], "dict": {}}

# Keys a file may leave out: added to the schema after 1.0.0 with a documented default, or optional by nature.
_OPTIONAL = {"alloc", "approximations", "buffer_bytes", "gemm_hint", "history", "im", "init", "measurement", "operators", "origin", "outer",
             "param"}


def _name(path):
    return os.path.basename(path).removesuffix(".eig.json")


def _type(value):
    if value is None:
        return "null"
    return {bool: "bool", int: "int", float: "float", str: "str", list: "list", dict: "dict"}[type(value)]


def _values(value, path=()):
    """Every value inside ``value`` with its path, containers included."""
    items = value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ()
    for key, item in items:
        yield (*path, key), item
        yield from _values(item, (*path, key))


def _field(path):
    """The path with its array positions dropped, so the entries of one array count as one field."""
    return re.sub(r"^\.", "", "".join("[]" if isinstance(key, int) else f".{key}" for key in path))


def _parent(document, path):
    for key in path[:-1]:
        document = document[key]
    return document


def _load(name):
    with open(name, encoding="utf-8") as f:
        return json.load(f)


def _problems(document, scratch):
    """What the validator says of ``document``, or None when it accepts it."""
    with open(scratch, "w", encoding="utf-8") as f:
        json.dump(document, f)
    try:
        cg.validate_graph_ir(scratch)
    except RuntimeError as error:
        return str(error)
    return None


def _may_hold(path, old, new):
    """Whether a value of type ``new`` is a legal spelling where the file has one of type ``old``."""
    if path[0] == "provenance":
        return True  # Who wrote the file. It is not structure, so nothing there fails a load.
    if (old, new) == ("float", "int"):
        return True  # A whole number is a number.
    if path[-1] == "scalar" and new in ("int", "float"):
        return True  # A number may be spelled as a string, for the ones JSON has no literal for.
    return path[-1] == "else" and new == "null"  # A conditional with no else branch.


def test_the_goldens_left_out_are_the_ones_that_need_setup(tmp_path):
    scratch = str(tmp_path / "graph.eig.json")
    assert {_name(g) for g in _GOLDENS if _problems(_load(g), scratch) is not None} == _NEEDS_SETUP


def test_a_value_of_another_type_is_reported(tmp_path):
    scratch = str(tmp_path / "graph.eig.json")
    accepted, tried = [], set()
    for golden in _GOLDENS:
        if _name(golden) in _NEEDS_SETUP:
            continue
        original = _load(golden)
        for path, value in _values(original):
            for new, replacement in _REPLACEMENTS.items():
                case = (_field(path), _type(value), new)
                if new == _type(value) or case in tried or _may_hold(path, _type(value), new):
                    continue
                tried.add(case)
                document = copy.deepcopy(original)
                _parent(document, path)[path[-1]] = copy.deepcopy(replacement)
                if _problems(document, scratch) is None:
                    accepted.append((_name(golden), *case))
    assert not accepted
    assert len(tried) > 1000  # The sweep found the files and walked into them.


def test_a_missing_key_is_reported(tmp_path):
    scratch = str(tmp_path / "graph.eig.json")
    accepted, tried = [], set()
    for golden in _GOLDENS:
        if _name(golden) in _NEEDS_SETUP:
            continue
        original = _load(golden)
        for path, _ in _values(original):
            if isinstance(path[-1], int) or path[0] == "provenance" or path[-1] in _OPTIONAL or _field(path) in tried:
                continue
            tried.add(_field(path))
            document = copy.deepcopy(original)
            del _parent(document, path)[path[-1]]
            if _problems(document, scratch) is None:
                accepted.append((_name(golden), _field(path)))
    assert not accepted
    assert len(tried) > 100


def _saved(tmp_path, spec, shapes):
    """The document of a graph holding one operation, C <- A ; B or C <- A."""
    tensors = [einsums.create_zero_tensor(n, list(s), dtype="float64") for n, s in zip("CAB", shapes, strict=False)]
    graph = cg.Graph("letters")
    with cg.capture(graph):
        (einsums.einsum if ";" in spec else einsums.permute)(spec, *tensors)
    path = str(tmp_path / "letters.eig.json")
    cg.save_graph(graph, path)
    return _load(path)


_CUBE = ((3, 3, 3), (3, 3), (3, 3))


@pytest.mark.parametrize(
    ("spec", "shapes", "change", "message"),
    [
        ("ijk <- ij ; jk", _CUBE, {"c_indices": ["z", "j", "k"]}, "output index 'z' appears in neither operand"),
        ("ijk <- ij ; jk", _CUBE, {"a_indices": ["z", "j"]}, "output index 'i' appears in neither operand"),
        ("ijk <- ij ; jk", _CUBE, {"b_indices": ["j", "z"]}, "output index 'k' appears in neither operand"),
        ("ijk <- ij ; jk", _CUBE, {"a_indices": []}, "first operand has no indices"),
        ("ijk <- ij ; jk", _CUBE, {"b_indices": []}, "second operand has no indices"),
        ("ijk <- ij ; jk", _CUBE, {"c_indices": []}, "gives its output 0 indices, and 'C' has rank 3"),
        ("ijk <- ij ; jk", _CUBE, {"a_indices": ["i", "j", "j"]}, "gives its operand A 3 indices, and 'A' has rank 2"),
        ("ijk <- ij ; jk", _CUBE, {"b_indices": ["k"]}, "gives its operand B 1 indices, and 'B' has rank 2"),
        ("ijk <- ij ; jk", ((2, 3, 4), (2, 3), (3, 4)), {"c_indices": ["j", "i", "k"]}, "uses index"),
        ("ijk <- P(ij) ij ; jk", _CUBE, {"operators": [[["i"], ["z"]]]}, "names index 'z', which is not an output index"),
        ("ijk <- P(ij) ij ; jk", _CUBE, {"operators": [[["i"], ["i"]]]}, "names index 'i' twice"),
        ("ijk <- P(ij) ij ; jk", _CUBE, {"operators": [[["i"], ["j"]], [["i"], ["j"]]]}, "another operator already permutes"),
        ("ijk <- P(ij) ij ; jk", _CUBE, {"operators": [[["i"]]]}, "needs at least two groups"),
        ("ijk <- P(ij) ij ; jk", _CUBE, {"operators": [[["i"], []]]}, "names no index"),
        ("ijk <- P(ij) ij ; jk", _CUBE, {"operators": [[["i"], [3]]]}, "expected an index letter"),
        ("ijk <- P(ij) ij ; jk", _CUBE, {"operators": [[["i"], "j"]]}, "expected an array"),
        ("ji <- ij", ((3, 3), (3, 3)), {"c_indices": ["z", "i"]}, "output index 'z' does not appear in the input"),
        ("ji <- ij", ((3, 3), (3, 3)), {"c_indices": ["i"]}, "output has 1 indices but input has 2"),
        ("ji <- ij", ((3, 3), (3, 3)), {"a_indices": []}, "input has no indices"),
        ("ji <- ij", ((3, 3), (3, 3)), {"c_indices": ["i"], "a_indices": ["i"]}, "gives its input 1 indices, and 'A' has rank 2"),
        ("ji <- ij", ((4, 3), (3, 4)), {"c_indices": ["i", "j"]}, "uses index"),
    ],
)
def test_letters_that_do_not_fit_are_reported(tmp_path, spec, shapes, change, message):
    document = _saved(tmp_path, spec, shapes)
    scratch = str(tmp_path / "changed.eig.json")
    assert _problems(document, scratch) is None
    document["nodes"][0]["descriptor"].update(change)
    problems = _problems(document, scratch)
    assert problems is not None and message in problems
    with pytest.raises(RuntimeError, match=re.escape(message)):
        cg.load_graph(scratch)


def test_a_different_valid_spec_still_loads(tmp_path):
    # The checks are on whether the letters fit, not on whether they are the ones that were saved.
    document = _saved(tmp_path, "ijk <- ij ; jk", _CUBE)
    document["nodes"][0]["descriptor"]["c_indices"] = ["k", "j", "i"]
    path = str(tmp_path / "other.eig.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(document, f)

    a, b = np.random.default_rng(3).standard_normal((2, 3, 3))
    graph, out = cg.load_graph(path), einsums.create_zero_tensor("C", [3, 3, 3], dtype="float64")
    operands = {"A": einsums.asarray(a), "B": einsums.asarray(b), "C": out}  # The graph does not keep them alive.
    for name, tensor in operands.items():
        graph.bind(name, tensor)
    graph.execute()
    np.testing.assert_allclose(np.asarray(out), np.einsum("ij,jk->kji", a, b), rtol=1e-12)
