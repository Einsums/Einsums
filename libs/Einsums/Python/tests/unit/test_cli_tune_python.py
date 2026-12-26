# ----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# ----------------------------------------------------------------------------------------------

"""``einsums tune`` and ``python -m einsums.tune``: measuring a machine and managing its profile.

Each case runs the command in a fresh process with its own cache and site directories, as a user
would, so neither the developer's own profile nor one the case writes leaks into another.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from einsums import hardware as hw

#: Sizes small enough that a full measuring run takes a second or two. The numbers are not looked
#: at; what is checked is that a run writes a profile this machine then uses.
QUICK = ["--min-size", "16", "--max-size", "32", "--num-points", "2", "--warmup", "0", "--repeats", "1", "--no-thread-sweep",
         "--probe-repeats", "1"]

#: The options the crossover probes measure.
TUNED = {
    "einsums:packed-gemm:outer-product-floor",
    "einsums:packed-gemm:outer-gemm-max",
    "einsums:packed-gemm:stream-min-elems",
    "einsums:packed-gemm:stream-elems-per-thread",
    "einsums:packed-gemm:skinny-max-n",
    "einsums:packed-gemm:skinny-k-cols-per-thread",
    "einsums:hardware:omp-break-even-flops-per-ns",
}

#: The options the skinny probes measure, and the probe lines that report them unmeasured. They
#: choose between the skinny kernel and a vendor GEMM that cannot be given threads; with a vendor
#: that can (OpenBLAS built for OpenMP, MKL), an unpinned call never takes the kernel and both
#: probes say so instead of writing a number.
SKINNY = {"einsums:packed-gemm:skinny-max-n", "einsums:packed-gemm:skinny-k-cols-per-thread"}
SKINNY_UNREACHABLE = "not measured: the vendor GEMM runs threaded here, so an unpinned call never takes the skinny kernel"


def _env(tmp_path: Path) -> dict[str, str]:
    for name in ("cache", "site"):
        (tmp_path / name).mkdir(exist_ok=True)
    return {**os.environ, "EINSUMS_CACHE_DIR": str(tmp_path / "cache"), "EINSUMS_HARDWARE_SITE_PROFILES": str(tmp_path / "site"),
            "EINSUMS_HARDWARE_PROFILE": "", "OMP_NUM_THREADS": "2"}


def _tune(tmp_path: Path, *args: str, module: str = "einsums.tune", **env: str) -> subprocess.CompletedProcess:
    command = [sys.executable, "-m", module, *(["tune"] if module == "einsums" else []), *args]
    return subprocess.run(command, capture_output=True, text=True, env={**_env(tmp_path), **env}, timeout=300)


def _cached(tmp_path: Path, fingerprint: str | None = None) -> Path:
    return tmp_path / "cache" / "profiles" / f"{fingerprint or hw.machine_fingerprint()}.json"


def _fingerprint(machine: dict) -> str:
    """The library's fingerprint: FNV-1a of the machine fields' canonical JSON."""
    fields = {key: value for key, value in machine.items() if key != "fingerprint"}
    value = 0xcbf29ce484222325
    for byte in json.dumps(fields, separators=(",", ":"), ensure_ascii=False).encode():
        value = ((value ^ byte) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def _profile(**changes) -> dict:
    document = json.loads(hw.profile_header_json())
    document["omp_region_cost_ns"] = {"2": 4242.0}
    document.update(changes)
    return document


def test_without_a_profile_the_reports_say_so(tmp_path):
    shown = _tune(tmp_path, "--show")
    assert shown.returncode == 0
    assert hw.machine_fingerprint() in shown.stdout and "none" in shown.stdout
    assert str(_cached(tmp_path)) in shown.stdout, "the search path tells a user where a profile would go"
    assert _tune(tmp_path, "--check").returncode == 1
    assert _tune(tmp_path, "--export").returncode == 1


def test_a_measured_profile_is_found_by_the_next_process(tmp_path):
    measured = _tune(tmp_path, *QUICK)
    assert measured.returncode == 0, measured.stderr
    assert _cached(tmp_path).is_file()
    document = json.loads(_cached(tmp_path).read_text())
    assert {"machine", "software", "measured", "omp_region_cost_ns", "cost_model"} <= set(document)

    # The contraction terms tiling prices against: GEMM rates on both engines, and the scatter's
    # and the packers' extra costs by run length.
    cpu = document["cost_model"]["cpu"]
    assert {point["engine"] for point in cpu["gemm_efficiency"]} == {"routed", "packed"}
    assert cpu["scatter"] and all(point["run"] > 0 and point["ns_per_element"] >= 0 for point in cpu["scatter"])
    assert cpu["pack"] and all(point["run"] > 0 and point["ns_per_element"] >= 0 for point in cpu["pack"])
    # The skinny kernel's rate for every element type, which prices a planned skinny contraction.
    assert set(cpu["skinny_gflops"]) == {"float32", "float64", "complex64", "complex128"}
    assert all(rate > 0 for rate in cpu["skinny_gflops"].values())

    # Every probe separates its two routes here, at two threads, so every option is written; a probe
    # that could not would say so rather than write a number. The skinny probes are the exception
    # where the vendor runs threaded: both report it, and neither option is written.
    lines = measured.stdout.splitlines()
    unreachable = [line for line in lines if SKINNY_UNREACHABLE in line]
    assert len(unreachable) in (0, 2), measured.stdout
    assert set(document["options"]) == (TUNED - SKINNY if unreachable else TUNED), measured.stdout
    assert not [line for line in lines if "not measured" in line and SKINNY_UNREACHABLE not in line], measured.stdout

    checked = _tune(tmp_path, "--check")
    assert checked.returncode == 0 and checked.stdout.strip() == str(_cached(tmp_path))
    assert _tune(tmp_path, "--export").stdout.strip() == str(_cached(tmp_path))
    assert "loaded" in _tune(tmp_path, "--show").stdout


def test_quick_measures_no_crossovers(tmp_path):
    measured = _tune(tmp_path, *QUICK, "--quick")
    assert measured.returncode == 0, measured.stderr
    assert "options" not in json.loads(_cached(tmp_path).read_text())


def test_einsums_tune_is_the_same_command(tmp_path):
    """`einsums tune` and `python -m einsums.tune` run the one implementation."""
    assert _tune(tmp_path, *QUICK, module="einsums").returncode == 0
    assert _tune(tmp_path, "--check", module="einsums").returncode == 0


def test_a_profile_for_this_machine_is_imported_for_it(tmp_path):
    source = tmp_path / "from-a-colleague.json"
    source.write_text(json.dumps(_profile()))
    imported = _tune(tmp_path, "--import", str(source))
    assert imported.returncode == 0 and "for this machine" in imported.stdout
    assert _cached(tmp_path).is_file()
    assert _tune(tmp_path, "--check").returncode == 0


def test_a_profile_for_another_machine_is_filed_for_that_machine(tmp_path):
    """On a cluster's shared home directory, a login node can import the compute nodes' profile."""
    machine = json.loads(hw.profile_header_json())["machine"]
    machine["logical_cores"] += 64
    machine["fingerprint"] = _fingerprint(machine)
    source = tmp_path / "compute-node.json"
    source.write_text(json.dumps(_profile(machine=machine)))

    imported = _tune(tmp_path, "--import", str(source))
    assert imported.returncode == 0 and "another kind" in imported.stdout
    assert _cached(tmp_path, machine["fingerprint"]).is_file()
    assert not _cached(tmp_path).exists()
    assert _tune(tmp_path, "--check").returncode == 1


def test_a_stale_profile_is_not_imported(tmp_path):
    software = json.loads(hw.profile_header_json())["software"]
    source = tmp_path / "old.json"
    source.write_text(json.dumps(_profile(software={**software, "blas": "SomeOtherBLAS 9.9"})))
    imported = _tune(tmp_path, "--import", str(source))
    assert imported.returncode == 1 and "not importing" in imported.stdout
    assert not (tmp_path / "cache" / "profiles").exists()


@pytest.mark.parametrize("args", [["--max-szie", "64"], ["--repeats", "many"], ["--repeats", "3x"], ["--repeats", "-1"], ["--import"],
                                  ["--dtype", "half"], ["--thread-repeats"], ["--thread-max-mb", "1.5"], ["--repeats", "0"],
                                  ["--num-points", "0"], ["--min-size", "64", "--max-size", "32"]])
def test_bad_arguments_are_refused_rather_than_ignored(tmp_path, args):
    """A misspelt size used to run silently with the default."""
    refused = _tune(tmp_path, *args)
    assert refused.returncode == 2 and refused.stderr.strip()
    assert not (tmp_path / "cache" / "profiles").exists()


def test_output_writes_there_and_leaves_the_cache_alone(tmp_path):
    named = tmp_path / "mine.json"
    measured = _tune(tmp_path, *QUICK, "--quick", "--dtype", "float", "--output", str(named))
    assert measured.returncode == 0, measured.stderr
    assert json.loads(named.read_text())["cost_model"]["cpu"]["peak_gflops_fp32"] > 0
    assert not (tmp_path / "cache" / "profiles").exists()
    assert _tune(tmp_path, "--check").returncode == 1, "a profile written elsewhere is not in effect"


def test_a_profile_that_cannot_be_written_is_an_error(tmp_path):
    blocked = tmp_path / "a-file"
    blocked.write_text("")
    measured = _tune(tmp_path, *QUICK, "--quick", "--output", str(blocked / "profile.json"))
    assert measured.returncode == 1 and "ERROR" in measured.stdout
    assert "Profile saved" not in measured.stdout


def test_a_stale_profile_is_reported_with_its_reason(tmp_path):
    software = json.loads(hw.profile_header_json())["software"]
    _cached(tmp_path).parent.mkdir(parents=True)
    _cached(tmp_path).write_text(json.dumps(_profile(software={**software, "blas": "SomeOtherBLAS 9.9"})))
    checked = _tune(tmp_path, "--check")
    assert checked.returncode == 1
    assert "stale" in checked.stdout and str(_cached(tmp_path)) in checked.stdout and "SomeOtherBLAS 9.9" in checked.stdout
    shown = _tune(tmp_path, "--show")
    assert shown.returncode == 0 and "Reason:" in shown.stdout and "SomeOtherBLAS 9.9" in shown.stdout


def test_the_thread_sweep_records_every_curve_at_each_width(tmp_path):
    sweep = [arg for arg in QUICK if arg != "--no-thread-sweep"]
    measured = _tune(tmp_path, *sweep, "--quick", "--thread-repeats", "1", "--thread-max-mb", "1")
    assert measured.returncode == 0, measured.stderr
    points = json.loads(_cached(tmp_path).read_text())["cost_model"]["cpu"]["thread_efficiency"]
    widths: dict[tuple, list[int]] = {}
    for point in points:
        curve = (point["family"], point["size_class"], point["route"], point.get("member_extent", 0))
        widths.setdefault(curve, []).append(point["width"])
    assert f"swept {len(widths)} cells" in measured.stdout
    assert widths and all(measured_at == [1, 2] for measured_at in widths.values()), "one point at each width of two threads"
    assert _tune(tmp_path, "--check").returncode == 0, "the library reads back the curves it wrote"


def test_one_thread_measures_no_parallel_threshold(tmp_path):
    """Nothing forks at one thread, so the options that say when to fork are left alone."""
    measured = _tune(tmp_path, *[arg for arg in QUICK if arg != "--no-thread-sweep"], OMP_NUM_THREADS="1")
    assert measured.returncode == 0, measured.stderr
    document = json.loads(_cached(tmp_path).read_text())
    forking = {"einsums:packed-gemm:stream-elems-per-thread", "einsums:hardware:omp-break-even-flops-per-ns"}
    assert not (forking | SKINNY) & set(document.get("options", {})), measured.stdout
    assert measured.stdout.count("not measured: one thread") == 4, measured.stdout
    assert not document["cost_model"]["cpu"].get("thread_efficiency")


def test_help_lists_the_actions(tmp_path):
    helped = _tune(tmp_path, "--help")
    assert helped.returncode == 0
    assert all(action in helped.stdout for action in ("--show", "--check", "--import", "--export", "--output"))
