#----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
#----------------------------------------------------------------------------------------------

# Apiary - the annotation contract plus the binding/docs codegen tool.
#
# Two independent pieces come out of this, and the distinction drives everything below:
#
# * apiary::annotations - header-only APIARY_* macros. Reached transitively from Logging.hpp, so
#   EVERY translation unit needs them, which makes this an unconditional dependency of the C++ build
#   and of any downstream find_package(Einsums) - including a pure-C++ (EINSUMS_BUILD_PYTHON=OFF)
#   install that never generates a binding.
# * apiary::apiary - the libtooling codegen executable. It drives the per-module pybind11 bindings
#   (EINSUMS_BUILD_PYTHON) and the C++ API reference (EINSUMS_WITH_DOCUMENTATION), and it pulls in
#   the Clang/LLVM dev stack, so only those two consumers need it.
#
# Apiary is on conda-forge, so the einsums-dev environment supplies both. The FIND_PACKAGE_ARGS
# branch below takes that install when it is there and falls back to building the tagged release
# from source when it is not - the same shape as the other Einsums_Setup*.cmake modules.
#
# APIARY_BUILD_TOOL decides both paths. An installed Apiary is two components, and conda-forge ships
# them as two packages: apiary-annotations (the macros, no Clang/LLVM) and apiary (the tool, on top).
# A configuration that generates code asks find_package for the tool component, so an install of the
# annotations alone is passed over for the source build rather than accepted and then failing in
# codegen. On the source fallback the option keeps Clang/LLVM out of a configuration that only wants
# the macros. Our 3.27 floor means CMP0077 is NEW, so this normal variable drives Apiary's option()
# directly.

include(FetchContent)

# Apiary's emitted C++ is tied to the Clang type printer it was built against, and its CMake helper
# API is what einsums_finalize_pybind() calls into, so the range is bounded on both sides to stay on
# 2.x. The floor is 2.0.0, which changed what the bindings look like from Python: a nested enum is
# registered in its class (einsums.io.TensorFile.Mode), enums are enum.Enum under pybind11 as well,
# and a name that is a Python keyword takes a trailing underscore. It also parses headers in the
# build's C++ standard, requires a MODULE for each binding, and reports at generation time a
# parameter the binding library cannot convert. Earlier releases supplied what the rest of this
# build relies on: the single exact-type dispatch entry for a name with many instantiations, which
# keeps a small einsum from Python cheap (1.5), apiary_find_backend and <apiary/Python.hpp> (1.4),
# the tool component and the annotations-only package (1.3.1), and LLVM 22 and 23 support with the
# C++ docs driver's --exclude-header (1.2).
# EinsumsConfig.cmake asks for the same range.
set(EINSUMS_APIARY_VERSION 2.0.0...<3)
set(_einsums_apiary_find_args ${EINSUMS_APIARY_VERSION} CONFIG)
if(EINSUMS_BUILD_PYTHON OR EINSUMS_WITH_DOCUMENTATION)
  set(APIARY_BUILD_TOOL ON)
  list(APPEND _einsums_apiary_find_args COMPONENTS tool)
else()
  set(APIARY_BUILD_TOOL OFF)
endif()

# Apiary's default binding library is nanobind, but Einsums builds _core with pybind11 unless told
# otherwise. Two binding libraries share C++ types only with modules built by the same library, and
# psi4 is built on pybind11: a psi4 plugin that links Einsums hands RuntimeTensors to and from
# _core. The stage modules einsums.stages writes (the DLPNO example is one) are pybind11 code for
# the same reason. Set here, before Apiary declares APIARY_BACKEND, so the cache entry Apiary finds
# is this one and -DAPIARY_BACKEND=nanobind still overrides it.
set(APIARY_BACKEND
    "pybind11"
    CACHE STRING "Python-binding library apiary targets: nanobind or pybind11"
)

fetchcontent_declare(
  Apiary
  URL https://github.com/Einsums/Apiary/archive/refs/tags/v2.0.0.tar.gz
  URL_HASH SHA256=f83190d9926964d4509b5e46b39b4a346dccc7a69da7f53e73130033d0bcf26f
  # An installed apiary outside the range, or without the tool when it is needed, is passed over,
  # and this builds 2.0.0 instead, against whatever LLVM the environment provides.
  FIND_PACKAGE_ARGS ${_einsums_apiary_find_args}
)

fetchcontent_makeavailable(Apiary)

# Where <apiary/Annotations.hpp> lives, as a plain path. The codegen custom commands hand apiary its
# own include roots as bare ``-I`` strings rather than as usage requirements of a target, so a
# genex-bearing property value is no use to them.
if(Apiary_FOUND)
  get_target_property(EINSUMS_APIARY_INCLUDE_DIR apiary::annotations INTERFACE_INCLUDE_DIRECTORIES)
  if(NOT EINSUMS_APIARY_INCLUDE_DIR)
    message(FATAL_ERROR "Apiary was found at ${Apiary_DIR} but apiary::annotations carries no include "
                        "directory, so <apiary/Annotations.hpp> is unreachable. The install is incomplete."
    )
  endif()
  # The install writes the same directory through both INCLUDES DESTINATION and the target's own
  # INSTALL_INTERFACE, so the list can repeat itself; one entry is all the flag needs.
  list(GET EINSUMS_APIARY_INCLUDE_DIR 0 EINSUMS_APIARY_INCLUDE_DIR)
else()
  set(EINSUMS_APIARY_INCLUDE_DIR "${apiary_SOURCE_DIR}/include")
endif()

# einsums_public_flags carries apiary::annotations in its link interface, and Einsums exports that
# target into the build tree with export(TARGETS ...) (see Einsums_GeneratePackage). That command
# refuses a dependency which is neither IMPORTED nor itself exported into the build tree. A
# from-source Apiary is exactly that: install(EXPORT ApiaryTargets) puts apiary_annotations in an
# INSTALL export set, which the install rules are happy with and the build-tree export is not. So
# give it a build-tree export set as well. A found Apiary needs none of this - its targets arrive
# IMPORTED and satisfy the check on their own, which is why this failure only ever appears on the
# fallback path.
if(NOT Apiary_FOUND)
  export(EXPORT ApiaryTargets NAMESPACE apiary:: FILE "${CMAKE_BINARY_DIR}/ApiaryTargets.cmake")
endif()

# Probe the build compiler for the system/stdlib include paths libtooling needs (resource-dir, conda
# isystem, C++ stdlib dirs). Results land in APIARY_SYSTEM_FLAGS / APIARY_* and are consumed by
# einsums_finalize_pybind(). Only meaningful when the codegen executable is actually available.
if(TARGET apiary::apiary)
  apiary_detect_toolchain(CXX_STANDARD ${EINSUMS_WITH_CXX_STANDARD})
endif()
