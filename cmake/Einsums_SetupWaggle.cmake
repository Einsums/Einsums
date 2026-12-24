#----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
#----------------------------------------------------------------------------------------------

# Waggle (https://github.com/Einsums/Waggle), the profiler that began as Einsums' Profile module and
# that Einsums shares with the other libraries in a process: the collector library, the headers its
# zone macros come from, and the waggle Python package behind `einsums profiler`.
#
# An installed Waggle is used when found; otherwise the pinned commit is fetched and built here. To
# work on both at once, configure with -DFETCHCONTENT_SOURCE_DIR_WAGGLE=<Waggle checkout>.

include(FetchContent)

# A Waggle built here leaves out its own tests, which Waggle's CI runs on every platform; Einsums'
# profiler tests exercise it through Einsums.
if(EINSUMS_BUILD_PYTHON)
  # The waggle package beside the einsums package, in the build tree and in the install:
  # `einsums profiler` runs its viewer, and einsums.profile is its waggle._core.
  set(WAGGLE_PYTHON_STAGING_DIR "${CMAKE_BINARY_DIR}/lib")
  set(WAGGLE_PYTHON_INSTALL_DIR "${EINSUMS_INSTALL_PYMODDIR}")
  set(WAGGLE_BUILD_PYTHON ON)
endif()

# The oldest Waggle Einsums accepts, here and in the installed EinsumsConfig.cmake. The pinned commit
# below is what is built when none is installed, and may be newer.
set(EINSUMS_WAGGLE_VERSION 1.2)

fetchcontent_declare(
  Waggle
  GIT_REPOSITORY https://github.com/Einsums/Waggle.git
  GIT_TAG 442c55c44bd1cc6f6fba03796681800a8f10326e # v1.3.0
  FIND_PACKAGE_ARGS
  ${EINSUMS_WAGGLE_VERSION}
  CONFIG
)
fetchcontent_makeavailable(Waggle)
