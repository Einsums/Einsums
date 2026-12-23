#----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
#----------------------------------------------------------------------------------------------

include(FetchContent)
fetchcontent_declare(
  cpptrace
  GIT_REPOSITORY https://github.com/jeremy-rifkin/cpptrace.git
  GIT_TAG v1.0.1 # <HASH or TAG>
  FIND_PACKAGE_ARGS
  1.0
)

# Build it without its C++20 module.
#
# cpptrace adds a module interface unit whenever the standard is C++20 and the compiler is GCC 15+,
# Clang 16+ or MSVC 19.34+, without asking whether the generator can build modules. The Makefile
# generators cannot, so configuring with them failed outright (Einsums#332). Einsums includes
# cpptrace's headers and never imports the module, so nothing is lost. Upstream has agreed to make
# this the default (jeremy-rifkin/cpptrace#327).
set(CPPTRACE_DISABLE_CXX_20_MODULES ON)

fetchcontent_makeavailable(cpptrace)
