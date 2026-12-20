#----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
#----------------------------------------------------------------------------------------------

set(SIMDTests Override.cpp)

foreach(test ${SIMDTests})
  get_filename_component(TestName ${test} NAME_WE)

  set(Sources ${test})

  source_group("Source Files" FILES ${Sources})

  einsums_add_executable(
    ${TestName}_test
    INTERNAL_FLAGS
    SOURCES ${Sources}
    NOINSTALL
  )

  einsums_add_unit_test("Modules.Einsums.SIMD" ${TestName})
endforeach()

# An override that cannot be honored must show at a release build's default log level (error). The
# library's own Stripes copy is the one that reports it, so these run a dispatch in a fresh process
# under the override and match the error line in its output.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
  set(SIMDForeignRung v4)
else()
  set(SIMDForeignRung sme)
endif()
foreach(case "bogus" "${SIMDForeignRung}")
  set(name Tests.Unit.Modules.Einsums.SIMD.OverrideReported.${case})
  add_test(NAME ${name} COMMAND Override_test "[.dispatch]")
  set_tests_properties(
    ${name}
    PROPERTIES ENVIRONMENT "EINSUMS_SIMD_ARCH=${case};EINSUMS_LOG_LEVEL=4"
               PASS_REGULAR_EXPRESSION "\\[error *\\].*requested dispatch rung.*${case}"
  )
endforeach()
