cmake_minimum_required(VERSION 3.16)
project(hestonsmile VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

if(MINGW)
  # Fully static binaries: immune to other MinGW runtimes on PATH (e.g. Git's).
  add_link_options(-static -static-libgcc -static-libstdc++)
endif()

option(HS_OPENMP "Parallelise rough-Heston CF and Monte Carlo with OpenMP" ON)
option(HS_BUILD_TESTS "Build unit tests" ON)

add_library(hs_core STATIC
  src/black_scholes.cpp
  src/models.cpp
  src/cos.cpp
  src/optim.cpp
  src/calibration.cpp
  src/monte_carlo.cpp)
target_include_directories(hs_core PUBLIC include)
set_target_properties(hs_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(hs_core PRIVATE -Wall -Wextra -Wpedantic)
endif()
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  # Complex multiplication without C99 Annex G inf/nan recovery: ~3x faster CF.
  target_compile_options(hs_core PUBLIC -fcx-limited-range)
elseif(MSVC)
  target_compile_options(hs_core PRIVATE /W4 /D_USE_MATH_DEFINES)
endif()

if(HS_OPENMP)
  if(MINGW)
    # FindOpenMP pins libgomp.dll.a; plain -fopenmp + -static links libgomp.a.
    target_compile_options(hs_core PUBLIC -fopenmp)
    target_link_options(hs_core PUBLIC -fopenmp)
  else()
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
      target_link_libraries(hs_core PUBLIC OpenMP::OpenMP_CXX)
    endif()
  endif()
endif()

# Shared library with a C ABI for the Python layer (python/hestonsmile/core.py).
add_library(hestonsmile SHARED src/capi.cpp)
target_link_libraries(hestonsmile PRIVATE hs_core)
set_target_properties(hestonsmile PROPERTIES PREFIX "lib")

# Command-line tool: calibrate a surface CSV.
add_executable(hs_calibrate apps/hs_calibrate.cpp)
target_link_libraries(hs_calibrate PRIVATE hs_core)

if(HS_BUILD_TESTS)
  enable_testing()
  add_executable(hs_tests tests/test_main.cpp)
  target_link_libraries(hs_tests PRIVATE hs_core)
  add_test(NAME unit COMMAND hs_tests)
endif()
