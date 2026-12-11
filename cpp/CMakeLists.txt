cmake_minimum_required(VERSION 3.20)
project(pid_control CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# The controller itself, as a small library.
add_library(pid src/pid.cpp)
target_include_directories(pid PUBLIC include)

# Command-line tool: reads "setpoint,measurement" lines, prints one torque per line.
# Python uses it to check that the C++ and Python controllers agree.
add_executable(pid_cli src/pid_cli.cpp)
target_link_libraries(pid_cli PRIVATE pid)

# C++ unit tests, run with ctest.
add_executable(test_pid tests/test_pid.cpp)
target_link_libraries(test_pid PRIVATE pid)

# On Windows with MinGW, bundle the C++ runtime so the .exe runs anywhere.
if(MINGW)
    target_link_options(pid_cli PRIVATE -static)
    target_link_options(test_pid PRIVATE -static)
endif()

enable_testing()
add_test(NAME test_pid COMMAND test_pid)
