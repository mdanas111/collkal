cmake_minimum_required(VERSION 3.16)
project(Collkal VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(collkal INTERFACE)
target_include_directories(collkal INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
 
add_library(collkal_c src/c_api.cpp)
target_link_libraries(collkal_c PUBLIC collkal)

add_executable(CollkalExample examples/quickstart.cpp)
target_link_libraries(CollkalExample PRIVATE collkal)

add_executable(collkal_cli tools/collkal_cli.cpp)
target_link_libraries(collkal_cli PRIVATE collkal)

enable_testing()
add_executable(CollkalTests tests/collkal_tests.cpp)
target_link_libraries(CollkalTests PRIVATE collkal)
add_test(NAME CollkalTests COMMAND CollkalTests)

add_executable(CollkalAdvancedTests tests/collkal_advanced_tests.cpp)
target_link_libraries(CollkalAdvancedTests PRIVATE collkal collkal_c)
add_test(NAME CollkalAdvancedTests COMMAND CollkalAdvancedTests)

find_package(Threads REQUIRED)
add_executable(CollkalStressTests tests/collkal_stress_tests.cpp)
target_link_libraries(CollkalStressTests PRIVATE collkal Threads::Threads)
add_test(NAME CollkalStressTests COMMAND CollkalStressTests)

add_executable(CollkalExtendedTests tests/collkal_extended_tests.cpp)
target_link_libraries(CollkalExtendedTests PRIVATE collkal Threads::Threads)
add_test(NAME CollkalExtendedTests COMMAND CollkalExtendedTests)
