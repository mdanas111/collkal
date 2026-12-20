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
 
add_executable(CollkalExample examples/quickstart.cpp)
target_link_libraries(CollkalExample PRIVATE collkal)

enable_testing()
add_executable(CollkalTests tests/collkal_tests.cpp)
target_link_libraries(CollkalTests PRIVATE collkal)
add_test(NAME CollkalTests COMMAND CollkalTests)
