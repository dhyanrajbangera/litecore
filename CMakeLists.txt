cmake_minimum_required(VERSION 3.20)
project(litecore VERSION 0.1.0 LANGUAGES CXX)

add_library(litecore INTERFACE)
target_include_directories(litecore INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(litecore INTERFACE cxx_std_20)

option(LITECORE_BUILD_EXAMPLES "Build Litecore examples" ON)
if(LITECORE_BUILD_EXAMPLES)
  add_executable(litecore_linear examples/linear.cpp)
  target_link_libraries(litecore_linear PRIVATE litecore)
endif()
