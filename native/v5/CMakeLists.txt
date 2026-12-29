cmake_minimum_required(VERSION 3.20)
project(molmcs_v5 LANGUAGES CXX)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  set(x86 ON)
endif()
option(MOLMCS_V5_ENABLE_AVX2 "Use AVX2, BMI and POPCNT" ${x86})

find_package(Threads REQUIRED)
add_library(molmcs_v5 SHARED v5_engine.cpp)
add_library(molmcs_v5_static STATIC v5_engine.cpp)
foreach(target molmcs_v5 molmcs_v5_static)
  target_compile_features(${target} PUBLIC cxx_std_20)
  target_compile_options(${target} PRIVATE -Wall -Wextra -Wno-psabi
    $<$<BOOL:${MOLMCS_V5_ENABLE_AVX2}>:-mavx2;-mbmi;-mbmi2;-mpopcnt>)
  target_link_libraries(${target} PRIVATE Threads::Threads)
endforeach()
install(TARGETS molmcs_v5 molmcs_v5_static)
install(FILES molmcs_api.h TYPE INCLUDE)
