cmake_minimum_required(VERSION 3.25)
project(xpu VERSION 1.0.0 LANGUAGES CXX)

option(XPU_BUILD_TESTS "Build the xpu tests" ${PROJECT_IS_TOP_LEVEL})

find_package(OpenMP REQUIRED COMPONENTS CXX)

add_library(xpu INTERFACE)
add_library(xpu::xpu ALIAS xpu)
target_compile_features(xpu INTERFACE cxx_std_23)
target_link_libraries(xpu INTERFACE OpenMP::OpenMP_CXX)
target_sources(xpu INTERFACE
  FILE_SET HEADERS
  BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
  FILES
    xpu/detail/config.hpp
    xpu/detail/cpu/mdfor.hpp
    xpu/domain.hpp
    xpu/mdfor.hpp
    xpu/mdfor_each.hpp
    xpu/mdspan.hpp
    xpu/policy.hpp
    xpu/xpu.hpp
)
set_target_properties(xpu PROPERTIES VERIFY_INTERFACE_HEADER_SETS ON)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
set(package_dir ${CMAKE_INSTALL_LIBDIR}/cmake/xpu)
write_basic_package_version_file(xpuConfigVersion.cmake
  COMPATIBILITY SameMajorVersion ARCH_INDEPENDENT)
install(TARGETS xpu EXPORT xpuTargets FILE_SET HEADERS)
install(EXPORT xpuTargets NAMESPACE xpu:: DESTINATION ${package_dir})
install(FILES cmake/xpuConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/xpuConfigVersion.cmake
  DESTINATION ${package_dir})

if(XPU_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
