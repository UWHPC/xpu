set(CMAKE_EXPORT_COMPILE_COMMANDS ON) # for clangd

include(FetchContent)
set(INSTALL_GTEST OFF)
FetchContent_Declare(googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.17.0.tar.gz)
FetchContent_MakeAvailable(googletest)
include(GoogleTest)

function(xpu_add_test name)
  add_executable(${name}_test ${name}_test.cpp)
  target_link_libraries(${name}_test PRIVATE xpu::xpu GTest::gtest_main)
  target_compile_options(${name}_test PRIVATE -Wall -Wextra -Werror)
  gtest_discover_tests(${name}_test)
endfunction()

xpu_add_test(build)
xpu_add_test(domain)
xpu_add_test(mdfor)
xpu_add_test(mdfor_each)
xpu_add_test(policy)
