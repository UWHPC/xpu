function(xpu_add_backend_benchmark module)
  if(XPU_CUDA)
    set(source ${module}/cuda.cu)
  else()
    set(source ${module}/cpu.cpp)
  endif()

  if(NOT EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${source})
    return()
  endif()

  set(target xpu_bench_${module})
  add_executable(${target} ${source})
  target_link_libraries(${target} PRIVATE xpu::xpu)

  if(XPU_CUDA)
    set_target_properties(${target} PROPERTIES
      CUDA_STANDARD 23
      CUDA_STANDARD_REQUIRED ON
    )
  else()
    set_target_properties(${target} PROPERTIES
      CXX_STANDARD 23
      CXX_STANDARD_REQUIRED ON
    )
  endif()
endfunction()

foreach(module IN ITEMS
  saxpy
)
  xpu_add_backend_benchmark(${module})
endforeach()
