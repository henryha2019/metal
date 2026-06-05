cmake_minimum_required(VERSION 3.20)

project(raw_metal_q4_matvec LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(APPLE)
  enable_language(OBJCXX)

  set(CMAKE_OBJCXX_STANDARD 17)
  set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
  set(CMAKE_OBJCXX_EXTENSIONS OFF)

  find_library(METAL_FRAMEWORK Metal REQUIRED)
  find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)

  add_executable(metal_q4_matvec
    tools/metal_q4_matvec.mm
    src/metal_context.mm
    src/metal_qmatvec.mm
  )

  target_include_directories(metal_q4_matvec PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
  )

  set_source_files_properties(
    tools/metal_q4_matvec.mm
    src/metal_context.mm
    src/metal_qmatvec.mm
    PROPERTIES LANGUAGE OBJCXX
  )

  target_compile_options(metal_q4_matvec PRIVATE -fobjc-arc)
  target_compile_definitions(metal_q4_matvec PRIVATE
    METAL_Q4_SOURCE_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}\"
  )
  target_link_libraries(metal_q4_matvec PRIVATE
    ${METAL_FRAMEWORK}
    ${FOUNDATION_FRAMEWORK}
  )

  add_custom_command(TARGET metal_q4_matvec POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
      ${CMAKE_CURRENT_SOURCE_DIR}/shaders/metal
      $<TARGET_FILE_DIR:metal_q4_matvec>/shaders/metal
  )
else()
  message(STATUS "Native Metal Q4_0 matvec target is disabled: Metal is only available on APPLE platforms.")
endif()
