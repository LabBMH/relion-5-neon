cmake_minimum_required(VERSION 3.18)
project(sidesplitter_neon C CXX)

# Standalone GPL-3.0 out-of-tree CMake build for SideSplitter V1.2
# (upstream commit 4978ea3 + Neon OpenMP/64-bit fixes + optional CUDA FP32 cuFFT backend).
# Strictly standalone executable - NEVER linked into GPL-2.0-or-later relion_lib!

option(ENABLE_CUDA "Build sidesplitter_neon with opt-in CUDA cuFFT acceleration" ON)
set(SIDESPLITTER_STOCK_SRC "" CACHE PATH "Optional path to read-only upstream SideSplitter source tree (builds sidesplitter_stock oracle)")
set(SIDESPLITTER_NEON_SRC  "" CACHE PATH "Path to staged/patched Neon SideSplitter source tree (builds sidesplitter_neon)")

if(NOT SIDESPLITTER_STOCK_SRC AND NOT SIDESPLITTER_NEON_SRC)
    message(FATAL_ERROR "Set at least one of -DSIDESPLITTER_STOCK_SRC=... or -DSIDESPLITTER_NEON_SRC=...")
endif()

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release")
endif()

find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)

find_path(FFTW3_INCLUDE_DIR NAMES fftw3.h REQUIRED)
find_library(FFTW3_LIBRARY NAMES fftw3 REQUIRED)
find_library(FFTW3_THREADS_LIBRARY NAMES fftw3_threads REQUIRED)

message(STATUS "SideSplitter FFTW3 include:     ${FFTW3_INCLUDE_DIR}")
message(STATUS "SideSplitter FFTW3 library:     ${FFTW3_LIBRARY}")
message(STATUS "SideSplitter FFTW3_threads lib: ${FFTW3_THREADS_LIBRARY}")

set(SIDESPLITTER_C_FILES
    main.c
    interact.c
    fouriers.c
    realspace.c
    suppress.c
    truncate.c
)

# Optional stock oracle target (verbatim upstream 4978ea3, zero modifications)
if(SIDESPLITTER_STOCK_SRC)
    set(STOCK_SRCS)
    foreach(F IN LISTS SIDESPLITTER_C_FILES)
        list(APPEND STOCK_SRCS "${SIDESPLITTER_STOCK_SRC}/${F}")
    endforeach()
    add_executable(sidesplitter_stock ${STOCK_SRCS})
    set_target_properties(sidesplitter_stock PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON)
    target_include_directories(sidesplitter_stock PRIVATE "${SIDESPLITTER_STOCK_SRC}" "${FFTW3_INCLUDE_DIR}")
    target_compile_options(sidesplitter_stock PRIVATE -O3 -DNDEBUG)
    target_link_libraries(sidesplitter_stock PRIVATE
        ${FFTW3_LIBRARY}
        ${FFTW3_THREADS_LIBRARY}
        m
        Threads::Threads
    )
endif()

# Neon target (OpenMP + 64-bit fixes + FFTW_ESTIMATE/prime-factor FFTW_MEASURE + optional CUDA cuFFT backend)
if(SIDESPLITTER_NEON_SRC)
    set(NEON_SRCS)
    foreach(F IN LISTS SIDESPLITTER_C_FILES)
        list(APPEND NEON_SRCS "${SIDESPLITTER_NEON_SRC}/${F}")
    endforeach()

    set(USE_CUDA OFF)
    set(CUDA_GENCODE_FLAGS)

    if(ENABLE_CUDA)
        include(CheckLanguage)
        check_language(CUDA)
        if(CMAKE_CUDA_COMPILER)
            enable_language(CUDA)
            find_package(CUDAToolkit REQUIRED)
            set(USE_CUDA ON)
            message(STATUS "SideSplitter CUDA compiler: ${CMAKE_CUDA_COMPILER} (version ${CMAKE_CUDA_COMPILER_VERSION})")

            # Detect nvcc toolkit version gracefully so older CUDA toolkits also compile cleanly,
            # while CUDA >= 12.8 emits full fatbin sm_75, sm_80, sm_86, sm_89, sm_120 + compute_120 PTX.
            list(APPEND CUDA_GENCODE_FLAGS -gencode=arch=compute_75,code=sm_75)
            if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "11.0")
                list(APPEND CUDA_GENCODE_FLAGS -gencode=arch=compute_80,code=sm_80)
            endif()
            if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "11.1")
                list(APPEND CUDA_GENCODE_FLAGS -gencode=arch=compute_86,code=sm_86)
            endif()
            if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "11.8")
                list(APPEND CUDA_GENCODE_FLAGS -gencode=arch=compute_89,code=sm_89)
            endif()
            if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
                list(APPEND CUDA_GENCODE_FLAGS
                    -gencode=arch=compute_120,code=sm_120
                    -gencode=arch=compute_120,code=compute_120
                )
            elseif(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "11.8")
                list(APPEND CUDA_GENCODE_FLAGS -gencode=arch=compute_89,code=compute_89)
            elseif(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "11.1")
                list(APPEND CUDA_GENCODE_FLAGS -gencode=arch=compute_86,code=compute_86)
            else()
                list(APPEND CUDA_GENCODE_FLAGS -gencode=arch=compute_75,code=compute_75)
            endif()
            message(STATUS "SideSplitter CUDA gencode flags: ${CUDA_GENCODE_FLAGS}")

            list(APPEND NEON_SRCS "${SIDESPLITTER_NEON_SRC}/sidesplitter_gpu.cu")
        else()
            message(WARNING "CUDA compiler not found: building sidesplitter_neon CPU-only (OpenMP + FFTW3).")
        endif()
    endif()

    add_executable(sidesplitter_neon ${NEON_SRCS})
    set_target_properties(sidesplitter_neon PROPERTIES
        C_STANDARD 99
        C_STANDARD_REQUIRED ON
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
    )
    if(USE_CUDA)
        set_target_properties(sidesplitter_neon PROPERTIES
            CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED ON
            CUDA_ARCHITECTURES OFF
        )
        target_compile_definitions(sidesplitter_neon PRIVATE HAVE_CUDA=1)
    endif()

    target_include_directories(sidesplitter_neon PRIVATE
        "${SIDESPLITTER_NEON_SRC}"
        "${FFTW3_INCLUDE_DIR}"
    )

    target_compile_options(sidesplitter_neon PRIVATE
        $<$<COMPILE_LANGUAGE:C>:-O3 -DNDEBUG -Wall -Wextra -Wno-unused-parameter ${OpenMP_C_FLAGS}>
        $<$<COMPILE_LANGUAGE:CXX>:-O3 -DNDEBUG ${OpenMP_CXX_FLAGS}>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 -DNDEBUG ${CUDA_GENCODE_FLAGS} -Xcompiler=-O3>
    )

    target_link_libraries(sidesplitter_neon PRIVATE
        ${FFTW3_LIBRARY}
        ${FFTW3_THREADS_LIBRARY}
        OpenMP::OpenMP_C
        m
        Threads::Threads
    )

    if(USE_CUDA)
        target_link_libraries(sidesplitter_neon PRIVATE
            CUDA::cufft
            CUDA::cudart
        )
        # Ensure C++ stdlib links cleanly when main is C and GPU backend is CUDA C++
        set_target_properties(sidesplitter_neon PROPERTIES LINKER_LANGUAGE CXX)
    endif()
endif()
