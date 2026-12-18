cmake_minimum_required(VERSION 3.16)
project(ctffind5_neon C CXX)

# Standalone out-of-tree CMake build for CTFFIND 5.0.2 (timothygrant80/cisTEM @ 455de9a)
# using system FFTW3f + LibTIFF and static headless wxBase 3.2 (zero MKL, zero GUI deps).
# Strict IEEE-754 flags: -O3 -DNDEBUG -march=native -fprotect-parens (NEVER -ffast-math).

set(CISTEM_STOCK_SRC "" CACHE PATH "Path to verbatim read-only cisTEM CTFFIND 5.0.2 source tree")
set(CISTEM_NEON_SRC "" CACHE PATH "Path to staged/patched Neon cisTEM CTFFIND 5.0.2 source tree")
set(WX_CONFIG "" CACHE FILEPATH "Path to static headless wxBase 3.2 wx-config executable")

if(NOT CISTEM_STOCK_SRC AND NOT CISTEM_NEON_SRC)
    message(FATAL_ERROR "Set at least one of -DCISTEM_STOCK_SRC=... or -DCISTEM_NEON_SRC=...")
endif()

if(NOT WX_CONFIG OR NOT EXISTS "${WX_CONFIG}")
    message(FATAL_ERROR "WX_CONFIG must point to the static headless wxBase 3.2 wx-config script (got '${WX_CONFIG}')")
endif()

find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)
find_package(TIFF REQUIRED)
find_package(ZLIB REQUIRED)

find_path(FFTW3F_INCLUDE_DIR NAMES fftw3.h REQUIRED)
find_library(FFTW3F_LIBRARY NAMES fftw3f REQUIRED)

# Query static headless wxBase flags (base, net, xml)
execute_process(
    COMMAND "${WX_CONFIG}" --static=yes --cppflags base
    OUTPUT_VARIABLE WX_CPPFLAGS_RAW
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE WX_CPP_RC
)
if(NOT WX_CPP_RC EQUAL 0)
    message(FATAL_ERROR "wx-config --static=yes --cppflags base failed with code ${WX_CPP_RC}")
endif()

execute_process(
    COMMAND "${WX_CONFIG}" --static=yes --libs base,net,xml
    OUTPUT_VARIABLE WX_LIBS_RAW
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE WX_LIBS_RC
)
if(NOT WX_LIBS_RC EQUAL 0)
    message(FATAL_ERROR "wx-config --static=yes --libs base,net,xml failed with code ${WX_LIBS_RC}")
endif()

string(REPLACE "-fno-exceptions" "" WX_CPPFLAGS_CLEAN "${WX_CPPFLAGS_RAW}")
separate_arguments(WX_COMPILE_OPTIONS UNIX_COMMAND "${WX_CPPFLAGS_CLEAN}")
separate_arguments(WX_LINK_OPTIONS UNIX_COMMAND "${WX_LIBS_RAW}")

message(STATUS "CTFFIND5 FFTW3f include: ${FFTW3F_INCLUDE_DIR}")
message(STATUS "CTFFIND5 FFTW3f library: ${FFTW3F_LIBRARY}")
message(STATUS "CTFFIND5 TIFF library:   ${TIFF_LIBRARIES}")
message(STATUS "CTFFIND5 wx-config:      ${WX_CONFIG}")

set(CISTEM_CORE_REL_SOURCES
    src/core/stopwatch.cpp
    src/core/functions.cpp
    src/core/globals.cpp
    src/core/randomnumbergenerator.cpp
    src/core/userinput.cpp
    src/core/angles_and_shifts.cpp
    src/core/parameter_constraints.cpp
    src/core/assets.cpp
    src/core/asset_group.cpp
    src/core/curve.cpp
    src/core/image.cpp
    src/core/spectrum_image.cpp
    src/core/electron_dose.cpp
    src/core/matrix.cpp
    src/core/symmetry_matrix.cpp
    src/core/abstract_image_file.cpp
    src/core/mrc_header.cpp
    src/core/mrc_file.cpp
    src/core/tiff_file.cpp
    src/core/dm_file.cpp
    src/core/image_file.cpp
    src/core/sqlite/sqlite3.c
    src/core/database.cpp
    src/core/project.cpp
    src/core/reconstruct_3d.cpp
    src/core/reconstructed_volume.cpp
    src/core/resolution_statistics.cpp
    src/core/particle.cpp
    src/core/socket_communication_utils/job_packager.cpp
    src/core/job_tracker.cpp
    src/core/run_command.cpp
    src/core/socket_communication_utils/run_profile.cpp
    src/core/socket_communication_utils/run_profile_manager.cpp
    src/core/myapp.cpp
    src/core/empirical_distribution.cpp
    src/core/ctf.cpp
    src/core/numeric_text_file.cpp
    src/core/progressbar.cpp
    src/core/downhill_simplex.cpp
    src/core/brute_force_search.cpp
    src/core/va04.cpp
    src/core/conjugate_gradient.cpp
    src/core/euler_search.cpp
    src/core/frealign_parameter_file.cpp
    src/core/basic_star_file_reader.cpp
    src/core/refinement_package.cpp
    src/core/template_matches_package.cpp
    src/core/refinement.cpp
    src/core/classification.cpp
    src/core/particle_finder.cpp
    src/core/classification_selection.cpp
    src/core/rle3d.cpp
    src/core/angular_distribution_histogram.cpp
    src/core/local_resolution_estimator.cpp
    src/core/cistem_parameters.cpp
    src/core/cistem_star_file_reader.cpp
    src/core/socket_communication_utils/socket_communicator.cpp
    src/core/json/jsonval.cpp
    src/core/json/jsonreader.cpp
    src/core/json/jsonwriter.cpp
    src/core/ccl3d.cpp
    src/core/template_matching.cpp
    src/core/eer_file.cpp
    src/core/pdb.cpp
    src/core/scattering_potential.cpp
    src/core/padded_coordinates.cpp
)

set(CISTEM_CTFFIND_REL_SOURCES
    src/programs/ctffind/ctffind.cpp
    src/programs/ctffind/ctftilt.cpp
    src/programs/ctffind/ctffind_thickness_nodes.cpp
    src/programs/ctffind/ctffind_image_ctf_comparison.cpp
    src/programs/ctffind/ctffind_objective_functions.cpp
)

function(add_ctffind5_variant VARIANT_NAME SRC_ROOT VERSION_TEXT BRANCH_TEXT)
    set(CFG_DIR "${CMAKE_CURRENT_BINARY_DIR}/gen_${VARIANT_NAME}")
    file(MAKE_DIRECTORY "${CFG_DIR}")
    file(WRITE "${CFG_DIR}/cistem_config.h"
"#ifndef CISTEM_CONFIG_H_\n"
"#define CISTEM_CONFIG_H_\n"
"#ifdef __cplusplus\n"
"#include <cstdint>\n"
"#endif\n"
"#define NDEBUG 1\n"
"#define WXWIDGETS_3_DEV 1\n"
"#define wx_is_available 1\n"
"#define GTK_VERSION 3\n"
"#define CISTEM_VERSION_TEXT \"${VERSION_TEXT}\"\n"
"#define CISTEM_CURRENT_BRANCH \"${BRANCH_TEXT}\"\n"
"#define CISTEM_TIME_YYMMDDHHMMSS \"000000000000\"\n"
"#define CISTEM_TIME_READABLE \"standalone-fftw3\"\n"
"#endif\n"
    )

    set(CORE_SRCS)
    foreach(REL_SRC IN LISTS CISTEM_CORE_REL_SOURCES)
        list(APPEND CORE_SRCS "${SRC_ROOT}/${REL_SRC}")
    endforeach()

    set(APP_SRCS)
    foreach(REL_SRC IN LISTS CISTEM_CTFFIND_REL_SOURCES)
        list(APPEND APP_SRCS "${SRC_ROOT}/${REL_SRC}")
    endforeach()

    set(CORE_TARGET "cistem_core_${VARIANT_NAME}")
    set(EXE_TARGET "ctffind5_${VARIANT_NAME}")

    add_library(${CORE_TARGET} STATIC ${CORE_SRCS})
    set_target_properties(${CORE_TARGET} PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS ON
    )
    target_include_directories(${CORE_TARGET} PRIVATE
        "${CFG_DIR}"
        "${SRC_ROOT}/src"
        "${SRC_ROOT}/src/core"
        "${SRC_ROOT}/include"
        "${FFTW3F_INCLUDE_DIR}"
        "${TIFF_INCLUDE_DIRS}"
    )
    target_compile_options(${CORE_TARGET} PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O3 -DNDEBUG -march=native -fprotect-parens -DWXWIDGETS_3_DEV>
        $<$<COMPILE_LANGUAGE:CXX>:${OpenMP_CXX_FLAGS}>
        $<$<COMPILE_LANGUAGE:CXX>:${WX_COMPILE_OPTIONS}>
        $<$<COMPILE_LANGUAGE:C>:-O3 -DNDEBUG -march=native>
    )

    add_executable(${EXE_TARGET} ${APP_SRCS})
    set_target_properties(${EXE_TARGET} PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS ON
    )
    target_include_directories(${EXE_TARGET} PRIVATE
        "${CFG_DIR}"
        "${SRC_ROOT}/src"
        "${SRC_ROOT}/src/core"
        "${SRC_ROOT}/include"
        "${FFTW3F_INCLUDE_DIR}"
        "${TIFF_INCLUDE_DIRS}"
    )
    target_compile_options(${EXE_TARGET} PRIVATE
        -O3 -DNDEBUG -march=native -fprotect-parens -DWXWIDGETS_3_DEV
        ${OpenMP_CXX_FLAGS}
        ${WX_COMPILE_OPTIONS}
    )
    target_link_libraries(${EXE_TARGET} PRIVATE
        ${CORE_TARGET}
        ${WX_LINK_OPTIONS}
        ${FFTW3F_LIBRARY}
        ${TIFF_LIBRARIES}
        ZLIB::ZLIB
        OpenMP::OpenMP_CXX
        ${CMAKE_DL_LIBS}
        Threads::Threads
    )
endfunction()

if(CISTEM_STOCK_SRC)
    add_ctffind5_variant(stock "${CISTEM_STOCK_SRC}" "5.0.2-stock-fftw3" "upstream-455de9a")
endif()

if(CISTEM_NEON_SRC)
    add_ctffind5_variant(neon "${CISTEM_NEON_SRC}" "5.0.2-neon-fftw3" "neon-a")
endif()
