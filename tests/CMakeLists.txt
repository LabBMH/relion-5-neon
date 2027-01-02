add_executable(tests
		tests.cpp
		ctf.cpp
		cpu_polish_engine.cpp
		neon_env_test.cpp
		tomo_engine.cpp
		multibody_host_mem.cpp
		bp_compact.cpp
		io_cache_hygiene.cpp
		cpu_skip_align.cpp
		warp_pipeline.cpp
		helix_regression.cpp
		cpu_refine_kernels.cpp
		cpu_utils_tomo.cpp
		gpu_coverage_w5.cpp
		v510_wave1a_tests.cpp
		v510_wave1_tests.cpp
		v510_wave2_tests.cpp
		v510_wave3_tests.cpp
		v510_wave4_tests.cpp
		v510_wave5_tests.cpp
		v511_gui_tests.cpp
	)

target_compile_definitions(tests PRIVATE CATCH_CONFIG_NO_POSIX_SIGNALS)

add_dependencies(tests relion_lib)
target_link_libraries(tests relion_lib ${FFTW_LIBRARIES} ${TIFF_LIBRARIES} ${MPI_LIBRARIES} ${CMAKE_DL_LIBS})
if (ALTCPU AND TBB_LIBRARIES)
	target_link_libraries(tests ${TBB_LIBRARIES})
endif()
if (SYCL)
	target_link_libraries(tests relion_sycl_util sycl OpenCL)
endif()

target_include_directories(tests PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/tests ${FFTW_INCLUDES})
if (DEFINED random123_SOURCE_DIR)
	target_include_directories(tests PRIVATE ${random123_SOURCE_DIR}/include)
endif()

# P7-03: Split CPU and GPU Catch2 tests so GPU tests never silently pass on CPU-only hosts.
add_test(NAME relion_tests_cpu COMMAND tests "~[gpu]" -w NoAssertions)
set_tests_properties(relion_tests_cpu PROPERTIES TIMEOUT 300)

add_test(NAME relion_tests_gpu COMMAND tests "[gpu]" -w NoAssertions)
set_tests_properties(relion_tests_gpu PROPERTIES
	TIMEOUT 300
	ENVIRONMENT "RELION_TEST_GPU_SKIP_RC77=1"
	SKIP_RETURN_CODE 77)

if (MPI_FOUND)
	add_executable(relion_mpi_tests mpi_regression_tests.cpp)
	add_dependencies(relion_mpi_tests relion_lib)
	target_link_libraries(relion_mpi_tests relion_lib ${FFTW_LIBRARIES} ${TIFF_LIBRARIES} ${MPI_LIBRARIES} ${CMAKE_DL_LIBS})
	if (ALTCPU AND TBB_LIBRARIES)
		target_link_libraries(relion_mpi_tests ${TBB_LIBRARIES})
	endif()
	if (SYCL)
		target_link_libraries(relion_mpi_tests relion_sycl_util sycl OpenCL)
	endif()
	target_include_directories(relion_mpi_tests PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/tests ${FFTW_INCLUDES})
	if (DEFINED random123_SOURCE_DIR)
		target_include_directories(relion_mpi_tests PRIVATE ${random123_SOURCE_DIR}/include)
	endif()
	if (MPIEXEC_EXECUTABLE)
		add_test(NAME relion_mpi_tests_np2
			COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 $<TARGET_FILE:relion_mpi_tests>)
		set_tests_properties(relion_mpi_tests_np2 PROPERTIES TIMEOUT 60)

		add_test(NAME relion_mpi_tests_np2_bad_shm
			COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 $<TARGET_FILE:relion_mpi_tests> --bad-shm-only)
		set_tests_properties(relion_mpi_tests_np2_bad_shm PROPERTIES
			TIMEOUT 30
			ENVIRONMENT "OMPI_MCA_osc_sm_backing_directory=/nonexistent")
	endif()
endif()

# Wave 3C: High-value CLI end-to-end regression tests (Section 4 top-10)
find_package(Python3 COMPONENTS Interpreter QUIET)
if (Python3_FOUND)
	set(RELION_TEST_BIN_DIR "${CMAKE_BINARY_DIR}/bin")
	set(RELION_CLI_DIR "${CMAKE_CURRENT_SOURCE_DIR}/cli")

	add_test(NAME cli_refine_smoke_cpu
		COMMAND ${Python3_EXECUTABLE} ${RELION_CLI_DIR}/test_refine_smoke_cpu.py ${RELION_TEST_BIN_DIR})
	set_tests_properties(cli_refine_smoke_cpu PROPERTIES TIMEOUT 180)

	add_test(NAME cli_nan_pixel_error
		COMMAND ${Python3_EXECUTABLE} ${RELION_CLI_DIR}/test_nan_pixel_error.py ${RELION_TEST_BIN_DIR})
	set_tests_properties(cli_nan_pixel_error PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)

	add_test(NAME cli_gpu_fallback_hygiene
		COMMAND ${Python3_EXECUTABLE} ${RELION_CLI_DIR}/test_gpu_fallback_hygiene.py ${RELION_TEST_BIN_DIR})
	set_tests_properties(cli_gpu_fallback_hygiene PROPERTIES TIMEOUT 180 SKIP_RETURN_CODE 77)

	add_test(NAME cli_reextract_ctf_angpix
		COMMAND ${Python3_EXECUTABLE} ${RELION_CLI_DIR}/test_reextract_ctf_angpix.py ${RELION_TEST_BIN_DIR})
	set_tests_properties(cli_reextract_ctf_angpix PROPERTIES TIMEOUT 180)

	add_test(NAME cli_stock_bugs_regression
		COMMAND ${Python3_EXECUTABLE} ${RELION_CLI_DIR}/test_stock_bugs_regression.py ${RELION_TEST_BIN_DIR})
	set_tests_properties(cli_stock_bugs_regression PROPERTIES TIMEOUT 120)

	add_test(NAME cli_multibody_sigma_offset
		COMMAND ${Python3_EXECUTABLE} ${RELION_CLI_DIR}/test_multibody_sigma_offset.py ${RELION_TEST_BIN_DIR})
	set_tests_properties(cli_multibody_sigma_offset PROPERTIES TIMEOUT 180 SKIP_RETURN_CODE 77)

	add_test(NAME cli_wave4_perf_parity
		COMMAND ${Python3_EXECUTABLE} ${RELION_CLI_DIR}/test_wave4_perf_parity.py ${RELION_TEST_BIN_DIR})
	set_tests_properties(cli_wave4_perf_parity PROPERTIES TIMEOUT 180 SKIP_RETURN_CODE 77)

	add_test(NAME cli_wave5_perf_parity
		COMMAND ${Python3_EXECUTABLE} ${RELION_CLI_DIR}/test_wave5_perf_parity.py ${RELION_TEST_BIN_DIR})
	set_tests_properties(cli_wave5_perf_parity PROPERTIES TIMEOUT 180 SKIP_RETURN_CODE 77)

	add_test(NAME cli_v511_nonrefine_regressions
		COMMAND ${Python3_EXECUTABLE} ${RELION_CLI_DIR}/test_v511_nonrefine_regressions.py ${RELION_TEST_BIN_DIR})
	set_tests_properties(cli_v511_nonrefine_regressions PROPERTIES TIMEOUT 240 SKIP_RETURN_CODE 77)

	if (CUDA)
		add_test(NAME cli_v511_refine_regressions
			COMMAND ${Python3_EXECUTABLE} ${RELION_CLI_DIR}/test_v511_refine_regressions.py ${RELION_TEST_BIN_DIR})
		set_tests_properties(cli_v511_refine_regressions PROPERTIES TIMEOUT 240 SKIP_RETURN_CODE 77)

		add_test(NAME cli_refine_gpu_vs_cpu
			COMMAND ${Python3_EXECUTABLE} ${RELION_CLI_DIR}/test_refine_gpu_vs_cpu.py ${RELION_TEST_BIN_DIR})
		set_tests_properties(cli_refine_gpu_vs_cpu PROPERTIES TIMEOUT 180 SKIP_RETURN_CODE 77)

		add_test(NAME cli_tomo_skip_align_gpu
			COMMAND ${Python3_EXECUTABLE} ${RELION_CLI_DIR}/test_tomo_skip_align_gpu.py ${RELION_TEST_BIN_DIR})
		set_tests_properties(cli_tomo_skip_align_gpu PROPERTIES TIMEOUT 240 SKIP_RETURN_CODE 77)

		add_test(NAME cli_tomo_firstiter_cc_gpu
			COMMAND ${Python3_EXECUTABLE} ${RELION_CLI_DIR}/test_tomo_firstiter_cc_gpu.py ${RELION_TEST_BIN_DIR})
		set_tests_properties(cli_tomo_firstiter_cc_gpu PROPERTIES TIMEOUT 240 SKIP_RETURN_CODE 77)

		if (UNIX AND NOT APPLE)
			add_library(cuda_fault_shim SHARED ${RELION_CLI_DIR}/cuda_fault_shim.c)
			target_link_libraries(cuda_fault_shim ${CMAKE_DL_LIBS})
			set_target_properties(cuda_fault_shim PROPERTIES PREFIX "lib" OUTPUT_NAME "cuda_fault_shim")

			add_test(NAME cli_gpu_alloc_fault_sweep
				COMMAND ${Python3_EXECUTABLE} ${RELION_CLI_DIR}/test_gpu_alloc_fault_sweep.py
				${RELION_TEST_BIN_DIR} $<TARGET_FILE:cuda_fault_shim>)
			set_tests_properties(cli_gpu_alloc_fault_sweep PROPERTIES TIMEOUT 240 SKIP_RETURN_CODE 77)
		endif()
	endif()

	if (MPI_FOUND AND MPIEXEC_EXECUTABLE)
		add_test(NAME cli_mpi_bad_input
			COMMAND ${Python3_EXECUTABLE} ${RELION_CLI_DIR}/test_mpi_bad_input.py
			${RELION_TEST_BIN_DIR} ${MPIEXEC_EXECUTABLE})
		set_tests_properties(cli_mpi_bad_input PROPERTIES TIMEOUT 180)

		add_test(NAME cli_mpi_rank_invariance
			COMMAND ${Python3_EXECUTABLE} ${RELION_CLI_DIR}/test_mpi_rank_invariance.py
			${RELION_TEST_BIN_DIR} ${MPIEXEC_EXECUTABLE})
		set_tests_properties(cli_mpi_rank_invariance PROPERTIES TIMEOUT 180)
	endif()
endif()
