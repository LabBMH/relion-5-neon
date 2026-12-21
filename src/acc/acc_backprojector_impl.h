//#include <signal.h>
//#ifdef _CUDA_ENABLED
//#include <cuda_runtime.h>
//#include "src/acc/cuda/cuda_kernels/cuda_device_utils.cuh"
//#elif _HIP_ENABLED
//#include <hip/hip_runtime.h>
//#include "src/acc/hip/hip_kernels/hip_device_utils.h"
//#endif
//#include "src/acc/settings.h"
//#include "src/acc/acc_backprojector.h"
#include "src/acc/acc_projector.h"
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
#include "src/acc/cuda/cuda_settings.h"
#include "src/acc/cuda/e3_bp8_inner.cuh"
#endif

size_t AccBackprojector::setMdlDim(
#ifdef _SYCL_ENABLED
			deviceStream_t dev,
#endif
			int xdim, int ydim, int zdim,
			int inity, int initz,
			int max_r, XFLOAT paddingFactor)
{
	const int eff_zdim = (zdim < 1) ? 1 : zdim;
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
	bpcompact::BpCompactPlan compact_plan;
	bool want_compact = false;
	if (compactAllowed && bpCompactMode() >= 1)
	{
		compact_plan = bpcompact::buildBpCompactPlan(
				xdim, ydim, eff_zdim, inity, initz, max_r, (double)paddingFactor);
		want_compact = compact_plan.eligible;
	}
	const bool compact_mode_changed = (want_compact != isCompact());
#else
	const bool compact_mode_changed = false;
#endif
	if (xdim != mdlX ||
		ydim != mdlY ||
		eff_zdim != mdlZ ||
		inity != mdlInitY ||
		initz != mdlInitZ ||
		max_r != maxR ||
		paddingFactor != padding_factor ||
		compact_mode_changed)
	{
		clear();

		mdlX = xdim;
		mdlY = ydim;
		mdlZ = eff_zdim;
		mdlXYZ = (size_t)xdim*(size_t)ydim*(size_t)mdlZ;
		mdlInitY = inity;
		mdlInitZ = initz;
		maxR = max_r;
		maxR2 = max_r*max_r;
		padding_factor = paddingFactor;

#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
		if (want_compact)
		{
			const size_t planes_bytes = compact_plan.dev_planes.size() * sizeof(bpcompact::BpCompactPlane);
			if (cudaMalloc((void**)&d_compactPlanes, planes_bytes) == cudaSuccess)
			{
				if (cudaMemcpy(d_compactPlanes, compact_plan.dev_planes.data(), planes_bytes, cudaMemcpyHostToDevice) == cudaSuccess)
				{
					compactXYZ = compact_plan.compact_xyz;
					compactHostPlanes = std::move(compact_plan.host_planes);
				}
				else
				{
					cudaGetLastError();
					cudaFree(d_compactPlanes);
					d_compactPlanes = NULL;
					compactXYZ = 0;
					compactHostPlanes.clear();
				}
			}
			else
			{
				cudaGetLastError();
				d_compactPlanes = NULL;
				compactXYZ = 0;
				compactHostPlanes.clear();
			}
		}
#endif

		const size_t dev_voxels = deviceVoxelCount();

		//Allocate space for model
#ifdef _CUDA_ENABLED
		HANDLE_ERROR(cudaMalloc( (void**) &d_mdlReal,   dev_voxels * sizeof(XFLOAT)));
		HANDLE_ERROR(cudaMalloc( (void**) &d_mdlImag,   dev_voxels * sizeof(XFLOAT)));
		HANDLE_ERROR(cudaMalloc( (void**) &d_mdlWeight, dev_voxels * sizeof(XFLOAT)));
#ifndef ACC_DOUBLE_PRECISION
		{
			int dev = 0;
			if (cudaGetDevice(&dev) != cudaSuccess)
				dev = 0;
			e3inner::computeInnerDims(mdlX, mdlInitY, mdlInitZ, mdlZ, innerNrBproj, dev, innerR, innerRep, innerXYZ, mdlY);
			if (innerR > 0 && innerXYZ > 0)
			{
				const size_t inner_bytes = (size_t)innerRep * innerXYZ * sizeof(float4);
				if (cudaMalloc((void**)&d_inner, inner_bytes) != cudaSuccess)
				{
					cudaGetLastError(); // graceful disable on OOM
					d_inner = NULL;
					innerR = 0;
					innerRep = 1;
					innerXYZ = 0;
				}
			}
		}
#endif
#elif _HIP_ENABLED
		HANDLE_ERROR(hipMalloc( (void**) &d_mdlReal,   mdlXYZ * sizeof(XFLOAT)));
		HANDLE_ERROR(hipMalloc( (void**) &d_mdlImag,   mdlXYZ * sizeof(XFLOAT)));
		HANDLE_ERROR(hipMalloc( (void**) &d_mdlWeight, mdlXYZ * sizeof(XFLOAT)));
#elif _SYCL_ENABLED
		stream = dev;
		d_mdlReal   = (XFLOAT*)(stream->syclMalloc(mdlXYZ * sizeof(XFLOAT), syclMallocType::device, "d_mdlReal"));
		d_mdlImag   = (XFLOAT*)(stream->syclMalloc(mdlXYZ * sizeof(XFLOAT), syclMallocType::device, "d_mdlImag"));
		d_mdlWeight = (XFLOAT*)(stream->syclMalloc(mdlXYZ * sizeof(XFLOAT), syclMallocType::device, "d_mdlWeight"));
#else
		if (posix_memalign((void **)&d_mdlReal,   MEM_ALIGN, mdlXYZ * sizeof(XFLOAT))) CRITICAL(RAMERR);
		if (posix_memalign((void **)&d_mdlImag,   MEM_ALIGN, mdlXYZ * sizeof(XFLOAT))) CRITICAL(RAMERR);
		if (posix_memalign((void **)&d_mdlWeight, MEM_ALIGN, mdlXYZ * sizeof(XFLOAT))) CRITICAL(RAMERR);

        mutexes = new tbb::spin_mutex[mdlZ*mdlY];
#endif

		allocaton_size = dev_voxels * sizeof(XFLOAT) * 3;
	}

	return allocaton_size;
}

void AccBackprojector::initMdl()
{
#if defined DEBUG_CUDA || defined DEBUG_HIP
	if (mdlXYZ == 0)
	{
        printf("Model dimensions must be set with setMdlDim before call to initMdl.");
        CRITICAL(ERR_MDLDIM);
	}
	if (voxelCount != 0)
	{
        printf("DEBUG_ERROR: Duplicated call to model setup");
        CRITICAL(ERR_MDLSET);
	}
#endif

	//Initiate model with zeros
#ifdef _CUDA_ENABLED
	const size_t dev_voxels = deviceVoxelCount();
	DEBUG_HANDLE_ERROR(cudaMemset( d_mdlReal,   0, dev_voxels * sizeof(XFLOAT)));
	DEBUG_HANDLE_ERROR(cudaMemset( d_mdlImag,   0, dev_voxels * sizeof(XFLOAT)));
	DEBUG_HANDLE_ERROR(cudaMemset( d_mdlWeight, 0, dev_voxels * sizeof(XFLOAT)));
#ifndef ACC_DOUBLE_PRECISION
	if (d_inner != NULL && innerXYZ > 0)
		DEBUG_HANDLE_ERROR(cudaMemset(d_inner, 0, (size_t)innerRep * innerXYZ * sizeof(float4)));
#endif
#elif _HIP_ENABLED
	DEBUG_HANDLE_ERROR(hipMemset( d_mdlReal,   0, mdlXYZ * sizeof(XFLOAT)));
	DEBUG_HANDLE_ERROR(hipMemset( d_mdlImag,   0, mdlXYZ * sizeof(XFLOAT)));
	DEBUG_HANDLE_ERROR(hipMemset( d_mdlWeight, 0, mdlXYZ * sizeof(XFLOAT)));
#elif _SYCL_ENABLED
	stream->syclMemset(d_mdlReal, 0, mdlXYZ * sizeof(XFLOAT));
	stream->syclMemset(d_mdlImag, 0, mdlXYZ * sizeof(XFLOAT));
	stream->syclMemset(d_mdlWeight, 0, mdlXYZ * sizeof(XFLOAT));
	stream->waitAll();
#else
	memset(d_mdlReal,     0, mdlXYZ * sizeof(XFLOAT));
	memset(d_mdlImag,     0, mdlXYZ * sizeof(XFLOAT));
	memset(d_mdlWeight,   0, mdlXYZ * sizeof(XFLOAT));
#endif

    voxelCount = mdlXYZ;
}

void AccBackprojector::resetMdl()
{
	if (mdlXYZ == 0 || d_mdlReal == NULL)
		return;
#ifdef _CUDA_ENABLED
	const size_t dev_voxels = deviceVoxelCount();
	DEBUG_HANDLE_ERROR(cudaMemsetAsync(d_mdlReal,   0, dev_voxels * sizeof(XFLOAT), stream));
	DEBUG_HANDLE_ERROR(cudaMemsetAsync(d_mdlImag,   0, dev_voxels * sizeof(XFLOAT), stream));
	DEBUG_HANDLE_ERROR(cudaMemsetAsync(d_mdlWeight, 0, dev_voxels * sizeof(XFLOAT), stream));
#ifndef ACC_DOUBLE_PRECISION
	if (d_inner != NULL && innerXYZ > 0)
		DEBUG_HANDLE_ERROR(cudaMemsetAsync(d_inner, 0, (size_t)innerRep * innerXYZ * sizeof(float4), stream));
#endif
#elif _HIP_ENABLED
	DEBUG_HANDLE_ERROR(hipMemsetAsync(d_mdlReal,   0, mdlXYZ * sizeof(XFLOAT), stream));
	DEBUG_HANDLE_ERROR(hipMemsetAsync(d_mdlImag,   0, mdlXYZ * sizeof(XFLOAT), stream));
	DEBUG_HANDLE_ERROR(hipMemsetAsync(d_mdlWeight, 0, mdlXYZ * sizeof(XFLOAT), stream));
#elif _SYCL_ENABLED
	stream->syclMemset(d_mdlReal, 0, mdlXYZ * sizeof(XFLOAT));
	stream->syclMemset(d_mdlImag, 0, mdlXYZ * sizeof(XFLOAT));
	stream->syclMemset(d_mdlWeight, 0, mdlXYZ * sizeof(XFLOAT));
	stream->waitAll();
#else
	memset(d_mdlReal,   0, mdlXYZ * sizeof(XFLOAT));
	memset(d_mdlImag,   0, mdlXYZ * sizeof(XFLOAT));
	memset(d_mdlWeight, 0, mdlXYZ * sizeof(XFLOAT));
#endif
	voxelCount = mdlXYZ;
}


void AccBackprojector::flushInnerToMdl()
{
#ifdef _CUDA_ENABLED
#ifndef ACC_DOUBLE_PRECISION
	if (d_inner != NULL && innerR > 0 && innerXYZ > 0)
	{
		DEBUG_HANDLE_ERROR(cudaStreamSynchronize(stream));
		DEBUG_HANDLE_ERROR(cudaDeviceSynchronize());
		DEBUG_HANDLE_ERROR(e3inner::launchFlushInnerToMdl(
				d_inner, innerR, innerRep, innerXYZ,
				d_mdlReal, d_mdlImag, d_mdlWeight,
				(size_t)mdlX, (size_t)mdlX * (size_t)mdlY,
				mdlInitY, mdlInitZ, stream, d_compactPlanes));
		DEBUG_HANDLE_ERROR(cudaStreamSynchronize(stream));
	}
#endif
#endif
}

void AccBackprojector::getDeviceMdlData(XFLOAT *r, XFLOAT *i, XFLOAT * w)
{
#ifdef _CUDA_ENABLED
	DEBUG_HANDLE_ERROR(cudaStreamSynchronize(stream)); //Make sure to wait for remaining kernel executions
#ifndef ACC_DOUBLE_PRECISION
	if (d_inner != NULL && innerR > 0 && innerXYZ > 0)
	{
		// Non-atomic bijective flush requires all non-blocking classStreams to have completed BP8 writes
		DEBUG_HANDLE_ERROR(cudaDeviceSynchronize());
		DEBUG_HANDLE_ERROR(e3inner::launchFlushInnerToMdl(
				d_inner, innerR, innerRep, innerXYZ,
				d_mdlReal, d_mdlImag, d_mdlWeight,
				(size_t)mdlX, (size_t)mdlX * (size_t)mdlY,
				mdlInitY, mdlInitZ, stream, d_compactPlanes));
	}
#endif
	const size_t dev_voxels = deviceVoxelCount();
	DEBUG_HANDLE_ERROR(cudaMemcpyAsync( r, d_mdlReal,   dev_voxels * sizeof(XFLOAT), cudaMemcpyDeviceToHost, stream));
	DEBUG_HANDLE_ERROR(cudaMemcpyAsync( i, d_mdlImag,   dev_voxels * sizeof(XFLOAT), cudaMemcpyDeviceToHost, stream));
	DEBUG_HANDLE_ERROR(cudaMemcpyAsync( w, d_mdlWeight, dev_voxels * sizeof(XFLOAT), cudaMemcpyDeviceToHost, stream));

	DEBUG_HANDLE_ERROR(cudaStreamSynchronize(stream)); //Wait for copy
#else
	getMdlData(r, i, w);
#endif
}

void AccBackprojector::getMdlData(XFLOAT *r, XFLOAT *i, XFLOAT * w)
{
#ifdef _CUDA_ENABLED
#ifndef ACC_DOUBLE_PRECISION
	if (isCompact())
	{
		std::vector<XFLOAT> cr(compactXYZ), ci(compactXYZ), cw(compactXYZ);
		getDeviceMdlData(cr.data(), ci.data(), cw.data());
		bpcompact::expandCompactToDense(
				cr.data(), ci.data(), cw.data(),
				r, i, w,
				mdlX, mdlY, mdlZ,
				compactHostPlanes);
		return;
	}
#endif
	getDeviceMdlData(r, i, w);
#elif _HIP_ENABLED
	DEBUG_HANDLE_ERROR(hipStreamSynchronize(stream)); //Make sure to wait for remaining kernel executions

	DEBUG_HANDLE_ERROR(hipMemcpyAsync( r, d_mdlReal,   mdlXYZ * sizeof(XFLOAT), hipMemcpyDeviceToHost, stream));
	DEBUG_HANDLE_ERROR(hipMemcpyAsync( i, d_mdlImag,   mdlXYZ * sizeof(XFLOAT), hipMemcpyDeviceToHost, stream));
	DEBUG_HANDLE_ERROR(hipMemcpyAsync( w, d_mdlWeight, mdlXYZ * sizeof(XFLOAT), hipMemcpyDeviceToHost, stream));

	DEBUG_HANDLE_ERROR(hipStreamSynchronize(stream)); //Wait for copy
#elif _SYCL_ENABLED
	stream->waitAll();
	stream->syclMemcpy(r, d_mdlReal, mdlXYZ * sizeof(XFLOAT));
	stream->syclMemcpy(i, d_mdlImag, mdlXYZ * sizeof(XFLOAT));
	stream->syclMemcpy(w, d_mdlWeight, mdlXYZ * sizeof(XFLOAT));
	stream->waitAll();
#else
	memcpy(r, d_mdlReal,   mdlXYZ * sizeof(XFLOAT));
	memcpy(i, d_mdlImag,   mdlXYZ * sizeof(XFLOAT));
	memcpy(w, d_mdlWeight, mdlXYZ * sizeof(XFLOAT));
#endif
}

void AccBackprojector::getMdlDataPtrs(XFLOAT *& r, XFLOAT *& i, XFLOAT *& w)
{
#ifdef ALTCPU
	r = d_mdlReal;
	i = d_mdlImag;
	w = d_mdlWeight;
#endif
}

void AccBackprojector::clear()
{
	mdlX = 0;
	mdlY = 0;
	mdlZ = 0;
	mdlXYZ = 0;
	mdlInitY = 0;
	mdlInitZ = 0;
	maxR = 0;
	maxR2 = 0;
	padding_factor = 0;
	allocaton_size = 0;
	voxelCount = 0;

	if (d_mdlReal != NULL)
	{
#ifdef _CUDA_ENABLED
		DEBUG_HANDLE_ERROR(cudaFree(d_mdlReal));
		DEBUG_HANDLE_ERROR(cudaFree(d_mdlImag));
		DEBUG_HANDLE_ERROR(cudaFree(d_mdlWeight));
#elif _HIP_ENABLED
		DEBUG_HANDLE_ERROR(hipFree(d_mdlReal));
		DEBUG_HANDLE_ERROR(hipFree(d_mdlImag));
		DEBUG_HANDLE_ERROR(hipFree(d_mdlWeight));
#elif _SYCL_ENABLED
		stream->waitAll();
		stream->syclFree(d_mdlReal);
		stream->syclFree(d_mdlImag);
		stream->syclFree(d_mdlWeight);
#else
		free(d_mdlReal);
		free(d_mdlImag);
		free(d_mdlWeight);
		delete [] mutexes;
		mutexes = NULL;
#endif

		d_mdlReal = d_mdlImag = d_mdlWeight = NULL;
	}
#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
	if (d_inner != NULL)
	{
		DEBUG_HANDLE_ERROR(cudaFree(d_inner));
		d_inner = NULL;
	}
	innerR = 0;
	innerRep = 1;
	innerXYZ = 0;
	if (d_compactPlanes != NULL)
	{
		DEBUG_HANDLE_ERROR(cudaFree(d_compactPlanes));
		d_compactPlanes = NULL;
	}
	compactXYZ = 0;
	compactHostPlanes.clear();
#endif
}

AccBackprojector::~AccBackprojector()
{
	clear();
}
