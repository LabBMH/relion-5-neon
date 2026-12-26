#ifndef ACC_UTILITIES_H_
#define ACC_UTILITIES_H_

#include "src/acc/acc_ptr.h"
#include "src/acc/data_types.h"
#include "src/error.h"
#ifdef _CUDA_ENABLED
#include "src/acc/acc_kernel_impl_select.h"
#include "src/acc/cuda/architecture_policy.h"
#include "src/acc/cuda/cuda_kernels/helper.cuh"
#include "src/acc/cuda/cuda_kernels/i86_shift_table.cuh"
#include "src/acc/cuda/cuda_kernels/wavg.cuh"
#ifndef ACC_DOUBLE_PRECISION
#include "src/acc/cuda/cuda_kernels/d9_sums_z.cuh"
#endif
#include "src/acc/cuda/cuda_kernels/diff2.cuh"
#include "src/acc/cuda/cuda_fft.h"
using deviceStream_t = cudaStream_t;
#elif _HIP_ENABLED
#include "src/acc/hip/hip_kernels/helper.h"
#include "src/acc/hip/hip_kernels/wavg.h"
#include "src/acc/hip/hip_kernels/diff2.h"
#include "src/acc/hip/hip_fft.h"
using deviceStream_t = hipStream_t;
#elif _SYCL_ENABLED
#include <type_traits>
#include "src/acc/sycl/sycl_virtual_dev.h"
#include "src/acc/sycl/sycl_kernels/helper.h"
#include "src/acc/sycl/sycl_kernels/helper_gpu.h"
#include "src/acc/sycl/sycl_kernels/wavg.h"
#include "src/acc/sycl/sycl_kernels/diff2.h"
#include "src/acc/sycl/device_stubs.h"
#else
#include <algorithm>
#include <iterator>
#include "src/acc/cpu/device_stubs.h"
#include "src/acc/cpu/cpu_kernels/helper.h"
#include "src/acc/cpu/cpu_kernels/wavg.h"
#include "src/acc/cpu/cpu_kernels/diff2.h"
#endif
#ifdef USE_IPP
#include <type_traits>
#include "ipp.h"
#endif

void dump_array(char *name, bool *ptr, size_t size);
void dump_array(char *name, int *ptr, size_t size);
void dump_array(char *name, size_t *ptr, size_t size);
void dump_array(char *name, float *ptr, size_t size);
void dump_complex_array(char *name, ACCCOMPLEX *ptr, size_t size);
void dump_complex_array(char *name, Complex *ptr, size_t size);
void dump_double_array(char *name, float *ptr, float *ptr2, size_t size);
void dump_triple_array(char *name, float *ptr, float *ptr2, float *ptr3, size_t size);
void dump_array(char *name, double *ptr, size_t size);
void dump_double_array(char *name, double *ptr, double *ptr2, size_t size);
void dump_triple_array(char *name, double *ptr, double *ptr2, double *ptr3, size_t size);

namespace AccUtilities
{

template <typename T>
static void multiply(int block_size, AccDataTypes::Image<T> &ptr, T value)
{
int BSZ = ( (int) ceilf(( float)ptr.getSize() /(float)block_size));
#ifdef _CUDA_ENABLED
	CudaKernels::cuda_kernel_multi<T><<<BSZ,block_size,0,ptr.getStream()>>>(
		ptr(),
		value,
		ptr.getSize());
#elif _HIP_ENABLED
	hipLaunchKernelGGL(HIP_KERNEL_NAME(HipKernels::hip_kernel_multi<T>), dim3(BSZ), dim3(block_size), 0, ptr.getStream(),
		ptr(),
		value,
		ptr.getSize());
#elif _SYCL_ENABLED
	if (ptr.getAccType() == accSYCL)
		syclGpuKernels::sycl_gpu_kernel_multi<T>(
		ptr.getDevicePtr(),
		value,
		ptr.getSize(),
		ptr.getStream());
	else
		syclKernels::sycl_kernel_multi<T>(
		ptr.getHostPtr(),
		value,
		ptr.getSize());
#else
	CpuKernels::cpu_kernel_multi<T>(
	ptr(),
	value,
	ptr.getSize());
#endif
}

template <typename T>
static void multiply(int MultiBsize, int block_size, deviceStream_t stream, T *array, T value, size_t size)
{
#ifdef _CUDA_ENABLED
	CudaKernels::cuda_kernel_multi<T><<<MultiBsize,block_size,0,stream>>>(
		array,
		value,
		size);
#elif _HIP_ENABLED
	hipLaunchKernelGGL(HIP_KERNEL_NAME(HipKernels::hip_kernel_multi<T>), dim3(MultiBsize), dim3(block_size), 0, stream,
		array,
		value,
		size);
#elif _SYCL_ENABLED
	if (stream != nullptr)
		syclGpuKernels::sycl_gpu_kernel_multi<T>(
		array,
		value,
		size,
		stream);
	else
		syclKernels::sycl_kernel_multi<T>(
		array,
		value,
		size);
#else
	CpuKernels::cpu_kernel_multi<T>(
	array,
	value,
	size);
#endif
}

template <typename T>
static void add(int block_size, deviceStream_t stream, T *array, T value, size_t size)
{
	size_t MultiBsize = ( (size_t) ceilf((float)size/(float)BLOCK_SIZE));
#ifdef _CUDA_ENABLED
	CudaKernels::cuda_kernel_add<T><<<MultiBsize,block_size,0,stream>>>(
		array,
		value,
		size
	);
#elif _HIP_ENABLED
	hipLaunchKernelGGL(HIP_KERNEL_NAME(HipKernels::hip_kernel_add<T>), dim3(MultiBsize), dim3(block_size), 0, stream,
		array,
		value,
		size);
#elif _SYCL_ENABLED
	if (stream != nullptr)
		syclGpuKernels::sycl_gpu_kernel_add<T>(
			array,
			value,
			size,
			stream
		);
	else
		syclKernels::sycl_kernel_add<T>(
			array,
			value,
			size
		);
#else
	CpuKernels::cpu_kernel_add<T>(
		array,
		value,
		size
	);
#endif
}

template <typename T>
static void translate(int block_size,
	AccDataTypes::Image<T> &in,
	AccDataTypes::Image<T> &out,
	int dx,
	int dy,
	int dz=0)
{
	if(in.getAccPtr()==out.getAccPtr())
		CRITICAL(ERRUNSAFEOBJECTREUSE);

#ifdef _CUDA_ENABLED
int BSZ = ( (int) ceilf(( float)in.getxyz() /(float)block_size));
if (in.is3D())
{
	CudaKernels::cuda_kernel_translate3D<T><<<BSZ,block_size,0,in.getStream()>>>(
		in(),
		out(),
		in.getxyz(),
		in.getx(),
		in.gety(),
		in.getz(),
		dx,
		dy,
		dz);
}
else
{
	CudaKernels::cuda_kernel_translate2D<T><<<BSZ,block_size,0,in.getStream()>>>(
		in(),
		out(),
		in.getxyz(),
		in.getx(),
		in.gety(),
		dx,
		dy);
}
#elif _HIP_ENABLED
int BSZ = ( (int) ceilf(( float)in.getxyz() /(float)block_size));
if (in.is3D())
{
	hipLaunchKernelGGL(HIP_KERNEL_NAME(HipKernels::hip_kernel_translate3D<T>), dim3(BSZ), dim3(block_size), 0, in.getStream(),
		in(),
		out(),
		in.getxyz(),
		in.getx(),
		in.gety(),
		in.getz(),
		dx,
		dy,
		dz);
}
else
{
	hipLaunchKernelGGL(HIP_KERNEL_NAME(HipKernels::hip_kernel_translate2D<T>), dim3(BSZ), dim3(block_size), 0, in.getStream(),
		in(),
		out(),
		in.getxyz(),
		in.getx(),
		in.gety(),
		dx,
		dy);
}
#elif _SYCL_ENABLED
if (in.is3D())
{
	if (in.getAccType() == accSYCL && out.getAccType() == accSYCL)
		syclGpuKernels::sycl_gpu_translate3D<T>(
			in.getDevicePtr(),
			out.getDevicePtr(),
			in.getxyz(),
			in.getx(),
			in.gety(),
			in.getz(),
			dx,
			dy,
			dz,
			in.getStream());
	else
		syclKernels::sycl_translate3D<T>(
			in.getHostPtr(),
			out.getHostPtr(),
			in.getxyz(),
			in.getx(),
			in.gety(),
			in.getz(),
			dx,
			dy,
			dz);
}
else
{
	if (in.getAccType() == accSYCL && out.getAccType() == accSYCL)
	    syclGpuKernels::sycl_gpu_translate2D<T>(
			in.getDevicePtr(),
			out.getDevicePtr(),
			in.getxyz(),
			in.getx(),
			in.gety(),
			dx,
			dy,
			in.getStream());
	else
	    syclKernels::sycl_translate2D<T>(
			in.getHostPtr(),
			out.getHostPtr(),
			in.getxyz(),
			in.getx(),
			in.gety(),
			dx,
			dy);
}
#else
if (in.is3D())
{
	CpuKernels::cpu_translate3D<T>(
		in(),
		out(),
		in.getxyz(),
		in.getx(),
		in.gety(),
		in.getz(),
		dx,
		dy,
		dz);
}
else
{
	CpuKernels::cpu_translate2D<T>(
		in(),
		out(),
		in.getxyz(),
		in.getx(),
		in.gety(),
		dx,
		dy);
}
#endif
}

#if defined ALTCPU || defined _SYCL_ENABLED
template <typename T>
static size_t filterGreaterZeroOnHost(T *in, const size_t sz, T *out)
{
	size_t outindex = 0;
	for(size_t i=0; i<sz; i++)
		if(in[i] > (T)0.0)
			out[outindex++] = in[i];

	return outindex;
}

#ifdef USE_IPP
 #ifdef ACC_DOUBLE_PRECISION
static void sortDoubleIPP(double *out, const size_t arr_size)
{
	if (arr_size <= static_cast<size_t>(std::numeric_limits<int>::max()))
	{
		int new_size = static_cast<int>(arr_size);
		int pBufferSize;
		if (ippStsNoErr == ippsSortRadixGetBufferSize(new_size, ipp64f, &pBufferSize))
		{
			Ipp8u *pBuffer = ippsMalloc_8u(pBufferSize);
			IppStatus ret = ippsSortRadixAscend_64f_I(out, new_size, pBuffer);
			ippsFree(pBuffer);
		}
	}
	else
	{
		IppSizeL pBufferSize;
		if (ippStsNoErr == ippsSortRadixGetBufferSize_L(arr_size, ipp64f, &pBufferSize))
		{
			Ipp8u *pBuffer = ippsMalloc_8u_L(pBufferSize);
			IppStatus ret = ippsSortRadixAscend_64f_I_L(out, arr_size, pBuffer);
			ippsFree(pBuffer);
		}
	}
}
 #else
static void sortFloatIPP(float *out, const size_t arr_size)
{
	if (arr_size <= static_cast<size_t>(std::numeric_limits<int>::max()))
	{
		int new_size = static_cast<int>(arr_size);
		int pBufferSize;
		if (ippStsNoErr == ippsSortRadixGetBufferSize(new_size, ipp32f, &pBufferSize))
		{
			Ipp8u *pBuffer = ippsMalloc_8u(pBufferSize);
			IppStatus ret = ippsSortRadixAscend_32f_I(out, new_size, pBuffer);
			ippsFree(pBuffer);
		}
	}
	else
	{
		IppSizeL pBufferSize;
		if (ippStsNoErr == ippsSortRadixGetBufferSize_L(arr_size, ipp32f, &pBufferSize))
		{
			Ipp8u *pBuffer = ippsMalloc_8u_L(pBufferSize);
			IppStatus ret = ippsSortRadixAscend_32f_I_L(out, arr_size, pBuffer);
			ippsFree(pBuffer);
		}
	}
}
 #endif // End of #ifdef ACC_DOUBLE_PRECISION
#endif // End of #ifdef USE_IPP

template <typename T>
static void sortOnHost(T *in, const size_t sz, T *out)
{
	memcpy(out, in, sz * sizeof(T));
 #ifdef USE_IPP
  #ifdef ACC_DOUBLE_PRECISION
	if (std::is_same<T,double>::value && sz > 256)
		sortDoubleIPP(out, sz);
  #else
	if (std::is_same<T,float>::value && sz > 256)
		sortFloatIPP(out, sz);
  #endif
	else
 #endif
		std::sort(out, out+sz);
}

template <typename T>
static void scanOnHost(T *in, const size_t sz, T *out)
{
	T sum = 0.0;
 #if _OPENMP >= 201811  // For OpenMP 5.0 and later
	#pragma omp simd reduction(inscan, +:sum)
 #endif
	for(size_t i=0; i<sz; i++)
	{
		sum += in[i];
 #if _OPENMP >= 201811  // For OpenMP 5.0 and later
		#pragma omp scan inclusive(sum)
 #endif
		out[i] = sum;
	}
}

template< typename T>
void InitComplexValueOnHost(T *data, const XFLOAT value, const size_t sz)
{
	for(size_t i=0; i<sz; i++)
	{
		data[i].x = value;
		data[i].y = value;
	}
}

template< typename T>
void InitValueOnHost(T *data, const T value, const size_t sz)
{
	for (size_t i=0; i < sz; i++)
		data[i] = value;
}
#endif	// End of defined ALTCPU || defined _SYCL_ENABLED


template <typename T>
static T getSumOnDevice(AccPtr<T> &ptr)
{
#if defined DEBUG_CUDA || defined DEBUG_HIP
	if (ptr.getSize() == 0)
		printf("DEBUG_ERROR: getSumOnDevice called with pointer of zero size.\n");
	if (ptr.getDevicePtr() == NULL)
		printf("DEBUG_ERROR: getSumOnDevice called with null device pointer.\n");
#endif
#ifdef _CUDA_ENABLED
	return CudaKernels::getSumOnDevice<T>(ptr);
#elif _HIP_ENABLED
	return HipKernels::getSumOnDevice<T>(ptr);
#elif _SYCL_ENABLED
	if (ptr.getAccType() == accSYCL)
		return syclGpuKernels::getSumOnDevice<T>(ptr.getDevicePtr(), ptr.getSize(), ptr.getStream());
	else
		return syclKernels::getSum<T>(ptr.getHostPtr(), ptr.getSize());
#else
	return CpuKernels::getSum<T>(ptr.getHostPtr(), ptr.getSize());
#endif
}

template <typename T>
static T getMinOnDevice(AccPtr<T> &ptr)
{
#if defined DEBUG_CUDA || defined DEBUG_HIP
	if (ptr.getSize() == 0)
		printf("DEBUG_ERROR: getMinOnDevice called with pointer of zero size.\n");
	if (ptr.getDevicePtr() == NULL)
		printf("DEBUG_ERROR: getMinOnDevice called with null device pointer.\n");
#endif
#ifdef _CUDA_ENABLED
	return CudaKernels::getMinOnDevice<T>(ptr);
#elif _HIP_ENABLED
	return HipKernels::getMinOnDevice<T>(ptr);
#elif _SYCL_ENABLED
	if (ptr.getAccType() == accSYCL)
		return syclGpuKernels::getMinOnDevice<T>(ptr.getDevicePtr(), ptr.getSize(), ptr.getStream());
	else
		return syclKernels::getMin<T>(ptr.getHostPtr(), ptr.getSize());
#else
	return CpuKernels::getMin<T>(ptr.getHostPtr(), ptr.getSize());
#endif
}

template <typename T>
static T getMaxOnDevice(AccPtr<T> &ptr)
{
#if defined DEBUG_CUDA || defined DEBUG_HIP
	if (ptr.getSize() == 0)
		printf("DEBUG_ERROR: getMaxOnDevice called with pointer of zero size.\n");
	if (ptr.getDevicePtr() == NULL)
		printf("DEBUG_ERROR: getMaxOnDevice called with null device pointer.\n");
#endif
#ifdef _CUDA_ENABLED
	return CudaKernels::getMaxOnDevice<T>(ptr);
#elif _HIP_ENABLED
	return HipKernels::getMaxOnDevice<T>(ptr);
#elif _SYCL_ENABLED
	if (ptr.getAccType() == accSYCL)
		return syclGpuKernels::getMaxOnDevice<T>(ptr.getDevicePtr(), ptr.getSize(), ptr.getStream());
	else
		return syclKernels::getMax<T>(ptr.getHostPtr(), ptr.getSize());
#else
	return CpuKernels::getMax<T>(ptr.getHostPtr(), ptr.getSize());
#endif
}

template <typename T>
static std::pair<size_t, T> getArgMinOnDevice(AccPtr<T> &ptr)
{
#if defined DEBUG_CUDA || defined DEBUG_HIP
	if (ptr.getSize() == 0)
		printf("DEBUG_ERROR: getArgMinOnDevice called with pointer of zero size.\n");
	if (ptr.getDevicePtr() == NULL)
		printf("DEBUG_ERROR: getArgMinOnDevice called with null device pointer.\n");
#endif
#ifdef _CUDA_ENABLED
	return CudaKernels::getArgMinOnDevice<T>(ptr);
#elif _HIP_ENABLED
	return HipKernels::getArgMinOnDevice<T>(ptr);
#elif _SYCL_ENABLED
	if (ptr.getAccType() == accSYCL)
		return syclGpuKernels::getArgMinOnDevice<T>(ptr.getDevicePtr(), ptr.getSize(), ptr.getStream());
	else
		return syclKernels::getArgMin<T>(ptr.getHostPtr(), ptr.getSize());
#else
	return CpuKernels::getArgMin<T>(ptr.getHostPtr(), ptr.getSize());
#endif
}

template <typename T>
static std::pair<size_t, T> getArgMaxOnDevice(AccPtr<T> &ptr)
{
#if defined DEBUG_CUDA || defined DEBUG_HIP
	if (ptr.getSize() == 0)
		printf("DEBUG_ERROR: getArgMaxOnDevice called with pointer of zero size.\n");
	if (ptr.getDevicePtr() == NULL)
		printf("DEBUG_ERROR: getArgMaxOnDevice called with null device pointer.\n");
#endif
#ifdef _CUDA_ENABLED
	return CudaKernels::getArgMaxOnDevice<T>(ptr);
#elif _HIP_ENABLED
	return HipKernels::getArgMaxOnDevice<T>(ptr);
#elif _SYCL_ENABLED
	if (ptr.getAccType() == accSYCL)
		return syclGpuKernels::getArgMaxOnDevice<T>(ptr.getDevicePtr(), ptr.getSize(), ptr.getStream());
	else
		return syclKernels::getArgMax<T>(ptr.getHostPtr(), ptr.getSize());
#else
	return CpuKernels::getArgMax<T>(ptr.getHostPtr(), ptr.getSize());
#endif
}

template <typename T>
static int filterGreaterZeroOnDevice(AccPtr<T> &in, AccPtr<T> &out)
{
#ifdef _CUDA_ENABLED
	CudaKernels::MoreThanCubOpt<T> moreThanOpt(0.);
	return CudaKernels::filterOnDevice(in, out, moreThanOpt);
#elif _HIP_ENABLED
	HipKernels::MoreThanCubOpt<T> moreThanOpt(0.);
	return HipKernels::filterOnDevice(in, out, moreThanOpt);
#elif _SYCL_ENABLED
	if (in.getAccType() == accSYCL)
		return syclGpuKernels::filterGreaterZeroOnDevice<T>(in.getDevicePtr(), in.getSize(), out.getDevicePtr(), in.getStream());
	else
		return filterGreaterZeroOnHost<T>(in.getHostPtr(), in.getSize(), out.getHostPtr());
#else
	return filterGreaterZeroOnHost<T>(in.getHostPtr(), in.getSize(), out.getHostPtr());
#endif
}

template <typename T>
static void sortOnDevice(AccPtr<T> &in, AccPtr<T> &out)
{
#ifdef _CUDA_ENABLED
	CudaKernels::sortOnDevice(in, out);
#elif _HIP_ENABLED
	HipKernels::sortOnDevice(in, out);
#elif _SYCL_ENABLED
	if (in.getAccType() == accSYCL)
		syclGpuKernels::sortOnDevice<T>(in.getDevicePtr(), in.getSize(), out.getDevicePtr(), in.getStream());
	else
		sortOnHost<T>(in.getHostPtr(), in.getSize(), out.getHostPtr());
#else
	sortOnHost<T>(in.getHostPtr(), in.getSize(), out.getHostPtr());
#endif
}

template <typename T>
static void scanOnDevice(AccPtr<T> &in, AccPtr<T> &out)
{
#ifdef _CUDA_ENABLED
	CudaKernels::scanOnDevice(in, out);
#elif _HIP_ENABLED
	HipKernels::scanOnDevice(in, out);
#elif _SYCL_ENABLED
	if (in.getAccType() == accSYCL)
		syclGpuKernels::scanOnDevice<T>(in.getDevicePtr(), in.getSize(), out.getDevicePtr(), in.getStream());
	else
		scanOnHost<T>(in.getHostPtr(), in.getSize(), out.getHostPtr());
#else
	scanOnHost<T>(in.getHostPtr(), in.getSize(), out.getHostPtr());
#endif
}

static void TranslateAndNormCorrect(MultidimArray<RFLOAT > &img_in,
		AccPtr<XFLOAT> &img_out,
		XFLOAT normcorr,
		RFLOAT xOff,
		RFLOAT yOff,
		RFLOAT zOff,
		bool DATA3D);

static void softMaskBackgroundValue(
		int inblock_dim,
		int inblock_size,
		XFLOAT *vol,
		Image<RFLOAT> &img,
		XFLOAT   radius,
		XFLOAT   radius_p,
		XFLOAT   cosine_width,
		XFLOAT  *g_sum,
		XFLOAT  *g_sum_bg);


static void cosineFilter(
		int inblock_dim,
		int inblock_size,
		XFLOAT *vol,
		long int vol_size,
		long int xdim,
		long int ydim,
		long int zdim,
		long int xinit,
		long int yinit,
		long int zinit,
		bool do_Mnoise,
		XFLOAT radius,
		XFLOAT radius_p,
		XFLOAT cosine_width,
		XFLOAT sum_bg_total);

template<bool DATA3D>
void powerClass(int		in_gridSize,
				int			in_blocksize,
				ACCCOMPLEX  *g_image,
				XFLOAT      *g_spectrum,
				size_t       image_size,
				size_t       spectrum_size,
				int          xdim,
				int          ydim,
				int          zdim,
				int          res_limit,
				XFLOAT      *g_highres_Xi2,
				deviceStream_t stream)
{
#ifdef _CUDA_ENABLED
dim3 grid_size(in_gridSize);
	cuda_kernel_powerClass<DATA3D><<<grid_size,in_blocksize,0,stream>>>(g_image,
		g_spectrum,
		image_size,
		spectrum_size,
		xdim,
		ydim,
		zdim,
		res_limit,
		g_highres_Xi2);
#elif _HIP_ENABLED
dim3 grid_size(in_gridSize);
	hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_powerClass<DATA3D>), dim3(grid_size), dim3(in_blocksize), 0, stream, g_image,
		g_spectrum,
		image_size,
		spectrum_size,
		xdim,
		ydim,
		zdim,
		res_limit,
		g_highres_Xi2);
#elif _SYCL_ENABLED
	syclKernels::powerClass<DATA3D>(in_gridSize,
		g_image,
		g_spectrum,
		image_size,
		spectrum_size,
		xdim,
		ydim,
		zdim,
		res_limit,
		g_highres_Xi2);
#else
	CpuKernels::powerClass<DATA3D>(in_gridSize,
		g_image,
		g_spectrum,
		image_size,
		spectrum_size,
		xdim,
		ydim,
		zdim,
		res_limit,
		g_highres_Xi2);
#endif
}


template<bool invert>
void acc_make_eulers_2D(int grid_size, int block_size,
		deviceStream_t stream,
		XFLOAT *alphas,
		XFLOAT *eulers,
		unsigned long orientation_num)
{
#ifdef _CUDA_ENABLED
	cuda_kernel_make_eulers_2D<invert><<<grid_size,block_size,0,stream>>>(
		alphas,
		eulers,
		orientation_num);
#elif _HIP_ENABLED
	hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_make_eulers_2D<invert>), dim3(grid_size), dim3(block_size), 0, stream,
		alphas,
		eulers,
		orientation_num);
#elif _SYCL_ENABLED
	syclKernels::sycl_kernel_make_eulers_2D<invert>(grid_size, block_size,
		alphas, eulers, orientation_num);
#else
	CpuKernels::cpu_kernel_make_eulers_2D<invert>(grid_size, block_size,
		alphas, eulers, orientation_num);
#endif
}


template<bool invert,bool doL,bool doR>
void acc_make_eulers_3D(int grid_size, int block_size,
		deviceStream_t stream,
		XFLOAT *alphas,
		XFLOAT *betas,
		XFLOAT *gammas,
		XFLOAT *eulers,
		unsigned long orientation_num,
		XFLOAT *L,
		XFLOAT *R)
{
#ifdef _CUDA_ENABLED
cuda_kernel_make_eulers_3D<invert,doL,doR><<<grid_size,block_size,0,stream>>>(
		alphas,
		betas,
		gammas,
		eulers,
		orientation_num,
		L,
		R);
#elif _HIP_ENABLED
	hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_make_eulers_3D<invert,doL,doR>), dim3(grid_size), dim3(block_size), 0, stream,
		alphas,
		betas,
		gammas,
		eulers,
		orientation_num,
		L,
		R);
#elif _SYCL_ENABLED
	syclKernels::sycl_kernel_make_eulers_3D<invert,doL,doR>(grid_size, block_size,
		alphas,
		betas,
		gammas,
		eulers,
		orientation_num,
		L,
		R);
#else
	CpuKernels::cpu_kernel_make_eulers_3D<invert,doL,doR>(grid_size, block_size,
		alphas,
		betas,
		gammas,
		eulers,
		orientation_num,
		L,
		R);
#endif
}

#if defined _CUDA_ENABLED || defined _HIP_ENABLED
	#define INIT_VALUE_BLOCK_SIZE 512
#endif

template< typename T>
void InitComplexValue(AccPtr<T> &data, XFLOAT value)
{
	if (data.getSize() == 0)
		return;
#ifdef _CUDA_ENABLED
    int grid_size = ceil((float)(data.getSize())/(float)INIT_VALUE_BLOCK_SIZE);
	cuda_kernel_init_complex_value<T><<< grid_size, INIT_VALUE_BLOCK_SIZE, 0, data.getStream() >>>(
			~data,
			value,
			data.getSize(), INIT_VALUE_BLOCK_SIZE);
#elif _HIP_ENABLED
    int grid_size = ceil((float)(data.getSize())/(float)INIT_VALUE_BLOCK_SIZE);
	hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_init_complex_value<T>), dim3(grid_size), dim3(INIT_VALUE_BLOCK_SIZE), 0, data.getStream() ,
			~data,
			value,
			data.getSize(), INIT_VALUE_BLOCK_SIZE);
#elif _SYCL_ENABLED
	if (data.getAccType() == accSYCL)
		syclGpuKernels::InitValue<XFLOAT>(&((~data)[0].x), value, 2*data.getSize(), data.getStream());
	else
		InitComplexValueOnHost<T>(data.getHostPtr(), value, data.getSize());
#else
	InitComplexValueOnHost<T>(data.getHostPtr(), value, data.getSize());
#endif
}

template< typename T>
void InitValue(AccPtr<T> &data, T value)
{
	if (data.getSize() == 0)
		return;
#ifdef _CUDA_ENABLED
    int grid_size = ceil((float)data.getSize()/(float)INIT_VALUE_BLOCK_SIZE);
	cuda_kernel_init_value<T><<< grid_size, INIT_VALUE_BLOCK_SIZE, 0, data.getStream() >>>(
			~data,
			value,
			data.getSize(),
			INIT_VALUE_BLOCK_SIZE);
	LAUNCH_HANDLE_ERROR(cudaGetLastError());
#elif _HIP_ENABLED
    int grid_size = ceil((float)data.getSize()/(float)INIT_VALUE_BLOCK_SIZE);
	hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_init_value<T>), dim3(grid_size), dim3(INIT_VALUE_BLOCK_SIZE), 0, data.getStream() ,
			~data,
			value,
			data.getSize(),
			INIT_VALUE_BLOCK_SIZE);
	LAUNCH_HANDLE_ERROR(hipGetLastError());
#elif _SYCL_ENABLED
	if (data.getAccType() == accSYCL)
		syclGpuKernels::InitValue<T>(data.getDevicePtr(), value, data.getSize(), data.getStream());
	else
		InitValueOnHost<T>(data.getHostPtr(), value, data.getSize());
#else
	InitValueOnHost<T>(data.getHostPtr(), value, data.getSize());
#endif
}

template< typename T>
void InitValue(AccPtr<T> &data, T value, size_t Size)
{
	if (Size == 0)
		return;
#ifdef _CUDA_ENABLED
    int grid_size = ceil((float)Size/(float)INIT_VALUE_BLOCK_SIZE);
	cuda_kernel_init_value<T><<< grid_size, INIT_VALUE_BLOCK_SIZE, 0, data.getStream() >>>(
			~data,
			value,
			Size,
			INIT_VALUE_BLOCK_SIZE);
#elif _HIP_ENABLED
    int grid_size = ceil((float)Size/(float)INIT_VALUE_BLOCK_SIZE);
	hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_init_value<T>), dim3(grid_size), dim3(INIT_VALUE_BLOCK_SIZE), 0, data.getStream() ,
			~data,
			value,
			Size,
			INIT_VALUE_BLOCK_SIZE);
#elif _SYCL_ENABLED
	if (data.getAccType() == accSYCL)
		syclGpuKernels::InitValue<T>(data.getDevicePtr(), value, Size, data.getStream());
	else
		InitValueOnHost<T>(data.getHostPtr(), value, Size);
#else
	InitValueOnHost<T>(data.getHostPtr(), value, Size);
#endif
}

void initOrientations(AccPtr<RFLOAT> &pdfs, AccPtr<XFLOAT> &pdf_orientation, AccPtr<XFLOAT> &pdf_orientation_zeros);

void centerFFT_2D(int grid_size, int batch_size, int block_size,
				deviceStream_t stream,
				XFLOAT *img_in,
				size_t image_size,
				int xdim,
				int ydim,
				int xshift,
				int yshift);


void centerFFT_2D(int grid_size, int batch_size, int block_size,
				XFLOAT *img_in,
				size_t image_size,
				int xdim,
				int ydim,
				int xshift,
				int yshift);

void centerFFT_3D(int grid_size, int batch_size, int block_size,
				deviceStream_t stream,
				XFLOAT *img_in,
				size_t image_size,
				int xdim,
				int ydim,
				int zdim,
				int xshift,
				int yshift,
				int zshift);

template<bool do_highpass>
void frequencyPass(int grid_size, int block_size,
				deviceStream_t stream,
				ACCCOMPLEX *A,
				long int ori_size,
				size_t Xdim,
				size_t Ydim,
				size_t Zdim,
				XFLOAT edge_low,
				XFLOAT edge_width,
				XFLOAT edge_high,
				XFLOAT angpix,
				size_t image_size)
{
#ifdef _CUDA_ENABLED
	dim3 blocks(grid_size);
	cuda_kernel_frequencyPass<do_highpass><<<blocks,block_size, 0, stream>>>(
			A,
			ori_size,
			Xdim,
			Ydim,
			Zdim,
			edge_low,
			edge_width,
			edge_high,
			angpix,
			image_size);
#elif _HIP_ENABLED
	dim3 blocks(grid_size);
	hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_frequencyPass<do_highpass>), dim3(blocks), dim3(block_size), 0, stream,
			A,
			ori_size,
			Xdim,
			Ydim,
			Zdim,
			edge_low,
			edge_width,
			edge_high,
			angpix,
			image_size);
#elif _SYCL_ENABLED
	syclKernels::kernel_frequencyPass<do_highpass>(grid_size, block_size,
			A,
			ori_size,
			Xdim,
			Ydim,
			Zdim,
			edge_low,
			edge_width,
			edge_high,
			angpix,
			image_size);
#else
	CpuKernels::kernel_frequencyPass<do_highpass>(grid_size, block_size,
			A,
			ori_size,
			Xdim,
			Ydim,
			Zdim,
			edge_low,
			edge_width,
			edge_high,
			angpix,
			image_size);
#endif
}

template<bool REFCTF, bool REF3D, bool DATA3D, int block_sz>
void kernel_wavg(
		XFLOAT *g_eulers,
		AccProjectorKernel &projector,
		unsigned long image_size,
		unsigned long orientation_num,
		XFLOAT *g_img_real,
		XFLOAT *g_img_imag,
		XFLOAT *g_trans_x,
		XFLOAT *g_trans_y,
		XFLOAT *g_trans_z,
		XFLOAT* g_weights,
		XFLOAT* g_ctfs,
		XFLOAT *g_wdiff2s_parts,
		XFLOAT *g_wdiff2s_AA,
		XFLOAT *g_wdiff2s_XA,
		unsigned long translation_num,
		XFLOAT weight_norm,
		XFLOAT significant_weight,
		XFLOAT part_scale,
		deviceStream_t stream,
		const unsigned *act = nullptr,
		unsigned n_act = 0)
{
#ifdef _CUDA_ENABLED
#ifndef ACC_DOUBLE_PRECISION
	// Wave 14C (D9): Separable Z-phase factorization for wide 2D Cartesian translations (3D ref / 2D data)
	if (REF3D && !DATA3D && !accUseOrigWavgKernel() && orientation_num > 0)
	{
		const d9z::Ctx &zc = d9z::ctx();
		if (zc.active && zc.dev.T == translation_num &&
			projector.imgX == zc.dev.imgX && projector.imgY == zc.dev.imgY && projector.maxR == zc.dev.maxR)
		{
			if (act != nullptr && (n_act == 0 || n_act >= image_size))
				act = nullptr;
			const unsigned n_slots = act ? n_act : (unsigned)image_size;
			const unsigned npxb = (n_slots + d9z::kBlockThreads - 1) / d9z::kBlockThreads;
			const bool do_scale = (g_wdiff2s_AA != nullptr && g_wdiff2s_XA != nullptr);
			const unsigned ny = do_scale
				? d9z::chooseNyWavg<REFCTF, true>(npxb, orientation_num)
				: d9z::chooseNyWavg<REFCTF, false>(npxb, orientation_num);
			const dim3 zgrid(npxb, ny);
			if (d9z::mode() == 2)
			{
				// Self-check mode: run D9 and stock kernels into isolated temp buffers (race-free for K > 1), then run D9 into real outputs
				XFLOAT *tmp_p = nullptr, *tmp_aa = nullptr, *tmp_xa = nullptr;
				XFLOAT *ref_p = nullptr, *ref_aa = nullptr, *ref_xa = nullptr;
				const size_t nbytes = (size_t)image_size * sizeof(XFLOAT);
				const bool alloc_ok =
					(cudaMalloc(&tmp_p, nbytes) == cudaSuccess) &&
					(cudaMalloc(&ref_p, nbytes) == cudaSuccess) &&
					(!do_scale || (cudaMalloc(&tmp_aa, nbytes) == cudaSuccess && cudaMalloc(&tmp_xa, nbytes) == cudaSuccess &&
					               cudaMalloc(&ref_aa, nbytes) == cudaSuccess && cudaMalloc(&ref_xa, nbytes) == cudaSuccess));
				if (alloc_ok)
				{
					cudaMemsetAsync(tmp_p, 0, nbytes, stream);
					cudaMemsetAsync(ref_p, 0, nbytes, stream);
					if (do_scale)
					{
						cudaMemsetAsync(tmp_aa, 0, nbytes, stream);
						cudaMemsetAsync(tmp_xa, 0, nbytes, stream);
						cudaMemsetAsync(ref_aa, 0, nbytes, stream);
						cudaMemsetAsync(ref_xa, 0, nbytes, stream);
					}
					if (do_scale)
						d9z::cuda_kernel_wavg_ref3D_z<REFCTF, true><<<zgrid, d9z::kBlockThreads, 0, stream>>>(
							g_eulers, projector, (unsigned)image_size, orientation_num,
							g_img_real, g_img_imag, g_weights, g_ctfs,
							tmp_p, tmp_aa, tmp_xa, weight_norm, significant_weight, part_scale,
							zc.dev, act, n_slots);
					else
						d9z::cuda_kernel_wavg_ref3D_z<REFCTF, false><<<zgrid, d9z::kBlockThreads, 0, stream>>>(
							g_eulers, projector, (unsigned)image_size, orientation_num,
							g_img_real, g_img_imag, g_weights, g_ctfs,
							tmp_p, nullptr, nullptr, weight_norm, significant_weight, part_scale,
							zc.dev, act, n_slots);

					dim3 ref_grid((n_slots + WAVG_TILED_BLOCK_SIZE - 1) / WAVG_TILED_BLOCK_SIZE, (unsigned)orientation_num);
					if (orientation_num <= ACC_TILED_MAX_ORIENTATIONS && translation_num <= ACC_TILED_MAX_TRANSLATIONS)
						cuda_kernel_wavg_tiled<REFCTF,REF3D,WAVG_TILED_BLOCK_SIZE><<<ref_grid,WAVG_TILED_BLOCK_SIZE,3*translation_num*sizeof(XFLOAT),stream>>>(
							g_eulers, projector, (unsigned)image_size, g_img_real, g_img_imag, g_trans_x, g_trans_y, g_weights, g_ctfs,
							ref_p, ref_aa, ref_xa, translation_num, weight_norm, significant_weight, part_scale,
							nullptr, nullptr, act, n_slots);
					else
						cuda_kernel_wavg<REFCTF,REF3D,DATA3D,block_sz><<<(unsigned)orientation_num,block_sz,0,stream>>>(
							g_eulers, projector, image_size, orientation_num, g_img_real, g_img_imag,
							g_trans_x, g_trans_y, g_trans_z, g_weights, g_ctfs,
							ref_p, ref_aa, ref_xa, translation_num, weight_norm, significant_weight, part_scale);

					std::vector<XFLOAT> got_p(image_size, 0), exp_p(image_size, 0);
					std::vector<XFLOAT> got_aa, exp_aa, got_xa, exp_xa;
					cudaMemcpyAsync(got_p.data(), tmp_p, nbytes, cudaMemcpyDeviceToHost, stream);
					cudaMemcpyAsync(exp_p.data(), ref_p, nbytes, cudaMemcpyDeviceToHost, stream);
					if (do_scale)
					{
						got_aa.resize(image_size, 0); exp_aa.resize(image_size, 0);
						got_xa.resize(image_size, 0); exp_xa.resize(image_size, 0);
						cudaMemcpyAsync(got_aa.data(), tmp_aa, nbytes, cudaMemcpyDeviceToHost, stream);
						cudaMemcpyAsync(exp_aa.data(), ref_aa, nbytes, cudaMemcpyDeviceToHost, stream);
						cudaMemcpyAsync(got_xa.data(), tmp_xa, nbytes, cudaMemcpyDeviceToHost, stream);
						cudaMemcpyAsync(exp_xa.data(), ref_xa, nbytes, cudaMemcpyDeviceToHost, stream);
					}
					cudaStreamSynchronize(stream);

					auto checkVec = [&](const std::vector<XFLOAT> &g, const std::vector<XFLOAT> &e, const char *tag) {
						double err2 = 0.0, ref2 = 0.0;
						for (unsigned long k = 0; k < image_size; k++)
						{
							const double rv = (double)e[k];
							const double dv = (double)g[k] - rv;
							err2 += dv * dv;
							ref2 += rv * rv;
						}
						if (ref2 > 1e-12 && std::sqrt(err2 / ref2) > 5e-4)
							REPORT_ERROR(std::string("RELION_D9_SUMS_Z=2 wavg self-check mismatch on ") + tag);
					};
					checkVec(got_p, exp_p, "wdiff2s_parts");
					if (do_scale)
					{
						checkVec(got_aa, exp_aa, "wdiff2s_AA");
						checkVec(got_xa, exp_xa, "wdiff2s_XA");
					}

					// Now apply D9 kernel to the real output buffers
					if (do_scale)
						d9z::cuda_kernel_wavg_ref3D_z<REFCTF, true><<<zgrid, d9z::kBlockThreads, 0, stream>>>(
							g_eulers, projector, (unsigned)image_size, orientation_num,
							g_img_real, g_img_imag, g_weights, g_ctfs,
							g_wdiff2s_parts, g_wdiff2s_AA, g_wdiff2s_XA, weight_norm, significant_weight, part_scale,
							zc.dev, act, n_slots);
					else
						d9z::cuda_kernel_wavg_ref3D_z<REFCTF, false><<<zgrid, d9z::kBlockThreads, 0, stream>>>(
							g_eulers, projector, (unsigned)image_size, orientation_num,
							g_img_real, g_img_imag, g_weights, g_ctfs,
							g_wdiff2s_parts, nullptr, nullptr, weight_norm, significant_weight, part_scale,
							zc.dev, act, n_slots);
				}
				else
				{
					cudaGetLastError();
				}
				if (tmp_p) cudaFree(tmp_p);
				if (tmp_aa) cudaFree(tmp_aa);
				if (tmp_xa) cudaFree(tmp_xa);
				if (ref_p) cudaFree(ref_p);
				if (ref_aa) cudaFree(ref_aa);
				if (ref_xa) cudaFree(ref_xa);
				if (alloc_ok)
					return;
			}
			else
			{
				if (do_scale)
					d9z::cuda_kernel_wavg_ref3D_z<REFCTF, true><<<zgrid, d9z::kBlockThreads, 0, stream>>>(
						g_eulers, projector, (unsigned)image_size, orientation_num,
						g_img_real, g_img_imag, g_weights, g_ctfs,
						g_wdiff2s_parts, g_wdiff2s_AA, g_wdiff2s_XA, weight_norm, significant_weight, part_scale,
						zc.dev, act, n_slots);
				else
					d9z::cuda_kernel_wavg_ref3D_z<REFCTF, false><<<zgrid, d9z::kBlockThreads, 0, stream>>>(
						g_eulers, projector, (unsigned)image_size, orientation_num,
						g_img_real, g_img_imag, g_weights, g_ctfs,
						g_wdiff2s_parts, nullptr, nullptr, weight_norm, significant_weight, part_scale,
						zc.dev, act, n_slots);
				return;
			}
		}
	}
	if (!DATA3D && !accUseOrigWavgKernel() &&
		orientation_num <= ACC_TILED_MAX_ORIENTATIONS && translation_num <= ACC_TILED_MAX_TRANSLATIONS)
	{
		if (orientation_num == 0)
			return;
		if (act != nullptr && (n_act == 0 || n_act >= image_size))
			act = nullptr;
		const unsigned n_slots = act ? n_act : (unsigned)image_size;
		dim3 grid((n_slots + WAVG_TILED_BLOCK_SIZE - 1) / WAVG_TILED_BLOCK_SIZE, (unsigned)orientation_num);
		const i86tab::Ctx &tc = i86tab::ctx();
		if (tc.wavg != nullptr && i86tab::wavgTabFits(translation_num) && tc.T == translation_num &&
			tc.np == image_size && tc.src_wavg == g_img_real && tc.trans_x == g_trans_x &&
			projector.imgX == tc.wavg_imgX && projector.imgY == tc.wavg_imgY && projector.maxR == tc.wavg_maxR)
		{
			const bool tabchk = (tc.chk != nullptr);
			const int wg = (orientation_num > 1) ? i86wg::fitGroup(i86wg::groupSize(), translation_num, tabchk) : 1;
			if (wg > 1)
			{
				const dim3 ggrid(grid.x, (unsigned)((orientation_num + (unsigned long)wg - 1) / (unsigned long)wg));
				const size_t gsm = i86wg::smemBytes(wg, translation_num, tabchk);
#define I86WG_LAUNCH(WGV, TABV, CHK) \
				cuda_kernel_wavg_tiled_grp<REFCTF,REF3D,WAVG_TILED_BLOCK_SIZE,WGV,TABV><<<ggrid,WAVG_TILED_BLOCK_SIZE,gsm,stream>>>( \
					g_eulers, projector, (unsigned)image_size, g_img_real, g_img_imag, g_trans_x, g_trans_y, g_weights, g_ctfs, \
					g_wdiff2s_parts, g_wdiff2s_AA, g_wdiff2s_XA, translation_num, orientation_num, weight_norm, \
					significant_weight, part_scale, tc.wavg, CHK, act, n_slots)
				if (tabchk)
				{
					if (wg == 8)      I86WG_LAUNCH(8, 2, tc.chk);
					else if (wg == 4) I86WG_LAUNCH(4, 2, tc.chk);
					else              I86WG_LAUNCH(2, 2, tc.chk);
				}
				else
				{
					if (wg == 8)      I86WG_LAUNCH(8, 1, nullptr);
					else if (wg == 4) I86WG_LAUNCH(4, 1, nullptr);
					else              I86WG_LAUNCH(2, 1, nullptr);
				}
#undef I86WG_LAUNCH
				return;
			}
			if (tabchk)
				cuda_kernel_wavg_tiled<REFCTF,REF3D,WAVG_TILED_BLOCK_SIZE,2><<<grid,WAVG_TILED_BLOCK_SIZE,4*translation_num*sizeof(XFLOAT),stream>>>(
					g_eulers, projector, (unsigned)image_size, g_img_real, g_img_imag, g_trans_x, g_trans_y, g_weights, g_ctfs,
					g_wdiff2s_parts, g_wdiff2s_AA, g_wdiff2s_XA, translation_num, weight_norm, significant_weight, part_scale,
					tc.wavg, tc.chk, act, n_slots);
			else
				cuda_kernel_wavg_tiled<REFCTF,REF3D,WAVG_TILED_BLOCK_SIZE,1><<<grid,WAVG_TILED_BLOCK_SIZE,4*translation_num*sizeof(XFLOAT),stream>>>(
					g_eulers, projector, (unsigned)image_size, g_img_real, g_img_imag, g_trans_x, g_trans_y, g_weights, g_ctfs,
					g_wdiff2s_parts, g_wdiff2s_AA, g_wdiff2s_XA, translation_num, weight_norm, significant_weight, part_scale,
					tc.wavg, nullptr, act, n_slots);
			return;
		}
		cuda_kernel_wavg_tiled<REFCTF,REF3D,WAVG_TILED_BLOCK_SIZE><<<grid,WAVG_TILED_BLOCK_SIZE,3*translation_num*sizeof(XFLOAT),stream>>>(
			g_eulers, projector, (unsigned)image_size, g_img_real, g_img_imag, g_trans_x, g_trans_y, g_weights, g_ctfs,
			g_wdiff2s_parts, g_wdiff2s_AA, g_wdiff2s_XA, translation_num, weight_norm, significant_weight, part_scale,
			nullptr, nullptr, act, n_slots);
		return;
	}
#endif /* !ACC_DOUBLE_PRECISION */
//We only want as many blocks as there are chunks of orientations to be treated
	//within the same block (this is done to reduce memory loads in the kernel).
	dim3 block_dim = orientation_num;//ceil((float)orientation_num/(float)REF_GROUP_SIZE);

	cuda_kernel_wavg<REFCTF,REF3D,DATA3D,block_sz><<<block_dim,block_sz,0,stream>>>(
		g_eulers,
		projector,
		image_size,
		orientation_num,
		g_img_real,
		g_img_imag,
		g_trans_x,
		g_trans_y,
		g_trans_z,
		g_weights,
		g_ctfs,
		g_wdiff2s_parts,
		g_wdiff2s_AA,
		g_wdiff2s_XA,
		translation_num,
		weight_norm,
		significant_weight,
		part_scale);
#elif _HIP_ENABLED
	dim3 block_dim = orientation_num;//ceil((float)orientation_num/(float)REF_GROUP_SIZE);

	hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_wavg<REFCTF,REF3D,DATA3D,block_sz>), dim3(block_dim), dim3(block_sz), (3*block_sz+9)*sizeof(XFLOAT), stream,
		g_eulers,
		projector,
		image_size,
		orientation_num,
		g_img_real,
		g_img_imag,
		g_trans_x,
		g_trans_y,
		g_trans_z,
		g_weights,
		g_ctfs,
		g_wdiff2s_parts,
		g_wdiff2s_AA,
		g_wdiff2s_XA,
		translation_num,
		weight_norm,
		significant_weight,
		part_scale);
#elif _SYCL_ENABLED
	syclKernels::wavg<REFCTF,REF3D,DATA3D,block_sz>(
		g_eulers,
		projector,
		image_size,
		orientation_num,
		g_img_real,
		g_img_imag,
		g_trans_x,
		g_trans_y,
		g_trans_z,
		g_weights,
		g_ctfs,
		g_wdiff2s_parts,
		g_wdiff2s_AA,
		g_wdiff2s_XA,
		translation_num,
		weight_norm,
		significant_weight,
		part_scale,
		stream);
#else
	if (DATA3D)
	{
		CpuKernels::wavg_3D<REFCTF>(
			g_eulers,
			projector,
			image_size,
			orientation_num,
			g_img_real,
			g_img_imag,
			g_trans_x,
			g_trans_y,
			g_trans_z,
			g_weights,
			g_ctfs,
			g_wdiff2s_parts,
			g_wdiff2s_AA,
			g_wdiff2s_XA,
			translation_num,
			weight_norm,
			significant_weight,
			part_scale);
	}
	else
	{
		CpuKernels::wavg_ref3D<REFCTF,REF3D>(
			g_eulers,
			projector,
			image_size,
			orientation_num,
			g_img_real,
			g_img_imag,
			g_trans_x,
			g_trans_y,
			g_trans_z,
			g_weights,
			g_ctfs,
			g_wdiff2s_parts,
			g_wdiff2s_AA,
			g_wdiff2s_XA,
			translation_num,
			weight_norm,
			significant_weight,
			part_scale);
	}
#endif
}

template<bool REF3D, bool DATA3D, int block_sz, int eulers_per_block, int prefetch_fraction>
void diff2_coarse(
		unsigned long grid_size,
		int block_size,
		XFLOAT *g_eulers,
		XFLOAT *trans_x,
		XFLOAT *trans_y,
		XFLOAT *trans_z,
		XFLOAT *g_real,
		XFLOAT *g_imag,
		AccProjectorKernel projector,
		XFLOAT *g_corr,
		XFLOAT *g_diff2s,
		unsigned long translation_num,
		unsigned long image_size,
		deviceStream_t stream
		)
{
#ifdef _CUDA_ENABLED
	cuda_kernel_diff2_coarse<REF3D, DATA3D, block_sz, eulers_per_block, prefetch_fraction>
		<<<grid_size,block_size,0,stream>>>(
			g_eulers,
			trans_x,
			trans_y,
			trans_z,
			g_real,
			g_imag,
			projector,
			g_corr,
			g_diff2s,
			translation_num,
			image_size);
#elif _HIP_ENABLED
	hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_diff2_coarse<REF3D, DATA3D, block_sz, eulers_per_block, prefetch_fraction>), dim3(grid_size), dim3(block_size), 0, stream,
			g_eulers,
			trans_x,
			trans_y,
			trans_z,
			g_real,
			g_imag,
			projector,
			g_corr,
			g_diff2s,
			translation_num,
			image_size);
#elif _SYCL_ENABLED
	syclKernels::diff2_coarse<REF3D, DATA3D, block_sz, eulers_per_block, prefetch_fraction>(
			grid_size,
			g_eulers,
			trans_x,
			trans_y,
			trans_z,
			g_real,
			g_imag,
			projector,
			g_corr,
			g_diff2s,
			translation_num,
			image_size,
			stream
	);
#else
	CpuKernels::diff2_coarse<REF3D, DATA3D, block_sz, eulers_per_block, prefetch_fraction>(
			grid_size,
			g_eulers,
			trans_x,
			trans_y,
			trans_z,
			g_real,
			g_imag,
			projector,
			g_corr,
			g_diff2s,
			translation_num,
			image_size
	);
#endif
}

template<bool REF3D, bool DATA3D, int block_sz>
void diff2_CC_coarse(
		unsigned long grid_size,
		int block_size,
		XFLOAT *g_eulers,
		XFLOAT *g_imgs_real,
		XFLOAT *g_imgs_imag,
		XFLOAT *g_trans_x,
		XFLOAT *g_trans_y,
		XFLOAT *g_trans_z,
		AccProjectorKernel projector,
		XFLOAT *g_corr_img,
		XFLOAT *g_diff2s,
		unsigned long translation_num,
		unsigned long image_size,
		XFLOAT exp_local_sqrtXi2,
		deviceStream_t stream
		)
{
#ifdef _CUDA_ENABLED
	dim3 CCblocks(grid_size,translation_num);
	cuda_kernel_diff2_CC_coarse<REF3D,DATA3D,block_sz>
		<<<CCblocks,block_size,0,stream>>>(
			g_eulers,
			g_imgs_real,
			g_imgs_imag,
			g_trans_x,
			g_trans_y,
			g_trans_z,
			projector,
			g_corr_img,
			g_diff2s,
			translation_num,
			image_size,
			exp_local_sqrtXi2);
#elif _HIP_ENABLED
	dim3 CCblocks(grid_size,translation_num);
	hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_diff2_CC_coarse<REF3D,DATA3D,block_sz>), dim3(CCblocks), dim3(block_size), 0, stream,
			g_eulers,
			g_imgs_real,
			g_imgs_imag,
			g_trans_x,
			g_trans_y,
			g_trans_z,
			projector,
			g_corr_img,
			g_diff2s,
			translation_num,
			image_size,
			exp_local_sqrtXi2);
#elif _SYCL_ENABLED
	syclKernels::diff2_CC_coarse<REF3D,DATA3D,block_sz>(
			grid_size,
			g_eulers,
			g_imgs_real,
			g_imgs_imag,
			g_trans_x,
			g_trans_y,
			g_trans_z,
			projector,
			g_corr_img,
			g_diff2s,
			translation_num,
			image_size,
			exp_local_sqrtXi2,
			stream
			);
#else
	if (DATA3D)
		CpuKernels::diff2_CC_coarse_3D(
			grid_size,
			g_eulers,
			g_imgs_real,
			g_imgs_imag,
			g_trans_x,
			g_trans_y,
			g_trans_z,
			projector,
			g_corr_img,
			g_diff2s,
			translation_num,
			image_size,
			exp_local_sqrtXi2);
	else
		CpuKernels::diff2_CC_coarse_2D<REF3D>(
			grid_size,
			g_eulers,
			g_imgs_real,
			g_imgs_imag,
			g_trans_x,
			g_trans_y,
			projector,
			g_corr_img,
			g_diff2s,
			translation_num,
			image_size,
			exp_local_sqrtXi2);
#endif
}

template<bool REF3D, bool DATA3D, int block_sz, int chunk_sz>
void diff2_fine(
		unsigned long grid_size,
		int block_size,
		XFLOAT *g_eulers,
		XFLOAT *g_imgs_real,
		XFLOAT *g_imgs_imag,
		XFLOAT *trans_x,
		XFLOAT *trans_y,
		XFLOAT *trans_z,
		AccProjectorKernel projector,
		XFLOAT *g_corr_img,
		XFLOAT *g_diff2s,
		unsigned long image_size,
		XFLOAT sum_init,
		unsigned long orientation_num,
		unsigned long translation_num,
		unsigned long todo_blocks,
		unsigned long *d_rot_idx,
		unsigned long *d_trans_idx,
		unsigned long *d_job_idx,
		unsigned long *d_job_num,
		deviceStream_t stream
		)
{
#ifdef _CUDA_ENABLED
	dim3 block_dim = grid_size;
	cuda_kernel_diff2_fine<REF3D,DATA3D, block_sz, chunk_sz>
				<<<block_dim,block_size,0,stream>>>(
					g_eulers,
					g_imgs_real,
					g_imgs_imag,
					trans_x,
					trans_y,
					trans_z,
					projector,
					g_corr_img,    // in these non-CC kernels this is effectively an adjusted MinvSigma2
					g_diff2s,
					image_size,
					sum_init,
					orientation_num,
					translation_num,
					todo_blocks, //significant_num,
					d_rot_idx,
					d_trans_idx,
					d_job_idx,
					d_job_num);
#elif _HIP_ENABLED
	dim3 block_dim = grid_size;
	int dynamic_mem_size = chunk_sz * ((block_sz+warpSize-1)/warpSize) * sizeof(XFLOAT);
	hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_diff2_fine<REF3D,DATA3D, block_sz, chunk_sz>), dim3(block_dim), dim3(block_size), dynamic_mem_size, stream,
					g_eulers,
					g_imgs_real,
					g_imgs_imag,
					trans_x,
					trans_y,
					trans_z,
					projector,
					g_corr_img,    // in these non-CC kernels this is effectively an adjusted MinvSigma2
					g_diff2s,
					image_size,
					sum_init,
					orientation_num,
					translation_num,
					todo_blocks, //significant_num,
					d_rot_idx,
					d_trans_idx,
					d_job_idx,
					d_job_num);
#elif _SYCL_ENABLED
	syclKernels::diff2_fine<REF3D,DATA3D, block_sz, chunk_sz>(
		grid_size,
		g_eulers,
		g_imgs_real,
		g_imgs_imag,
		trans_x,
		trans_y,
		trans_z,
		projector,
		g_corr_img,    // in these non-CC kernels this is effectively an adjusted MinvSigma2
		g_diff2s,
		image_size,
		sum_init,
		orientation_num,
		translation_num,
		todo_blocks, //significant_num,
		d_rot_idx,
		d_trans_idx,
		d_job_idx,
		d_job_num,
		stream);
#else
		// TODO - make use of orientation_num, translation_num,todo_blocks on
		// CPU side if CUDA starts to use
	if (DATA3D)
		CpuKernels::diff2_fine_3D(
			grid_size,
			g_eulers,
			g_imgs_real,
			g_imgs_imag,
			trans_x,
			trans_y,
			trans_z,
			projector,
			g_corr_img,    // in these non-CC kernels this is effectively an adjusted MinvSigma2
			g_diff2s,
			image_size,
			sum_init,
			orientation_num,
			translation_num,
			todo_blocks, //significant_num,
			d_rot_idx,
			d_trans_idx,
			d_job_idx,
			d_job_num);
	else
		CpuKernels::diff2_fine_2D<REF3D>(
			grid_size,
			g_eulers,
			g_imgs_real,
			g_imgs_imag,
			trans_x,
			trans_y,
			trans_z,
			projector,
			g_corr_img,    // in these non-CC kernels this is effectively an adjusted MinvSigma2
			g_diff2s,
			image_size,
			sum_init,
			orientation_num,
			translation_num,
			todo_blocks, //significant_num,
			d_rot_idx,
			d_trans_idx,
			d_job_idx,
			d_job_num);
#endif
}

template<bool REF3D, bool DATA3D, int block_sz,int chunk_sz>
void diff2_CC_fine(
		unsigned long grid_size,
		int block_size,
		XFLOAT *g_eulers,
		XFLOAT *g_imgs_real,
		XFLOAT *g_imgs_imag,
		XFLOAT *g_trans_x,
		XFLOAT *g_trans_y,
		XFLOAT *g_trans_z,
		AccProjectorKernel &projector,
		XFLOAT *g_corr_img,
		XFLOAT *g_diff2s,
		unsigned long image_size,
		XFLOAT sum_init,
		XFLOAT exp_local_sqrtXi2,
		unsigned long orientation_num,
		unsigned long translation_num,
		unsigned long todo_blocks,
		unsigned long *d_rot_idx,
		unsigned long *d_trans_idx,
		unsigned long *d_job_idx,
		unsigned long *d_job_num,
		deviceStream_t stream
		)
{
#ifdef _CUDA_ENABLED
	dim3 block_dim = grid_size;
	cuda_kernel_diff2_CC_fine<REF3D,DATA3D,block_sz,chunk_sz>
			<<<block_dim,block_size,0,stream>>>(
				g_eulers,
				g_imgs_real,
				g_imgs_imag,
				g_trans_x,
				g_trans_y,
				g_trans_z,
				projector,
				g_corr_img,
				g_diff2s,
				image_size,
				sum_init,
				exp_local_sqrtXi2,
				orientation_num,
				translation_num,
				todo_blocks,
				d_rot_idx,
				d_trans_idx,
				d_job_idx,
				d_job_num);
#elif _HIP_ENABLED
	dim3 block_dim = grid_size;
	hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_diff2_CC_fine<REF3D,DATA3D,block_sz,chunk_sz>), dim3(block_dim), dim3(block_size), 0, stream,
				g_eulers,
				g_imgs_real,
				g_imgs_imag,
				g_trans_x,
				g_trans_y,
				g_trans_z,
				projector,
				g_corr_img,
				g_diff2s,
				image_size,
				sum_init,
				exp_local_sqrtXi2,
				orientation_num,
				translation_num,
				todo_blocks,
				d_rot_idx,
				d_trans_idx,
				d_job_idx,
				d_job_num);
#elif _SYCL_ENABLED
	syclKernels::diff2_CC_fine<REF3D,DATA3D,block_sz,chunk_sz>(
		grid_size,
		g_eulers,
		g_imgs_real,
		g_imgs_imag,
		g_trans_x,
		g_trans_y,
		g_trans_z,
		projector,
		g_corr_img,
		g_diff2s,
		image_size,
		sum_init,
		exp_local_sqrtXi2,
		orientation_num,
		translation_num,
		todo_blocks,
		d_rot_idx,
		d_trans_idx,
		d_job_idx,
		d_job_num,
		stream);
#else
		// TODO - Make use of orientation_num, translation_num, todo_blocks on
		// CPU side if CUDA starts to use
	if (DATA3D)
		CpuKernels::diff2_CC_fine_3D(
			grid_size,
			g_eulers,
			g_imgs_real,
			g_imgs_imag,
			g_trans_x,
			g_trans_y,
			g_trans_z,
			projector,
			g_corr_img,
			g_diff2s,
			image_size,
			sum_init,
			exp_local_sqrtXi2,
			orientation_num,
			translation_num,
			todo_blocks,
			d_rot_idx,
			d_trans_idx,
			d_job_idx,
			d_job_num);
	else
		CpuKernels::diff2_CC_fine_2D<REF3D>(
			grid_size,
			g_eulers,
			g_imgs_real,
			g_imgs_imag,
			g_trans_x,
			g_trans_y,
			projector,
			g_corr_img,
			g_diff2s,
			image_size,
			sum_init,
			exp_local_sqrtXi2,
			orientation_num,
			translation_num,
			todo_blocks,
			d_rot_idx,
			d_trans_idx,
			d_job_idx,
			d_job_num);
#endif
}

template<typename T>
void kernel_weights_exponent_coarse(
		unsigned long num_classes,
		AccPtr<T> &g_pdf_orientation,
		AccPtr<bool> &g_pdf_orientation_zeros,
		AccPtr<T> &g_pdf_offset,
		AccPtr<bool> &g_pdf_offset_zeros,
		AccPtr<T> &g_Mweight,
		T g_min_diff2,
		unsigned long nr_coarse_orient,
		unsigned long  nr_coarse_trans)
{
#ifdef _CUDA_ENABLED
	const size_t total_elems = (size_t)nr_coarse_orient * (size_t)nr_coarse_trans * (size_t)num_classes;
	const size_t block_num = (total_elems + ELEMENTWISE_BLOCK_SIZE - 1) / ELEMENTWISE_BLOCK_SIZE;
	if (block_num > 0)
	cuda_kernel_weights_exponent_coarse<T>
	<<<block_num,ELEMENTWISE_BLOCK_SIZE,0,g_Mweight.getStream()>>>(
			~g_pdf_orientation,
			~g_pdf_orientation_zeros,
			~g_pdf_offset,
			~g_pdf_offset_zeros,
			~g_Mweight,
			g_min_diff2,
			nr_coarse_orient,
			nr_coarse_trans,
			total_elems);
#elif _HIP_ENABLED
	long int block_num = ceilf( ((double)nr_coarse_orient*nr_coarse_trans*num_classes) / (double)SUMW_BLOCK_SIZE );
	hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_weights_exponent_coarse<T>), dim3(block_num), dim3(SUMW_BLOCK_SIZE), 0, g_Mweight.getStream(),
			~g_pdf_orientation,
			~g_pdf_orientation_zeros,
			~g_pdf_offset,
			~g_pdf_offset_zeros,
			~g_Mweight,
			g_min_diff2,
			nr_coarse_orient,
			nr_coarse_trans,
			nr_coarse_orient*nr_coarse_trans*num_classes);
#elif _SYCL_ENABLED
	if (g_Mweight.getAccType() == accSYCL)
		syclGpuKernels::sycl_kernel_weights_exponent_coarse<T>(
			g_pdf_orientation.getDevicePtr(),
			g_pdf_orientation_zeros.getDevicePtr(),
			g_pdf_offset.getDevicePtr(),
			g_pdf_offset_zeros.getDevicePtr(),
			g_Mweight.getDevicePtr(),
			g_min_diff2,
			nr_coarse_orient,
			nr_coarse_trans,
			((size_t)nr_coarse_orient)*((size_t)nr_coarse_trans)*((size_t)num_classes),
			g_Mweight.getStream());
	else
		syclKernels::weights_exponent_coarse<T>(
			~g_pdf_orientation,
			~g_pdf_orientation_zeros,
			~g_pdf_offset,
			~g_pdf_offset_zeros,
			~g_Mweight,
			g_min_diff2,
			nr_coarse_orient,
			nr_coarse_trans,
			((size_t)nr_coarse_orient)*((size_t)nr_coarse_trans)*((size_t)num_classes));
#else
	CpuKernels::weights_exponent_coarse(
			~g_pdf_orientation,
			~g_pdf_orientation_zeros,
			~g_pdf_offset,
			~g_pdf_offset_zeros,
			~g_Mweight,
			g_min_diff2,
			nr_coarse_orient,
			nr_coarse_trans,
			((size_t)nr_coarse_orient)*((size_t)nr_coarse_trans)*((size_t)num_classes));
#endif
}

template<typename T>
void kernel_exponentiate(
		AccPtr<T> &array,
		T add)
{
	int blockDim = (int) ceilf( (double)array.getSize() / (double)BLOCK_SIZE );
#ifdef _CUDA_ENABLED
	cuda_kernel_exponentiate<T>
	<<< blockDim,BLOCK_SIZE,0,array.getStream()>>>(~array, add, array.getSize());
#elif _HIP_ENABLED
	hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_kernel_exponentiate<T>), dim3(blockDim), dim3(BLOCK_SIZE), 0, array.getStream(), ~array, add, array.getSize());
#elif _SYCL_ENABLED
	if (array.getAccType() == accSYCL)
		syclGpuKernels::sycl_kernel_exponentiate<T>(array.getDevicePtr(), add, array.getSize(), array.getStream());
	else
		syclKernels::exponentiate<T>(~array, add, array.getSize());
#else
	CpuKernels::exponentiate<T>	(~array, add, array.getSize());
#endif
}

void kernel_exponentiate_weights_fine(	int grid_size,
										int block_size,
										XFLOAT *g_pdf_orientation,
										XFLOAT *g_pdf_offset,
										XFLOAT *g_weights,
										unsigned long  oversamples_orient,
										unsigned long  oversamples_trans,
										unsigned long *d_rot_id,
										unsigned long *d_trans_idx,
										unsigned long *d_job_idx,
										unsigned long *d_job_num,
										long int job_num,
										deviceStream_t stream);

#ifdef _SYCL_ENABLED
template< typename T>
size_t findThresholdIdxInCumulativeSum(AccPtr<T> &data, T threshold)
{
	if (data.getAccType() == accSYCL)
		return syclGpuKernels::findThresholdIdxInCumulativeSum<T>(data.getDevicePtr(), data.getSize(), threshold, data.getStream());
	else
	{
		const size_t count = data.getSize();
		const T* in = data.getHostPtr();
		size_t dist = 0;
		for (size_t i = 0; i < count-1; i++)
			if (in[i] <= threshold && in[i+1] > threshold)
				dist = i+1;

		return dist;
	}
}
#endif

};  // namespace AccUtilities

#endif //ACC_UTILITIES_H_
