#ifndef ACC_PROJECTORKERNELIMPL_H_
#define ACC_PROJECTORKERNELIMPL_H_

#include "src/acc/acc_projector.h"


#ifndef PROJECTOR_NO_TEXTURES
	#ifdef _CUDA_ENABLED
		#define PROJECTOR_PTR_TYPE cudaTextureObject_t
	#elif _HIP_ENABLED
		#define PROJECTOR_PTR_TYPE hipTextureObject_t
	#endif
#else
	#define PROJECTOR_PTR_TYPE XFLOAT *
#endif

class AccProjectorKernel
{

public:
	int mdlX, mdlXY, mdlZ,
		imgX, imgY, imgZ,
		mdlInitY, mdlInitZ,
		maxR, maxR2, maxR2_padded;
	XFLOAT 	padding_factor;

#if defined(RELION_CUDA_FLOAT2_TEX)
	cudaTextureObject_t mdlComplex;
#elif defined _CUDA_ENABLED || defined _HIP_ENABLED
	PROJECTOR_PTR_TYPE mdlReal;
	PROJECTOR_PTR_TYPE mdlImag;
#elif _SYCL_ENABLED
	PROJECTOR_PTR_TYPE mdlComplex;
#else
	std::complex<XFLOAT> *mdlComplex;
#endif

#if defined(RELION_CUDA_FLOAT2_TEX)
	AccProjectorKernel() = default;
	AccProjectorKernel(
			int mdlX, int mdlY, int mdlZ,
			int imgX, int imgY, int imgZ,
			int mdlInitY, int mdlInitZ,
			XFLOAT padding_factor,
			int maxR,
			cudaTextureObject_t mdlComplex
			):
				mdlX(mdlX), mdlXY(mdlX*mdlY), mdlZ(mdlZ),
				imgX(imgX), imgY(imgY), imgZ(imgZ),
				mdlInitY(mdlInitY), mdlInitZ(mdlInitZ),
				padding_factor(padding_factor),
				maxR(maxR), maxR2(maxR*maxR), maxR2_padded(maxR*maxR*padding_factor*padding_factor),
				mdlComplex(mdlComplex)
		{};
#elif defined _CUDA_ENABLED || defined _HIP_ENABLED
	AccProjectorKernel() = default;
	AccProjectorKernel(
			int mdlX, int mdlY, int mdlZ,
			int imgX, int imgY, int imgZ,
			int mdlInitY, int mdlInitZ,
			XFLOAT padding_factor,
			int maxR,
			PROJECTOR_PTR_TYPE mdlReal, PROJECTOR_PTR_TYPE mdlImag
			):
				mdlX(mdlX), mdlXY(mdlX*mdlY), mdlZ(mdlZ),
				imgX(imgX), imgY(imgY), imgZ(imgZ),
				mdlInitY(mdlInitY), mdlInitZ(mdlInitZ),
				padding_factor(padding_factor),
				maxR(maxR), maxR2(maxR*maxR), maxR2_padded(maxR*maxR*padding_factor*padding_factor),
				mdlReal(mdlReal), mdlImag(mdlImag)
		{};
#else
	AccProjectorKernel() = default;
	AccProjectorKernel(
			int mdlX, int mdlY, int mdlZ,
			int imgX, int imgY, int imgZ,
			int mdlInitY, int mdlInitZ,
			XFLOAT padding_factor,
			int maxR,
#if _SYCL_ENABLED
			PROJECTOR_PTR_TYPE mdlComplex
#else
			std::complex<XFLOAT> *mdlComplex
#endif
			):
			mdlX(mdlX), mdlXY(mdlX*mdlY), mdlZ(mdlZ),
			imgX(imgX), imgY(imgY), imgZ(imgZ),
			mdlInitY(mdlInitY), mdlInitZ(mdlInitZ),
			padding_factor(padding_factor),
			maxR(maxR), maxR2(maxR*maxR), maxR2_padded(maxR*maxR*padding_factor*padding_factor),
			mdlComplex(mdlComplex)
		{};
#endif

#if defined _CUDA_ENABLED || defined _HIP_ENABLED
	__device__ __forceinline__
#else
	inline
#endif
	void sample3D(XFLOAT xp, XFLOAT yp, XFLOAT zp, XFLOAT &real, XFLOAT &imag) const
	{
		XFLOAT r2 = xp*xp + yp*yp + zp*zp;
		if (r2 <= (XFLOAT)maxR2_padded)
		{
#ifdef PROJECTOR_NO_TEXTURES
			bool invers(xp < 0);
			if (invers)
			{
				xp = -xp;
				yp = -yp;
				zp = -zp;
			}
#if defined _CUDA_ENABLED || defined _HIP_ENABLED
			real = no_tex3D(mdlReal, xp, yp, zp, mdlX, mdlXY, mdlInitY, mdlInitZ);
			imag = no_tex3D(mdlImag, xp, yp, zp, mdlX, mdlXY, mdlInitY, mdlInitZ);
#elif _SYCL_ENABLED
			syclKernels::no_tex3D(mdlComplex, real, imag, xp, yp, zp, mdlX, mdlXY, mdlInitY, mdlInitZ);
#else
			CpuKernels::complex3D(mdlComplex, real, imag, xp, yp, zp, mdlX, mdlXY, mdlInitY, mdlInitZ);
#endif
			if (invers)
				imag = -imag;
#elif defined(RELION_CUDA_FLOAT2_TEX)
			// Reconverge xp < 0 branch BEFORE single float2 tex3D fetch
			bool invers = (xp < (XFLOAT)0);
			if (invers)
			{
				xp = -xp;
				yp = -yp;
				zp = -zp;
			}
			float2 v = tex3D<float2>(mdlComplex, xp + 0.5f, yp - mdlInitY + 0.5f, zp - mdlInitZ + 0.5f);
			real = v.x;
			imag = invers ? -v.y : v.y;
#else
			bool invers = (xp < (XFLOAT)0);
			if (invers)
			{
				xp = -xp;
				yp = -yp;
				zp = -zp;
			}
			yp -= mdlInitY;
			zp -= mdlInitZ;
			real = tex3D<XFLOAT>(mdlReal, xp + (XFLOAT)0.5, yp + (XFLOAT)0.5, zp + (XFLOAT)0.5);
			XFLOAT im = tex3D<XFLOAT>(mdlImag, xp + (XFLOAT)0.5, yp + (XFLOAT)0.5, zp + (XFLOAT)0.5);
			imag = invers ? -im : im;
#endif
		}
		else
		{
			real = (XFLOAT)0;
			imag = (XFLOAT)0;
		}
	}

#if defined _CUDA_ENABLED || defined _HIP_ENABLED
	__device__ __forceinline__
#else
	inline
#endif
	void sample2D(XFLOAT xp, XFLOAT yp, XFLOAT &real, XFLOAT &imag) const
	{
		XFLOAT r2 = xp*xp + yp*yp;
		if (r2 <= (XFLOAT)maxR2_padded)
		{
#ifdef PROJECTOR_NO_TEXTURES
			bool invers(xp < 0);
			if (invers)
			{
				xp = -xp;
				yp = -yp;
			}
#if defined _CUDA_ENABLED || defined _HIP_ENABLED
			real = no_tex2D(mdlReal, xp, yp, mdlX, mdlInitY);
			imag = no_tex2D(mdlImag, xp, yp, mdlX, mdlInitY);
#elif _SYCL_ENABLED
			syclKernels::no_tex2D(mdlComplex, real, imag, xp, yp, mdlX, mdlInitY);
#else
			CpuKernels::complex2D(mdlComplex, real, imag, xp, yp, mdlX, mdlInitY);
#endif
			if (invers)
				imag = -imag;
#elif defined(RELION_CUDA_FLOAT2_TEX)
			bool invers = (xp < (XFLOAT)0);
			if (invers)
			{
				xp = -xp;
				yp = -yp;
			}
			float2 v = tex2D<float2>(mdlComplex, xp + 0.5f, yp - mdlInitY + 0.5f);
			real = v.x;
			imag = invers ? -v.y : v.y;
#else
			bool invers = (xp < (XFLOAT)0);
			if (invers)
			{
				xp = -xp;
				yp = -yp;
			}
			yp -= mdlInitY;
			real = tex2D<XFLOAT>(mdlReal, xp + (XFLOAT)0.5, yp + (XFLOAT)0.5);
			XFLOAT im = tex2D<XFLOAT>(mdlImag, xp + (XFLOAT)0.5, yp + (XFLOAT)0.5);
			imag = invers ? -im : im;
#endif
		}
		else
		{
			real = (XFLOAT)0;
			imag = (XFLOAT)0;
		}
	}

#if defined _CUDA_ENABLED || defined _HIP_ENABLED
	__device__ __forceinline__
#else
	inline
#endif
	void project3Dmodel_premul(
			int x, int y, int z,
			XFLOAT e0, XFLOAT e1, XFLOAT e2,
			XFLOAT e3, XFLOAT e4, XFLOAT e5,
			XFLOAT e6, XFLOAT e7, XFLOAT e8,
			XFLOAT &real, XFLOAT &imag) const
	{
		sample3D(e0 * x + e1 * y + e2 * z,
		         e3 * x + e4 * y + e5 * z,
		         e6 * x + e7 * y + e8 * z,
		         real, imag);
	}

#if defined _CUDA_ENABLED || defined _HIP_ENABLED
	__device__ __forceinline__
#else
	inline
#endif
	void project3Dmodel_premul(
			int x, int y,
			XFLOAT e0, XFLOAT e1,
			XFLOAT e3, XFLOAT e4,
			XFLOAT e6, XFLOAT e7,
			XFLOAT &real, XFLOAT &imag) const
	{
		sample3D(e0 * x + e1 * y,
		         e3 * x + e4 * y,
		         e6 * x + e7 * y,
		         real, imag);
	}

#if defined _CUDA_ENABLED || defined _HIP_ENABLED
	__device__ __forceinline__
#else
	inline
#endif
	void project2Dmodel_premul(
			int x, int y,
			XFLOAT e0, XFLOAT e1,
			XFLOAT e3, XFLOAT e4,
			XFLOAT &real, XFLOAT &imag) const
	{
		sample2D(e0 * x + e1 * y,
		         e3 * x + e4 * y,
		         real, imag);
	}

#if defined _CUDA_ENABLED || defined _HIP_ENABLED
	__device__ __forceinline__
#else
	inline
#endif
	void project3Dmodel(
			int x,
			int y,
			int z,
			XFLOAT e0,
			XFLOAT e1,
			XFLOAT e2,
			XFLOAT e3,
			XFLOAT e4,
			XFLOAT e5,
			XFLOAT e6,
			XFLOAT e7,
			XFLOAT e8,
			XFLOAT &real,
			XFLOAT &imag)
	{
		XFLOAT xp = (e0 * x + e1 * y + e2 * z) * padding_factor;
		XFLOAT yp = (e3 * x + e4 * y + e5 * z) * padding_factor;
		XFLOAT zp = (e6 * x + e7 * y + e8 * z) * padding_factor;
		sample3D(xp, yp, zp, real, imag);
	}

#if defined _CUDA_ENABLED || defined _HIP_ENABLED
	__device__ __forceinline__
#else
	inline
#endif
	void project3Dmodel(
			int x,
			int y,
			XFLOAT e0,
			XFLOAT e1,
			XFLOAT e3,
			XFLOAT e4,
			XFLOAT e6,
			XFLOAT e7,
			XFLOAT &real,
			XFLOAT &imag)
	{
		XFLOAT xp = (e0 * x + e1 * y ) * padding_factor;
		XFLOAT yp = (e3 * x + e4 * y ) * padding_factor;
		XFLOAT zp = (e6 * x + e7 * y ) * padding_factor;
		sample3D(xp, yp, zp, real, imag);
	}

#if defined _CUDA_ENABLED || defined _HIP_ENABLED
__device__ __forceinline__
#else
	inline
#endif
	void project2Dmodel(
				int x,
				int y,
				XFLOAT e0,
				XFLOAT e1,
				XFLOAT e3,
				XFLOAT e4,
				XFLOAT &real,
				XFLOAT &imag)
	{
		XFLOAT xp = (e0 * x + e1 * y ) * padding_factor;
		XFLOAT yp = (e3 * x + e4 * y ) * padding_factor;
		sample2D(xp, yp, real, imag);
	}

	static AccProjectorKernel makeKernel(AccProjector &p, int imgX, int imgY, int imgZ, int imgMaxR)
	{
		int maxR = p.mdlMaxR >= imgMaxR ? imgMaxR : p.mdlMaxR;

		AccProjectorKernel k(
					p.mdlX, p.mdlY, p.mdlZ,
					imgX, imgY, imgZ,
					p.mdlInitY, p.mdlInitZ,
					p.padding_factor,
					maxR,
#ifdef RELION_CUDA_FLOAT2_TEX
					*p.mdlComplex
#elif !defined(PROJECTOR_NO_TEXTURES)
					*p.mdlReal,
					*p.mdlImag
#elif defined(_CUDA_ENABLED) || defined(_HIP_ENABLED)
					p.mdlReal,
					p.mdlImag
#else
					p.mdlComplex
#endif
				);
		return k;
	}
};  // class AccProjectorKernel


#endif
