#ifndef ACC_PROJECTOR_H_
#define ACC_PROJECTOR_H_

#include "src/complex.h"
//#include "src/acc/cuda/cuda_settings.h"
//#include "src/acc/cuda/cuda_mem_utils.h"
#include "src/acc/acc_ptr.h"
//#include <cuda_runtime.h>
//#include "src/acc/cuda/cuda_kernels/cuda_device_utils.cuh"
#ifdef ALTCPU
#include <complex>
#elif _SYCL_ENABLED
#include "src/acc/sycl/sycl_virtual_dev.h"
using deviceStream_t = virtualSYCL*;
#endif

class AccProjector
{
	friend class AccProjectorKernel;

	int mdlX, mdlY, mdlZ, mdlMaxR,
	    mdlInitY, mdlInitZ;
	XFLOAT padding_factor;
	size_t mdlXYZ;

	size_t allocaton_size;

#ifdef _SYCL_ENABLED
	deviceStream_t devAcc;
#endif

#ifndef PROJECTOR_NO_TEXTURES

#if defined(_CUDA_ENABLED) && !defined(ACC_DOUBLE_PRECISION)
	#define RELION_CUDA_FLOAT2_TEX 1
	float2 *texArrayComplex2D;
	cudaArray_t *texArrayComplex;
	cudaTextureObject_t *mdlComplex;
	cudaTextureObject_t mdlComplexPoint;
#else
	XFLOAT *texArrayReal2D, *texArrayImag2D;
	#ifdef _CUDA_ENABLED
		cudaArray_t *texArrayReal, *texArrayImag;
		cudaTextureObject_t *mdlReal, *mdlImag;
	#elif _HIP_ENABLED
		hipArray_t *texArrayReal, *texArrayImag;
		hipTextureObject_t *mdlReal, *mdlImag;	
	#endif
#endif
	size_t pitch2D;
#else
#ifdef ALTCPU
	std::complex<XFLOAT> *mdlComplex;
	int externalFree;
#elif defined(_CUDA_ENABLED) || defined(_HIP_ENABLED)
	XFLOAT *mdlReal, *mdlImag;
#else
	XFLOAT *mdlComplex;
#endif
#endif  // PROJECTOR_NO_TEXTURES

public:
	int i72X() const { return mdlX; }
	int i72Y() const { return mdlY; }
	int i72Z() const { return mdlZ; }
	int i72InitY() const { return mdlInitY; }
	int i72InitZ() const { return mdlInitZ; }
#if !defined(PROJECTOR_NO_TEXTURES) && defined(RELION_CUDA_FLOAT2_TEX)
	cudaTextureObject_t i72CplxTex() const { return mdlComplexPoint; }
#endif
	AccProjector():
			mdlX(0), mdlY(0), mdlZ(0),
			mdlXYZ(0), mdlMaxR(0),
			mdlInitY(0), mdlInitZ(0),
			padding_factor(0),
			allocaton_size(0)
	{
#ifdef _SYCL_ENABLED
		devAcc = nullptr;
#endif
#ifndef PROJECTOR_NO_TEXTURES
#ifdef RELION_CUDA_FLOAT2_TEX
		texArrayComplex2D = 0;
		texArrayComplex = 0;
		mdlComplex = 0;
		mdlComplexPoint = 0;
#else
		texArrayReal2D = 0;
		texArrayImag2D = 0;
		texArrayReal = 0;
		texArrayImag = 0;
		mdlReal = 0;
		mdlImag = 0;
#endif
		pitch2D = 0;
#else
#if defined(_CUDA_ENABLED) || defined(_HIP_ENABLED)
		mdlReal = 0;
		mdlImag = 0;
#else
		mdlComplex = 0;
#ifdef ALTCPU
		externalFree = 0;
#endif
#endif
#endif
	}

	AccProjector(const AccProjector &) = delete;
	AccProjector &operator=(const AccProjector &) = delete;

	AccProjector(AccProjector &&other) noexcept:
			mdlX(other.mdlX), mdlY(other.mdlY), mdlZ(other.mdlZ),
			mdlMaxR(other.mdlMaxR), mdlInitY(other.mdlInitY), mdlInitZ(other.mdlInitZ),
			padding_factor(other.padding_factor), mdlXYZ(other.mdlXYZ),
			allocaton_size(other.allocaton_size)
	{
#ifdef _SYCL_ENABLED
		devAcc = other.devAcc;
		other.devAcc = nullptr;
#endif
#ifndef PROJECTOR_NO_TEXTURES
#ifdef RELION_CUDA_FLOAT2_TEX
		texArrayComplex2D = other.texArrayComplex2D;
		texArrayComplex = other.texArrayComplex;
		mdlComplex = other.mdlComplex;
		mdlComplexPoint = other.mdlComplexPoint;
		other.texArrayComplex2D = 0;
		other.texArrayComplex = 0;
		other.mdlComplex = 0;
		other.mdlComplexPoint = 0;
#else
		texArrayReal2D = other.texArrayReal2D;
		texArrayImag2D = other.texArrayImag2D;
		other.texArrayReal2D = 0;
		other.texArrayImag2D = 0;
#if defined(_CUDA_ENABLED) || defined(_HIP_ENABLED)
		texArrayReal = other.texArrayReal;
		texArrayImag = other.texArrayImag;
		mdlReal = other.mdlReal;
		mdlImag = other.mdlImag;
		other.texArrayReal = 0;
		other.texArrayImag = 0;
		other.mdlReal = 0;
		other.mdlImag = 0;
#endif
#endif
		pitch2D = other.pitch2D;
		other.pitch2D = 0;
#else
#if defined(_CUDA_ENABLED) || defined(_HIP_ENABLED)
		mdlReal = other.mdlReal;
		mdlImag = other.mdlImag;
		other.mdlReal = 0;
		other.mdlImag = 0;
#else
		mdlComplex = other.mdlComplex;
		other.mdlComplex = 0;
#ifdef ALTCPU
		externalFree = other.externalFree;
		other.externalFree = 0;
#endif
#endif
#endif
		other.mdlX = other.mdlY = other.mdlZ = 0;
		other.mdlMaxR = other.mdlInitY = other.mdlInitZ = 0;
		other.padding_factor = 0;
		other.mdlXYZ = 0;
		other.allocaton_size = 0;
	}

	AccProjector &operator=(AccProjector &&other) noexcept
	{
		if (this != &other)
		{
			clear();
			mdlX = other.mdlX;
			mdlY = other.mdlY;
			mdlZ = other.mdlZ;
			mdlMaxR = other.mdlMaxR;
			mdlInitY = other.mdlInitY;
			mdlInitZ = other.mdlInitZ;
			padding_factor = other.padding_factor;
			mdlXYZ = other.mdlXYZ;
			allocaton_size = other.allocaton_size;
#ifdef _SYCL_ENABLED
			devAcc = other.devAcc;
			other.devAcc = nullptr;
#endif
#ifndef PROJECTOR_NO_TEXTURES
#ifdef RELION_CUDA_FLOAT2_TEX
			texArrayComplex2D = other.texArrayComplex2D;
			texArrayComplex = other.texArrayComplex;
			mdlComplex = other.mdlComplex;
			mdlComplexPoint = other.mdlComplexPoint;
			other.texArrayComplex2D = 0;
			other.texArrayComplex = 0;
			other.mdlComplex = 0;
			other.mdlComplexPoint = 0;
#else
			texArrayReal2D = other.texArrayReal2D;
			texArrayImag2D = other.texArrayImag2D;
			other.texArrayReal2D = 0;
			other.texArrayImag2D = 0;
#if defined(_CUDA_ENABLED) || defined(_HIP_ENABLED)
			texArrayReal = other.texArrayReal;
			texArrayImag = other.texArrayImag;
			mdlReal = other.mdlReal;
			mdlImag = other.mdlImag;
			other.texArrayReal = 0;
			other.texArrayImag = 0;
			other.mdlReal = 0;
			other.mdlImag = 0;
#endif
#endif
			pitch2D = other.pitch2D;
			other.pitch2D = 0;
#else
#if defined(_CUDA_ENABLED) || defined(_HIP_ENABLED)
			mdlReal = other.mdlReal;
			mdlImag = other.mdlImag;
			other.mdlReal = 0;
			other.mdlImag = 0;
#else
			mdlComplex = other.mdlComplex;
			other.mdlComplex = 0;
#ifdef ALTCPU
			externalFree = other.externalFree;
			other.externalFree = 0;
#endif
#endif
#endif
			other.mdlX = other.mdlY = other.mdlZ = 0;
			other.mdlMaxR = other.mdlInitY = other.mdlInitZ = 0;
			other.padding_factor = 0;
			other.mdlXYZ = 0;
			other.allocaton_size = 0;
		}
		return *this;
	}

	int getMdlX() const { return mdlX; }
	int getMdlY() const { return mdlY; }
	int getMdlZ() const { return mdlZ; }
	int getMdlInitY() const { return mdlInitY; }
	int getMdlInitZ() const { return mdlInitZ; }
	int getMdlMaxR() const { return mdlMaxR; }
	XFLOAT getPaddingFactor() const { return padding_factor; }
	size_t getMdlXYZ() const { return mdlXYZ; }

#ifdef RELION_CUDA_FLOAT2_TEX
	cudaArray_t get3DTexArray() const
	{
		return (mdlZ != 0 && texArrayComplex != 0) ? *texArrayComplex : (cudaArray_t)0;
	}
	float2 *get2DTexArray() const
	{
		return (mdlZ == 0) ? texArrayComplex2D : (float2 *)0;
	}
	size_t getPitch2D() const { return pitch2D; }
#endif

	bool setMdlDim(
#ifdef _SYCL_ENABLED
			deviceStream_t dev,
#endif
			int xdim, int ydim, int zdim,
			int inity, int initz,
			int maxr, XFLOAT paddingFactor);

#if defined(_CUDA_ENABLED) || defined(_HIP_ENABLED)
	void initMdl(XFLOAT *real, XFLOAT *imag);
#endif
#ifdef ALTCPU
	void initMdl(std::complex<XFLOAT> *data);
#else
	void initMdl(Complex *data);
#ifdef RELION_CUDA_FLOAT2_TEX
	void initMdl(Complex *data, float2 *stageBuf, size_t stageCap);
#endif
#endif

	void clear();

	~AccProjector()
	{
		clear();
	};

};  // AccProjector

#endif
