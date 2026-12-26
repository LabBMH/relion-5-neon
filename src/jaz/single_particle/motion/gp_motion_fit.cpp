/***************************************************************************
 *
 * Author: "Jasenko Zivanov"
 * MRC Laboratory of Molecular Biology
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * This complete copyright notice must be included in any revised version of the
 * source code. Additional authorship citations may be added, but existing
 * author citations must be preserved.
 ***************************************************************************/

#include "gp_motion_fit.h"

#include <src/jaz/single_particle/interpolation.h>
#include <src/jaz/math/Gaussian_process.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <omp.h>

using namespace gravis;

namespace
{
	// Guard non-finite parameter vectors before interpolation so (int)NaN never indexes out of bounds.
	bool allFinite(const std::vector<double>& x)
	{
		for (double v : x)
		{
			if (!std::isfinite(v)) return false;
		}
		return true;
	}

	template <typename T>
	void evalCubicValAndGradCroppedT(
			const Image<T>& img, double x, double y, int ox, int oy,
			double& outVal, d2Vector& outGrad,
			std::atomic<bool>& oob)
	{
		if (!std::isfinite(x) || !std::isfinite(y) || std::abs(x) > 1e15 || std::abs(y) > 1e15)
		{
			oob.store(true, std::memory_order_relaxed);
			const double nan_v = std::numeric_limits<double>::quiet_NaN();
			outVal = nan_v;
			outGrad.x = nan_v;
			outGrad.y = nan_v;
			return;
		}

		const double fx_fl = std::floor(x);
		const double fy_fl = std::floor(y);
		const long long xi_ll = static_cast<long long>(fx_fl);
		const long long yi_ll = static_cast<long long>(fy_fl);
		const double xf = x - fx_fl;
		const double yf = y - fy_fl;

		const int w = img.data.xdim;
		const int h = img.data.ydim;

		const long long lxi_ll = xi_ll - static_cast<long long>(ox);
		const long long lyi_ll = yi_ll - static_cast<long long>(oy);

		if (lxi_ll - 1 < 0 || lxi_ll + 2 >= w || lyi_ll - 1 < 0 || lyi_ll + 2 >= h)
		{
			oob.store(true, std::memory_order_relaxed);
		}

		const int lxi_n1 = Interpolation::clampIndexSafe(lxi_ll - 1, w);
		const int lxi    = Interpolation::clampIndexSafe(lxi_ll,     w);
		const int lxi_p1 = Interpolation::clampIndexSafe(lxi_ll + 1, w);
		const int lxi_p2 = Interpolation::clampIndexSafe(lxi_ll + 2, w);

		const int lyi_n1 = Interpolation::clampIndexSafe(lyi_ll - 1, h);
		const int lyi    = Interpolation::clampIndexSafe(lyi_ll,     h);
		const int lyi_p1 = Interpolation::clampIndexSafe(lyi_ll + 1, h);
		const int lyi_p2 = Interpolation::clampIndexSafe(lyi_ll + 2, h);

		// Separable Catmull-Rom cubic basis weights and derivatives (exact match to Interpolation::cubicXYValAndGrad)
		const double xf2 = xf * xf;
		const double xf3 = xf2 * xf;
		const double wx0  = -0.5 * xf3 +       xf2 - 0.5 * xf;
		const double wx1  =  1.5 * xf3 - 2.5 * xf2 + 1.0;
		const double wx2  = -1.5 * xf3 + 2.0 * xf2 + 0.5 * xf;
		const double wx3  =  0.5 * xf3 - 0.5 * xf2;
		const double dwx0 = -1.5 * xf2 + 2.0 * xf  - 0.5;
		const double dwx1 =  4.5 * xf2 - 5.0 * xf;
		const double dwx2 = -4.5 * xf2 + 4.0 * xf  + 0.5;
		const double dwx3 =  1.5 * xf2 -       xf;

		const double yf2 = yf * yf;
		const double yf3 = yf2 * yf;
		const double wy0  = -0.5 * yf3 +       yf2 - 0.5 * yf;
		const double wy1  =  1.5 * yf3 - 2.5 * yf2 + 1.0;
		const double wy2  = -1.5 * yf3 + 2.0 * yf2 + 0.5 * yf;
		const double wy3  =  0.5 * yf3 - 0.5 * yf2;
		const double dwy0 = -1.5 * yf2 + 2.0 * yf  - 0.5;
		const double dwy1 =  4.5 * yf2 - 5.0 * yf;
		const double dwy2 = -4.5 * yf2 + 4.0 * yf  + 0.5;
		const double dwy3 =  1.5 * yf2 -       yf;

		const double f00 = static_cast<double>(DIRECT_NZYX_ELEM(img.data, 0, 0, lyi_n1, lxi_n1));
		const double f01 = static_cast<double>(DIRECT_NZYX_ELEM(img.data, 0, 0, lyi_n1, lxi));
		const double f02 = static_cast<double>(DIRECT_NZYX_ELEM(img.data, 0, 0, lyi_n1, lxi_p1));
		const double f03 = static_cast<double>(DIRECT_NZYX_ELEM(img.data, 0, 0, lyi_n1, lxi_p2));

		const double f10 = static_cast<double>(DIRECT_NZYX_ELEM(img.data, 0, 0, lyi,    lxi_n1));
		const double f11 = static_cast<double>(DIRECT_NZYX_ELEM(img.data, 0, 0, lyi,    lxi));
		const double f12 = static_cast<double>(DIRECT_NZYX_ELEM(img.data, 0, 0, lyi,    lxi_p1));
		const double f13 = static_cast<double>(DIRECT_NZYX_ELEM(img.data, 0, 0, lyi,    lxi_p2));

		const double f20 = static_cast<double>(DIRECT_NZYX_ELEM(img.data, 0, 0, lyi_p1, lxi_n1));
		const double f21 = static_cast<double>(DIRECT_NZYX_ELEM(img.data, 0, 0, lyi_p1, lxi));
		const double f22 = static_cast<double>(DIRECT_NZYX_ELEM(img.data, 0, 0, lyi_p1, lxi_p1));
		const double f23 = static_cast<double>(DIRECT_NZYX_ELEM(img.data, 0, 0, lyi_p1, lxi_p2));

		const double f30 = static_cast<double>(DIRECT_NZYX_ELEM(img.data, 0, 0, lyi_p2, lxi_n1));
		const double f31 = static_cast<double>(DIRECT_NZYX_ELEM(img.data, 0, 0, lyi_p2, lxi));
		const double f32 = static_cast<double>(DIRECT_NZYX_ELEM(img.data, 0, 0, lyi_p2, lxi_p1));
		const double f33 = static_cast<double>(DIRECT_NZYX_ELEM(img.data, 0, 0, lyi_p2, lxi_p2));

		const double r0  = wx0 * f00 + wx1 * f01 + wx2 * f02 + wx3 * f03;
		const double r1  = wx0 * f10 + wx1 * f11 + wx2 * f12 + wx3 * f13;
		const double r2  = wx0 * f20 + wx1 * f21 + wx2 * f22 + wx3 * f23;
		const double r3  = wx0 * f30 + wx1 * f31 + wx2 * f32 + wx3 * f33;

		const double dr0 = dwx0 * f00 + dwx1 * f01 + dwx2 * f02 + dwx3 * f03;
		const double dr1 = dwx0 * f10 + dwx1 * f11 + dwx2 * f12 + dwx3 * f13;
		const double dr2 = dwx0 * f20 + dwx1 * f21 + dwx2 * f22 + dwx3 * f23;
		const double dr3 = dwx0 * f30 + dwx1 * f31 + dwx2 * f32 + dwx3 * f33;

		outVal    = wy0  * r0  + wy1  * r1  + wy2  * r2  + wy3  * r3;
		outGrad.x = wy0  * dr0 + wy1  * dr1 + wy2  * dr2 + wy3  * dr3;
		outGrad.y = dwy0 * r0  + dwy1 * r1  + dwy2 * r2  + dwy3 * r3;
	}
}

GpMotionFit::GpMotionFit(
		const std::vector<std::vector<Image<double>>>& correlation,
		double cc_pad,
		double sig_vel_px, double sig_div_px, double sig_acc_px,
		int maxDims,
		const std::vector<d2Vector>& positions,
		const std::vector<d2Vector>& perFrameOffsets,
		int threads, bool expKer,
		const GaussianProcess::UnitEigenDecomp* cachedUnitDecomp,
		const std::vector<std::vector<gravis::t2Vector<int>>>* cropOrigins)
	:
	  expKer(expKer),
	  pc(static_cast<int>(correlation.size())),
	  fc(correlation.empty() ? 0 : static_cast<int>(correlation[0].size())),
	  dc(0),
	  threads(std::max(1, threads)),
	  cc_pad(cc_pad),
	  sig_vel_px(sig_vel_px),
	  sig_div_px(sig_div_px),
	  sig_acc_px(sig_acc_px),
	  correlationD(&correlation),
	  correlationF(NULL),
	  positions(positions),
	  perFrameOffsets(perFrameOffsets),
	  cropOrigins(cropOrigins),
	  cropOutOfBounds(false),
	  evalCount(0)
{
	initBasisAndScratch(maxDims, cachedUnitDecomp);
}

GpMotionFit::GpMotionFit(
		const std::vector<std::vector<Image<float>>>& correlationFloat,
		double cc_pad,
		double sig_vel_px, double sig_div_px, double sig_acc_px,
		int maxDims,
		const std::vector<d2Vector>& positions,
		const std::vector<d2Vector>& perFrameOffsets,
		int threads, bool expKer,
		const GaussianProcess::UnitEigenDecomp* cachedUnitDecomp,
		const std::vector<std::vector<gravis::t2Vector<int>>>* cropOrigins)
	:
	  expKer(expKer),
	  pc(static_cast<int>(correlationFloat.size())),
	  fc(correlationFloat.empty() ? 0 : static_cast<int>(correlationFloat[0].size())),
	  dc(0),
	  threads(std::max(1, threads)),
	  cc_pad(cc_pad),
	  sig_vel_px(sig_vel_px),
	  sig_div_px(sig_div_px),
	  sig_acc_px(sig_acc_px),
	  correlationD(NULL),
	  correlationF(&correlationFloat),
	  positions(positions),
	  perFrameOffsets(perFrameOffsets),
	  cropOrigins(cropOrigins),
	  cropOutOfBounds(false),
	  evalCount(0)
{
	initBasisAndScratch(maxDims, cachedUnitDecomp);
}

double GpMotionFit::evalCubicCroppedSafe(
		const Image<double>& img, double x, double y, int ox, int oy,
		std::atomic<bool>& oob)
{
	double val = 0.0;
	d2Vector grad_unused(0.0, 0.0);
	evalCubicValAndGradCroppedT(img, x, y, ox, oy, val, grad_unused, oob);
	return val;
}

double GpMotionFit::evalCubicCroppedSafe(
		const Image<float>& img, double x, double y, int ox, int oy,
		std::atomic<bool>& oob)
{
	double val = 0.0;
	d2Vector grad_unused(0.0, 0.0);
	evalCubicValAndGradCroppedT(img, x, y, ox, oy, val, grad_unused, oob);
	return val;
}

d2Vector GpMotionFit::evalCubicGradCroppedSafe(
		const Image<double>& img, double x, double y, int ox, int oy,
		std::atomic<bool>& oob)
{
	double val_unused = 0.0;
	d2Vector g(0.0, 0.0);
	evalCubicValAndGradCroppedT(img, x, y, ox, oy, val_unused, g, oob);
	return g;
}

d2Vector GpMotionFit::evalCubicGradCroppedSafe(
		const Image<float>& img, double x, double y, int ox, int oy,
		std::atomic<bool>& oob)
{
	double val_unused = 0.0;
	d2Vector g(0.0, 0.0);
	evalCubicValAndGradCroppedT(img, x, y, ox, oy, val_unused, g, oob);
	return g;
}

void GpMotionFit::initBasisAndScratch(
		int maxDims, const GaussianProcess::UnitEigenDecomp* cachedUnitDecomp)
{
	const double sv2 = sig_vel_px * sig_vel_px;
	GaussianProcess::Basis defBasis;

	if (cachedUnitDecomp != NULL && cachedUnitDecomp->N == pc)
	{
		defBasis = GaussianProcess::scaleUnitEigenDecomp(*cachedUnitDecomp, sv2, maxDims, 1e-10);
	}
	else
	{
		Matrix2D<double> A(pc, pc);
		const double sd2 = sig_div_px * sig_div_px;
		const double sd1 = sig_div_px;

		for (int i = 0; i < pc; i++)
		for (int j = i; j < pc; j++)
		{
			const double dd = (positions[i] - positions[j]).norm2();
			const double k = sv2 * (expKer ? std::exp(-std::sqrt(dd / sd2)) : std::exp(-0.5 * dd / sd1));
			A(i, j) = k;
			A(j, i) = k;
		}

		defBasis = GaussianProcess::getBasis(A, maxDims, 1e-10);
	}

	dc = static_cast<int>(defBasis.eigenvalues.size());
	B_eig.resize(pc, dc);

	for (int d = 0; d < dc; d++)
	{
		for (int p = 0; p < pc; p++)
		{
			B_eig(p, d) = static_cast<double>(static_cast<RFLOAT>(defBasis.eigenvectors[(size_t)dc * (size_t)p + (size_t)d]));
		}
	}

	eigenVals.resize(dc);
	for (int d = 0; d < dc; d++)
	{
		eigenVals[d] = static_cast<double>(static_cast<RFLOAT>(defBasis.eigenvalues[d]));
	}

	const int fm1 = std::max(0, fc - 1);
	if (fm1 > 0 && dc > 0)
	{
		cx_mat.resize(dc, fm1);
		cy_mat.resize(dc, fm1);
		vx_mat.resize(pc, fm1);
		vy_mat.resize(pc, fm1);
		sx_mat.resize(pc, fm1);
		sy_mat.resize(pc, fm1);
		gx_mat.resize(dc, fm1);
		gy_mat.resize(dc, fm1);
	}
	e_part.resize(pc, 0.0);
}

double GpMotionFit::gradAndValue(const std::vector<double>& x, std::vector<double>& gradDest) const
{
	const int fm1 = std::max(0, fc - 1);
	const int parCt = 2 * (pc + dc * fm1);
	if (static_cast<int>(gradDest.size()) != parCt)
	{
		gradDest.resize(parCt);
	}

	if (!allFinite(x))
	{
		std::fill(gradDest.begin(), gradDest.end(), 0.0);
		return std::numeric_limits<double>::quiet_NaN();
	}

	evalCount.fetch_add(1, std::memory_order_relaxed);

	if (pc == 0 || fc == 0)
	{
		return 0.0;
	}

	const bool has_vel = (fm1 > 0 && dc > 0);
	// Keep each GEMM column slice >= 4 so Eigen always dispatches the same GEBP microkernel
	// independent of thread count (deterministic across --j and worker splits).
	const int max_gemm_thr = fm1 / 4;
	const bool par_gemm = has_vel && (threads > 1) && (max_gemm_thr >= 2) && (static_cast<long long>(pc) * dc >= 512LL);
	const int gemm_nt = par_gemm ? std::min(threads, max_gemm_thr) : 1;

	if (has_vel)
	{
		for (int f = 0; f < fm1; f++)
		{
			double *cx_col = cx_mat.col(f).data();
			double *cy_col = cy_mat.col(f).data();
			const double *xf = x.data() + 2 * (pc + dc * f);
			for (int d = 0; d < dc; d++)
			{
				cx_col[d] = xf[2 * d];
				cy_col[d] = xf[2 * d + 1];
			}
		}
	}

	// Single OpenMP parallel region across V = B*C, per-particle Catmull-Rom val&grad, and G = B^T*S
	const bool use_omp = (threads > 1 && (pc > 1 || par_gemm));
	#pragma omp parallel num_threads(threads) if(use_omp)
	{
		const int tid = omp_get_thread_num();

		// 1. Compute per-frame velocities V = B * C via contiguous column-blocked Eigen GEMM
		if (has_vel)
		{
			if (par_gemm)
			{
				if (tid < gemm_nt)
				{
					const int f0 = (fm1 * tid) / gemm_nt;
					const int f1 = (fm1 * (tid + 1)) / gemm_nt;
					const int nf = f1 - f0;
					if (nf > 0)
					{
						vx_mat.middleCols(f0, nf).noalias() = B_eig * cx_mat.middleCols(f0, nf);
						vy_mat.middleCols(f0, nf).noalias() = B_eig * cy_mat.middleCols(f0, nf);
					}
				}
				#pragma omp barrier
			}
			else if (tid == 0)
			{
				vx_mat.noalias() = B_eig * cx_mat;
				vy_mat.noalias() = B_eig * cy_mat;
			}
			if (!par_gemm)
			{
				#pragma omp barrier
			}
		}

		// 2. Fused per-particle prefix-sum + separable Catmull-Rom val&grad + suffix-sum
		double ccgx_stack[256], ccgy_stack[256];
		std::vector<double> ccgx_heap, ccgy_heap;
		double *ccgx = ccgx_stack;
		double *ccgy = ccgy_stack;
		if (fc > 256)
		{
			ccgx_heap.resize(fc);
			ccgy_heap.resize(fc);
			ccgx = ccgx_heap.data();
			ccgy = ccgy_heap.data();
		}

		#pragma omp for schedule(static)
		for (int p = 0; p < pc; p++)
		{
			double px = x[2 * p];
			double py = x[2 * p + 1];
			double ep = 0.0;

			for (int f = 0; f < fc; f++)
			{
				double val = 0.0;
				d2Vector g(0.0, 0.0);
				const double qx = cc_pad * (px + perFrameOffsets[f].x);
				const double qy = cc_pad * (py + perFrameOffsets[f].y);

				if (cropOrigins != NULL)
				{
					const int ox = (*cropOrigins)[p][f].x;
					const int oy = (*cropOrigins)[p][f].y;
					if (correlationD != NULL)
					{
						evalCubicValAndGradCroppedT((*correlationD)[p][f], qx, qy, ox, oy, val, g, cropOutOfBounds);
					}
					else
					{
						evalCubicValAndGradCroppedT((*correlationF)[p][f], qx, qy, ox, oy, val, g, cropOutOfBounds);
					}
				}
				else
				{
					if (correlationD != NULL)
					{
						Interpolation::cubicXYValAndGrad((*correlationD)[p][f], qx, qy, val, g, 0, 0, true);
					}
					else
					{
						Interpolation::cubicXYValAndGrad((*correlationF)[p][f], qx, qy, val, g, 0, 0, true);
					}
				}

				ep -= val;
				// Exact stock gp_motion_fit.cpp:254 gradient convention (without * cc_pad)
				ccgx[f] = g.x;
				ccgy[f] = g.y;

				if (has_vel && f < fm1)
				{
					px += vx_mat(p, f);
					py += vy_mat(p, f);
				}
			}

			double sumx = 0.0;
			double sumy = 0.0;
			for (int f = fc - 1; f >= 1; f--)
			{
				sumx += ccgx[f];
				sumy += ccgy[f];
				if (has_vel)
				{
					sx_mat(p, f - 1) = sumx;
					sy_mat(p, f - 1) = sumy;
				}
			}
			sumx += ccgx[0];
			sumy += ccgy[0];

			gradDest[2 * p]     = -sumx;
			gradDest[2 * p + 1] = -sumy;
			e_part[p] = ep;
		}

		// 3. Back-project suffix sums via contiguous Eigen GEMM: G = B^T * S
		if (has_vel)
		{
			if (par_gemm)
			{
				if (tid < gemm_nt)
				{
					const int f0 = (fm1 * tid) / gemm_nt;
					const int f1 = (fm1 * (tid + 1)) / gemm_nt;
					const int nf = f1 - f0;
					if (nf > 0)
					{
						gx_mat.middleCols(f0, nf).noalias() = B_eig.transpose() * sx_mat.middleCols(f0, nf);
						gy_mat.middleCols(f0, nf).noalias() = B_eig.transpose() * sy_mat.middleCols(f0, nf);
					}
				}
			}
			else if (tid == 0)
			{
				gx_mat.noalias() = B_eig.transpose() * sx_mat;
				gy_mat.noalias() = B_eig.transpose() * sy_mat;
			}
		}
	}

	double e_tot = 0.0;
	for (int p = 0; p < pc; p++)
	{
		e_tot += e_part[p];
	}

	// 4. Add velocity and acceleration prior terms
	if (has_vel)
	{

		for (int f = 0; f < fm1; f++)
		{
			const double *gx_col = gx_mat.col(f).data();
			const double *gy_col = gy_mat.col(f).data();
			const double *xf = x.data() + 2 * (pc + dc * f);
			double *gf = gradDest.data() + 2 * (pc + dc * f);

			for (int d = 0; d < dc; d++)
			{
				const double cx = xf[2 * d];
				const double cy = xf[2 * d + 1];
				e_tot += cx * cx + cy * cy;
				gf[2 * d]     = -gx_col[d] + 2.0 * cx;
				gf[2 * d + 1] = -gy_col[d] + 2.0 * cy;
			}
		}

		if (sig_acc_px > 0.0 && fc > 2)
		{
			const double inv_sa2 = 1.0 / (sig_acc_px * sig_acc_px);
			for (int f = 0; f < fc - 2; f++)
			{
				const double *x0 = x.data() + 2 * (pc + dc * f);
				const double *x1 = x.data() + 2 * (pc + dc * (f + 1));
				double *g0 = gradDest.data() + 2 * (pc + dc * f);
				double *g1 = gradDest.data() + 2 * (pc + dc * (f + 1));

				for (int d = 0; d < dc; d++)
				{
					const double dcx = x1[2 * d]     - x0[2 * d];
					const double dcy = x1[2 * d + 1] - x0[2 * d + 1];
					const double w = eigenVals[d] * inv_sa2;
					e_tot += w * (dcx * dcx + dcy * dcy);

					const double wx = 2.0 * w * dcx;
					const double wy = 2.0 * w * dcy;
					g0[2 * d]     -= wx;
					g0[2 * d + 1] -= wy;
					g1[2 * d]     += wx;
					g1[2 * d + 1] += wy;
				}
			}
		}
	}

	return e_tot;
}

double GpMotionFit::f(const std::vector<double> &x) const
{
	std::vector<double> dummy_grad;
	return gradAndValue(x, dummy_grad);
}

double GpMotionFit::f(const std::vector<double> &x, void* tempStorage) const
{
	(void)tempStorage;
	return f(x);
}

void GpMotionFit::grad(const std::vector<double> &x, std::vector<double> &gradDest) const
{
	(void)gradAndValue(x, gradDest);
}

void GpMotionFit::grad(const std::vector<double> &x, std::vector<double> &gradDest, void* tempStorage) const
{
	(void)tempStorage;
	(void)gradAndValue(x, gradDest);
}

void *GpMotionFit::allocateTempStorage() const
{
	return NULL;
}

void GpMotionFit::deallocateTempStorage(void* ts) const
{
	(void)ts;
}

void GpMotionFit::paramsToPos(
		const std::vector<double>& x,
		std::vector<std::vector<d2Vector>>& pos) const
{
	const int fm1 = std::max(0, fc - 1);
	const bool has_vel = (fm1 > 0 && dc > 0);

	if (has_vel)
	{
		for (int f = 0; f < fm1; f++)
		{
			double *cx_col = cx_mat.col(f).data();
			double *cy_col = cy_mat.col(f).data();
			const double *xf = x.data() + 2 * (pc + dc * f);
			for (int d = 0; d < dc; d++)
			{
				cx_col[d] = xf[2 * d];
				cy_col[d] = xf[2 * d + 1];
			}
		}
		vx_mat.noalias() = B_eig * cx_mat;
		vy_mat.noalias() = B_eig * cy_mat;
	}

	const bool use_omp_p = (threads > 1 && pc > 1);
	#pragma omp parallel for schedule(static) num_threads(threads) if(use_omp_p)
	for (int p = 0; p < pc; p++)
	{
		d2Vector pp(x[2 * p], x[2 * p + 1]);
		for (int f = 0; f < fc; f++)
		{
			pos[p][f] = pp;
			if (has_vel && f < fm1)
			{
				pp.x += vx_mat(p, f);
				pp.y += vy_mat(p, f);
			}
		}
	}
}

void GpMotionFit::posToParams(
		const std::vector<std::vector<d2Vector>>& pos,
		std::vector<double>& x) const
{
	const int fm1 = std::max(0, fc - 1);
	x.resize(2 * (pc + dc * fm1));

	for (int p = 0; p < pc; p++)
	{
		x[2 * p]     = pos[p][0].x;
		x[2 * p + 1] = pos[p][0].y;
	}

	if (fm1 > 0 && dc > 0)
	{
		for (int f = 0; f < fm1; f++)
		{
			for (int p = 0; p < pc; p++)
			{
				vx_mat(p, f) = pos[p][f + 1].x - pos[p][f].x;
				vy_mat(p, f) = pos[p][f + 1].y - pos[p][f].y;
			}
		}

		gx_mat.noalias() = B_eig.transpose() * vx_mat;
		gy_mat.noalias() = B_eig.transpose() * vy_mat;

		for (int f = 0; f < fm1; f++)
		{
			double *xf = x.data() + 2 * (pc + dc * f);
			for (int d = 0; d < dc; d++)
			{
				xf[2 * d]     = gx_mat(d, f) / eigenVals[d];
				xf[2 * d + 1] = gy_mat(d, f) / eigenVals[d];
			}
		}
	}
}
