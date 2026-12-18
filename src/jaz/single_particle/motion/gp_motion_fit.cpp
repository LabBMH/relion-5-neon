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
#include <omp.h>

using namespace gravis;

GpMotionFit::GpMotionFit(
		const std::vector<std::vector<Image<double>>>& correlation,
		double cc_pad,
		double sig_vel_px, double sig_div_px, double sig_acc_px,
		int maxDims,
		const std::vector<d2Vector>& positions,
		const std::vector<d2Vector>& perFrameOffsets,
		int threads, bool expKer,
		const GaussianProcess::UnitEigenDecomp* cachedUnitDecomp)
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
	  perFrameOffsets(perFrameOffsets)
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
		const GaussianProcess::UnitEigenDecomp* cachedUnitDecomp)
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
	  perFrameOffsets(perFrameOffsets)
{
	initBasisAndScratch(maxDims, cachedUnitDecomp);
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

	if (pc == 0 || fc == 0)
	{
		return 0.0;
	}

	const bool has_vel = (fm1 > 0 && dc > 0);
	const bool par_gemm = has_vel && (threads > 1) && (fm1 >= 4) && (static_cast<long long>(pc) * dc >= 512LL);

	// 1. Compute per-frame velocities V = B * C via contiguous column-blocked Eigen GEMM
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

		if (par_gemm)
		{
			const int nt = std::min(threads, fm1);
			#pragma omp parallel num_threads(nt)
			{
				const int tid = omp_get_thread_num();
				const int nthr = omp_get_num_threads();
				const int f0 = (fm1 * tid) / nthr;
				const int f1 = (fm1 * (tid + 1)) / nthr;
				const int nf = f1 - f0;
				if (nf > 0)
				{
					vx_mat.middleCols(f0, nf).noalias() = B_eig * cx_mat.middleCols(f0, nf);
					vy_mat.middleCols(f0, nf).noalias() = B_eig * cy_mat.middleCols(f0, nf);
				}
			}
		}
		else
		{
			vx_mat.noalias() = B_eig * cx_mat;
			vy_mat.noalias() = B_eig * cy_mat;
		}
	}

	// 2. Fused per-particle prefix-sum + separable Catmull-Rom val&grad + suffix-sum
	const bool use_omp_p = (threads > 1 && pc > 1);
	#pragma omp parallel num_threads(threads) if(use_omp_p)
	{
		std::vector<double> ccgx(fc), ccgy(fc);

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

				if (correlationD != NULL)
				{
					Interpolation::cubicXYValAndGrad((*correlationD)[p][f], qx, qy, val, g, 0, 0, true);
				}
				else
				{
					Interpolation::cubicXYValAndGrad((*correlationF)[p][f], qx, qy, val, g, 0, 0, true);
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
	}

	double e_tot = 0.0;
	for (int p = 0; p < pc; p++)
	{
		e_tot += e_part[p];
	}

	// 3. Back-project suffix sums via contiguous Eigen GEMM: G = B^T * S, plus priors
	if (has_vel)
	{
		if (par_gemm)
		{
			const int nt = std::min(threads, fm1);
			#pragma omp parallel num_threads(nt)
			{
				const int tid = omp_get_thread_num();
				const int nthr = omp_get_num_threads();
				const int f0 = (fm1 * tid) / nthr;
				const int f1 = (fm1 * (tid + 1)) / nthr;
				const int nf = f1 - f0;
				if (nf > 0)
				{
					gx_mat.middleCols(f0, nf).noalias() = B_eig.transpose() * sx_mat.middleCols(f0, nf);
					gy_mat.middleCols(f0, nf).noalias() = B_eig.transpose() * sy_mat.middleCols(f0, nf);
				}
			}
		}
		else
		{
			gx_mat.noalias() = B_eig.transpose() * sx_mat;
			gy_mat.noalias() = B_eig.transpose() * sy_mat;
		}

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
