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

#include "tilt_helper.h"

#include <src/jaz/gravis/t2Matrix.h>
#include <src/jaz/gravis/t4Matrix.h>
#include <src/jaz/optimization/nelder_mead.h>

#include <src/jaz/math/Zernike.h>

using namespace gravis;

void TiltHelper::updateTiltShift(
        const Image<Complex> &prediction,
        const Image<Complex> &observation,
        CTF& ctf, double angpix,
        Image<Complex>& xyDest,
        Image<RFLOAT>& wDest,
		bool do_ctf_padding)
{
    Image<RFLOAT> ctfImg(prediction.data.xdim, prediction.data.ydim);
    updateTiltShift(prediction, observation, ctf, angpix, xyDest, wDest, ctfImg, do_ctf_padding);
}

void TiltHelper::updateTiltShift(
        const Image<Complex> &prediction,
        const Image<Complex> &observation,
        CTF& ctf, double angpix,
        Image<Complex>& xyDest,
        Image<RFLOAT>& wDest,
        Image<RFLOAT>& ctfImg,
		bool do_ctf_padding)
{
    const long w = prediction.data.xdim;
    const long h = prediction.data.ydim;

    if (ctfImg.data.xdim != w || ctfImg.data.ydim != h)
    {
        ctfImg.data.resizeNoCp(1, 1, h, w);
    }

	ctf.getFftwImage(ctfImg(), h, h, angpix, false, false, false, true, do_ctf_padding);

    const size_t n2d = static_cast<size_t>(h) * static_cast<size_t>(w);
    const Complex *predPtr = MULTIDIM_ARRAY(prediction.data);
    const Complex *obsPtr  = MULTIDIM_ARRAY(observation.data);
    const RFLOAT  *ctfPtr  = MULTIDIM_ARRAY(ctfImg.data);
    Complex *xyPtr = MULTIDIM_ARRAY(xyDest.data);
    RFLOAT  *wPtr  = MULTIDIM_ARRAY(wDest.data);

    for (size_t i = 0; i < n2d; i++)
    {
        const Complex vx = predPtr[i];
        const Complex vy = obsPtr[i];
        const RFLOAT c = ctfPtr[i];

        xyPtr[i].real += c * (vx.real * vy.real + vx.imag * vy.imag);
        xyPtr[i].imag += c * (vx.real * vy.imag - vx.imag * vy.real);
        wPtr[i]       += c * c * (vx.real * vx.real + vx.imag * vx.imag);
    }
}

void TiltHelper::updateTiltShiftPar(
        const Image<Complex> &prediction,
        const Image<Complex> &observation,
        CTF& ctf, double angpix,
        Image<Complex>& xyDest,
        Image<RFLOAT>& wDest,
		bool do_ctf_padding)
{
    const long w = prediction.data.xdim;
    const long h = prediction.data.ydim;

	Image<RFLOAT> ctfImg(w,h);
	ctf.getFftwImage(ctfImg(), h, h, angpix, false, false, false, true, do_ctf_padding);

    #pragma omp parallel for
    for (long y = 0; y < h; y++)
    for (long x = 0; x < w; x++)
    {
        Complex vx = DIRECT_A2D_ELEM(prediction.data, y, x);
        Complex vy = DIRECT_A2D_ELEM(observation.data, y, x);

        RFLOAT c = ctfImg(y,x);

        DIRECT_A2D_ELEM(xyDest.data, y, x) += c * vx.conj() * vy;
        DIRECT_A2D_ELEM(wDest.data, y, x) += c * c * vx.norm();
    }
}

void TiltHelper::fitTiltShift(
		const Image<RFLOAT>& phase,
		const Image<RFLOAT>& weight,
		double Cs, double lambda,
		double angpix, const Matrix2D<RFLOAT>& mag,
		double* shift_x, double* shift_y,
		double* tilt_x, double* tilt_y,
		Image<RFLOAT>* fit)
{
    const long w = phase.data.xdim;
    const long h = phase.data.ydim;

    double axx = 0.0, axy = 0.0, axz = 0.0,//axw == ayz,
                      ayy = 0.0, ayz = 0.0, ayw = 0.0,
                                 azz = 0.0, azw = 0.0,
                                            aww = 0.0;

    double bx = 0.0, by = 0.0, bz = 0.0, bw = 0.0;

    const RFLOAT as = (RFLOAT)h * angpix;
    const double m00 = mag(0,0), m01 = mag(0,1), m10 = mag(1,0), m11 = mag(1,1);

    for (long yi = 0; yi < h; yi++)
    {
        const double y0 = yi < w? yi : ((yi-h));
        for (long xi = 0; xi < w; xi++)
        {
            const double x0 = xi;

            const double x = m00 * x0 + m01 * y0;
            const double y = m10 * x0 + m11 * y0;

        double q = x*x + y*y;

        double v = DIRECT_A2D_ELEM(phase.data, yi, xi);
        double g = DIRECT_A2D_ELEM(weight.data, yi, xi);

        axx += g     * x * x;
        axy += g     * x * y;
        axz += g * q * x * x;

        ayy += g     * y * y;
        ayz += g * q * x * y;
        ayw += g * q * y * y;

        azz += g * q * q * x * x;
        azw += g * q * q * x * y;

        aww += g * q * q * y * y;

        bx += g * x * v;
        by += g * y * v;
        bz += g * q * x * v;
        bw += g * q * y * v;
        }
    }

    gravis::d4Matrix A;
    gravis::d4Vector b(bx, by, bz, bw);

    A(0,0) = axx;
    A(0,1) = axy;
    A(0,2) = axz;
    A(0,3) = ayz;

    A(1,0) = axy;
    A(1,1) = ayy;
    A(1,2) = ayz;
    A(1,3) = ayw;

    A(2,0) = axz;
    A(2,1) = ayz;
    A(2,2) = azz;
    A(2,3) = azw;

    A(3,0) = ayz;
    A(3,1) = ayw;
    A(3,2) = azw;
    A(3,3) = aww;

    gravis::d4Matrix Ainv = A;
    Ainv.invert();

    gravis::d4Vector opt = Ainv * b;

    //std::cout << opt[0] << ", " << opt[1] << ", " << opt[2] << ", " << opt[3] << "\n";

    *shift_x = opt[0];
    *shift_y = opt[1];

    *tilt_x = -opt[2]*180.0/(0.360 * Cs * 10000000 * lambda * lambda * 3.141592654);
    *tilt_y = -opt[3]*180.0/(0.360 * Cs * 10000000 * lambda * lambda * 3.141592654);

    /*destA = gravis::d2Vector(opt[0], opt[1]).length();
    destPhiA = (180.0/3.1416)*std::atan2(opt[1], opt[0]);

    destB = gravis::d2Vector(opt[2], opt[3]).length();
    destPhiB = (180.0/3.1416)*std::atan2(opt[3], opt[2]);

    std::cout << "linear: " << destA << " @ " << destPhiA << "°\n";
    std::cout << "cubic:  " << destB << " @ " << destPhiB << "°\n";
    std::cout << "    =  -" << destB << " @ " << (destPhiB + 180.0) << "°\n";*/

    //std::cout << "tilt_x = " << *tilt_x << "\n";
    //std::cout << "tilt_y = " << *tilt_y << "\n";

    if (fit != 0)
    {
        *fit = Image<RFLOAT>(w,h);
        drawPhaseShift(opt[0], opt[1], opt[2], opt[3], w, h, as, mag, fit);
    }
}

void TiltHelper::optimizeTilt(
    const Image<Complex> &xy,
    const Image<RFLOAT> &weight,
    double Cs, double lambda,
	double angpix, const Matrix2D<RFLOAT>& mag,
    bool L1,
    double shift0_x, double shift0_y,
    double tilt0_x, double tilt0_y,
    double *shift_x, double *shift_y,
    double *tilt_x, double *tilt_y,
    Image<RFLOAT> *fit)
{
    TiltOptimization prob(xy, weight, angpix, mag, L1, false);

    double scale = 180.0/(0.360 * Cs * 10000000 * lambda * lambda * 3.141592654);

    std::vector<double> initial{shift0_x, shift0_y, -tilt0_x/scale, -tilt0_y/scale};

    std::vector<double> opt = NelderMead::optimize(
                initial, prob, 0.01, 0.000001, 100000,
                1.0, 2.0, 0.5, 0.5, false);

    *shift_x = opt[0];
    *shift_y = opt[1];

    *tilt_x = -opt[2]*scale;
    *tilt_y = -opt[3]*scale;

    //std::cout << opt[0] << ", " << opt[1] << ", " << opt[2] << ", " << opt[3] << "\n";
    //std::cout << "tilt_x = " << *tilt_x << "\n";
    //std::cout << "tilt_y = " << *tilt_y << "\n";

    if (fit != 0)
    {
        const int w = xy.data.xdim;
        const int h = xy.data.ydim;
        const RFLOAT as = (RFLOAT)h * angpix;

        *fit = Image<RFLOAT>(w,h);
        drawPhaseShift(opt[0], opt[1], opt[2], opt[3], w, h, as, mag, fit);
	}
}

std::vector<double> TiltHelper::fitOddZernike(
	const Image<Complex>& xy,
	const Image<RFLOAT>& weight,
	double angpix, const Matrix2D<RFLOAT>& mag,
	int n_max,
	Image<RFLOAT>* fit)
{
	const int w = xy.data.xdim;
	const int h = xy.data.ydim;
	const int cc = Zernike::numberOfOddCoeffs(n_max);

	std::vector<Image<RFLOAT>> basis = TiltHelper::computeOddZernike(h, angpix, mag, n_max);

	std::vector<double> out = fitBasisLin(xy, weight, basis);

	if (fit != 0)
	{
		*fit = Image<RFLOAT>(w,h);

		for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			for (int c = 0; c < cc; c++)
			{
				(*fit)(y,x) += out[c] * basis[c](y,x);
			}
		}
	}

	return out;
}

std::vector<double> TiltHelper::optimiseOddZernike(
	const Image<Complex> &xy,
	const Image<RFLOAT> &weight,
	double angpix, const Matrix2D<RFLOAT>& mag, int n_max,
	const std::vector<double> &coeffs,
	Image<RFLOAT> *fit)
{
	const int w = xy.data.xdim;
	const int h = xy.data.ydim;
	const int cc = Zernike::numberOfOddCoeffs(n_max);

	std::vector<Image<RFLOAT>> basis = computeOddZernike(h, angpix, mag, n_max);

	std::vector<double> opt = optimiseBasis(xy, weight, basis, coeffs);

	if (fit != 0)
	{
		*fit = Image<RFLOAT>(w,h);

		for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			for (int c = 0; c < cc; c++)
			{
				(*fit)(y,x) += opt[c] * basis[c](y,x);
			}
		}
	}

	return opt;
}

std::vector<Image<RFLOAT> > TiltHelper::computeOddZernike(
		int s, double angpix, const Matrix2D<RFLOAT>& mag, int n_max)
{
	const int cc = Zernike::numberOfOddCoeffs(n_max);
	const double as = (double)s * angpix;
	const int sh = s/2 + 1;
	const double m00 = mag(0,0), m01 = mag(0,1), m10 = mag(1,0), m11 = mag(1,1);

	std::vector<Image<RFLOAT>> basis(cc);

	for (int c = 0; c < cc; c++)
	{
		basis[c] = Image<RFLOAT>(sh,s);

		int m, n;

		Zernike::oddIndexToMN(c, m, n);

		for (int y = 0; y < s; y++)
		{
			const double yy0 = y < sh-1? y/as : (y-s)/as;
			for (int x = 0; x < sh; x++)
			{
				const double xx0 = x/as;

				const double xx = m00 * xx0 + m01 * yy0;
				const double yy = m10 * xx0 + m11 * yy0;

				basis[c](y,x) = Zernike::Z_cart(m, n, xx, yy);
			}
		}
	}

	return basis;
}

Image<RFLOAT> TiltHelper::plotOddZernike(
		const std::vector<double>& coeffs,
		int s, double angpix, const Matrix2D<RFLOAT>& mag)
{
	Image<RFLOAT> out(s,s);

	const double as = (double)s * angpix;
	const double m00 = mag(0,0), m01 = mag(0,1), m10 = mag(1,0), m11 = mag(1,1);

	for (int y = 0; y < s; y++)
	for (int x = 0; x < s; x++)
	{
		const double xx0 = (x - s/2) / as;
		const double yy0 = (y - s/2) / as;

		const double xx = m00 * xx0 + m01 * yy0;
		const double yy = m10 * xx0 + m11 * yy0;

		for (int c = 0; c < coeffs.size(); c++)
		{
			int m, n;
			Zernike::oddIndexToMN(c, m, n);

			out(y,x) += coeffs[c] * Zernike::Z_cart(m, n, xx, yy);
		}
	}

	return out;
}

Image<RFLOAT> TiltHelper::plotTilt(
		double tx, double ty, int s,
		double angpix, const Matrix2D<RFLOAT>& mag,
		double Cs, double lambda)
{
	Image<RFLOAT> out(s,s);

	/*double boxsize = angpix * s;
    double factor = 0.360 * Cs * 10000000 * lambda * lambda / (boxsize * boxsize * boxsize);*/

	const double scale = Cs * 20000 * lambda * lambda * 3.141592654;
	const double as = (double)s * angpix;
	const double m00 = mag(0,0), m01 = mag(0,1), m10 = mag(1,0), m11 = mag(1,1);

	for (int y = 0; y < s; y++)
	for (int x = 0; x < s; x++)
	{
		const double xx0 = (x - s/2) / as;
		const double yy0 = (y - s/2) / as;

		const double xx = m00 * xx0 + m01 * yy0;
		const double yy = m10 * xx0 + m11 * yy0;

		out(y,x) = scale * (xx*xx + yy*yy) * (xx*tx + yy*ty);
	}

	return out;
}


std::vector<double> TiltHelper::fitEvenZernike(
		const Image<RFLOAT>& phase,
		const Image<RFLOAT>& weight,
		double angpix, const Matrix2D<RFLOAT>& mag, int n_max,
		Image<RFLOAT>* fit)
{
	const int w = phase.data.xdim;
	const int h = phase.data.ydim;
	const int cc = Zernike::numberOfEvenCoeffs(n_max);

	std::vector<Image<RFLOAT>> basis = computeEvenZernike(h, angpix, mag, n_max);

	std::vector<double> out = fitBasisLin(phase, weight, basis);

	if (fit != 0)
	{
		*fit = Image<RFLOAT>(w,h);

		for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			for (int c = 0; c < cc; c++)
			{
				(*fit)(y,x) += out[c] * basis[c](y,x);
			}
		}
	}

	return out;
}

std::vector<double> TiltHelper::optimiseEvenZernike(
	const Image<Complex>& xy,
	const Image<RFLOAT>& weight,
	double angpix, const Matrix2D<RFLOAT>& mag, int n_max,
	const std::vector<double>& coeffs,
	Image<RFLOAT>* fit)
{
	const int w = xy.data.xdim;
	const int h = xy.data.ydim;
	const int cc = Zernike::numberOfEvenCoeffs(n_max);

	std::vector<Image<RFLOAT>> basis = computeEvenZernike(h, angpix, mag, n_max);

	std::vector<double> opt = optimiseBasis(xy, weight, basis, coeffs);

	if (fit != 0)
	{
		*fit = Image<RFLOAT>(w,h);

		for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			for (int c = 0; c < cc; c++)
			{
				(*fit)(y,x) += opt[c] * basis[c](y,x);
			}
		}
	}

	return opt;
}

std::vector<double> TiltHelper::optimiseEvenZernike(
	const Image<Complex>& xy,
	const Image<RFLOAT>& weight0,
	const Image<RFLOAT>& Axx,
	const Image<RFLOAT>& Axy,
	const Image<RFLOAT>& Ayy,
	double angpix, const Matrix2D<RFLOAT>& mag, int n_max,
	const std::vector<double>& coeffs,
	Image<RFLOAT>* fit)
{
	const int w = xy.data.xdim;
	const int h = xy.data.ydim;
	const int cc = Zernike::numberOfEvenCoeffs(n_max);

	std::vector<Image<RFLOAT>> basis = computeEvenZernike(h, angpix, mag, n_max);

	std::vector<double> opt = optimiseBasis(xy, weight0, Axx, Axy, Ayy, basis, coeffs);

	if (fit != 0)
	{
		*fit = Image<RFLOAT>(w,h);

		for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			for (int c = 0; c < cc; c++)
			{
				(*fit)(y,x) += opt[c] * basis[c](y,x);
			}
		}
	}

	return opt;
}

std::vector<Image<RFLOAT> > TiltHelper::computeEvenZernike(
		int s, double angpix, const Matrix2D<RFLOAT>& mag, int n_max)
{
	const int cc = Zernike::numberOfEvenCoeffs(n_max);
	const double as = (double)s * angpix;
	const int sh = s/2 + 1;
	const double m00 = mag(0,0), m01 = mag(0,1), m10 = mag(1,0), m11 = mag(1,1);

	std::vector<Image<RFLOAT>> basis(cc);

	for (int c = 0; c < cc; c++)
	{
		basis[c] = Image<RFLOAT>(sh,s);

		int m, n;

		Zernike::evenIndexToMN(c, m, n);

		for (int y = 0; y < s; y++)
		{
			const double yy0 = y < sh-1? y/as : (y-s)/as;
			for (int x = 0; x < sh; x++)
			{
				const double xx0 = x/as;

				const double xx = m00 * xx0 + m01 * yy0;
				const double yy = m10 * xx0 + m11 * yy0;

				basis[c](y,x) = Zernike::Z_cart(m, n, xx, yy);
			}
		}
	}

	return basis;
}

void TiltHelper::extractTilt(
	std::vector<double>& oddZernikeCoeffs,
	double& tilt_x, double& tilt_y,
	double Cs, double lambda)
{
	if (oddZernikeCoeffs.size() <= 5)
		oddZernikeCoeffs.resize(5, 0);

	const double scale = Cs * 20000 * lambda * lambda * 3.141592654;

	const double Z3x = oddZernikeCoeffs[4];
	const double Z3y = oddZernikeCoeffs[3];

	// p = Z1x x + Z3x (3r² - 2) x
	//   = (Z1x - 2 Z3x) x + 3 Z3x r² x
	//   = Z1x' x - tx r² x

	oddZernikeCoeffs[4] = 0.0;
	oddZernikeCoeffs[3] = 0.0;

	oddZernikeCoeffs[1] -= 2.0 * Z3x;
	oddZernikeCoeffs[0] -= 2.0 * Z3y;

	tilt_x = -3.0 * Z3x / scale;
	tilt_y = -3.0 * Z3y / scale;
}

void TiltHelper::insertTilt(
	std::vector<double>& oddZernikeCoeffs,
	double tilt_x, double tilt_y,
	double Cs, double lambda)
{
	if (oddZernikeCoeffs.size() <= 5)
		oddZernikeCoeffs.resize(5, 0);

	const double scale = Cs * 20000 * lambda * lambda * 3.141592654;
	const double Z3x = -scale * tilt_x / 3.0;
	const double Z3y = -scale * tilt_y / 3.0;

	oddZernikeCoeffs[1] += 2.0 * Z3x;
	oddZernikeCoeffs[0] += 2.0 * Z3y;

	oddZernikeCoeffs[4] += Z3x;
	oddZernikeCoeffs[3] += Z3y;
}

std::vector<double> TiltHelper::fitBasisLin(
	const Image<Complex>& xy,
	const Image<RFLOAT>& weight,
	const std::vector<Image<RFLOAT>>& basis)
{
	const int w = xy.data.xdim;
	const int h = xy.data.ydim;

	Image<RFLOAT> phase(w,h);

	for (int y = 0; y < h; y++)
	for (int x = 0; x < w; x++)
	{
		phase(y,x) = xy(y,x).arg();
	}

	return fitBasisLin(phase, weight, basis);
}

std::vector<double> TiltHelper::fitBasisLin(
	const Image<RFLOAT>& phase,
	const Image<RFLOAT>& weight,
	const std::vector<Image<RFLOAT>>& basis)
{
	const int cc = basis.size();
	const int w = phase.data.xdim;
	const int h = phase.data.ydim;

	// Accumulate and solve the normal equations in double precision even under DoublePrec_CPU=OFF
	// because low-frequency Zernike Gram matrices are ill-conditioned in FP32 (P4A-07).
	Matrix2D<double> A(cc,cc);
	Matrix1D<double> b(cc);

	for (int c1 = 0; c1 < cc; c1++)
	{
		for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			b(c1) += static_cast<double>(weight(y,x)) * static_cast<double>(basis[c1](y,x)) * static_cast<double>(phase(y,x));
		}

		for (int c2 = c1; c2 < cc; c2++)
		{
			for (int y = 0; y < h; y++)
			for (int x = 0; x < w; x++)
			{
				A(c1,c2) += static_cast<double>(weight(y,x)) * static_cast<double>(basis[c1](y,x)) * static_cast<double>(basis[c2](y,x));
			}
		}

		for (int c2 = 0; c2 < c1; c2++)
		{
			A(c1,c2) = A(c2,c1);
		}
	}

	const RFLOAT tol = static_cast<RFLOAT>(1e-20);
	Matrix1D<RFLOAT> x(cc);
	solve(A, b, x, tol);

	std::vector<double> out(cc);

	for (int c = 0; c < cc; c++)
	{
		out[c] = static_cast<double>(x(c));
	}

	return out;
}

std::vector<double> TiltHelper::optimiseBasis(
		const Image<Complex>& xy,
		const Image<RFLOAT>& weight,
		const std::vector<Image<RFLOAT>>& basis,
		const std::vector<double>& initial)
{
	BasisOptimisation prob(xy, weight, basis, false);

	std::vector<double> opt = NelderMead::optimize(
		initial, prob, 0.01, 0.000001, 100000, 1.0, 2.0, 0.5, 0.5, false);

	return opt;
}

std::vector<double> TiltHelper::optimiseBasis(
		const Image<Complex>& xy,
		const Image<RFLOAT>& weight0,
		const Image<RFLOAT>& Axx,
		const Image<RFLOAT>& Axy,
		const Image<RFLOAT>& Ayy,
		const std::vector<Image<RFLOAT>>& basis,
		const std::vector<double>& initial)
{
	AnisoBasisOptimisation prob(xy, weight0, Axx, Axy, Ayy, basis, false);

	std::vector<double> opt = NelderMead::optimize(
		initial, prob, 0.01, 0.000001, 100000, 1.0, 2.0, 0.5, 0.5, false);

	return opt;
}

void TiltHelper::optimizeAnisoTilt(
    const Image<Complex> &xy,
    const Image<RFLOAT> &weight,
    double Cs, double lambda,
	double angpix, const Matrix2D<RFLOAT>& mag,
    bool L1,
    double shift0_x, double shift0_y,
    double tilt0_x, double tilt0_y,
    double *shift_x, double *shift_y,
    double *tilt_x, double *tilt_y,
    double* tilt_xx, double* tilt_xy, double* tilt_yy,
    Image<RFLOAT> *fit)
{
    TiltOptimization prob(xy, weight, angpix, mag, L1, true);

    double scale = 180.0/(0.360 * Cs * 10000000 * lambda * lambda * 3.141592654);

    std::vector<double> initial{shift0_x, shift0_y, -tilt0_x/scale, -tilt0_y/scale, 0.0, 1.0};

    std::vector<double> opt = NelderMead::optimize(
                initial, prob, 0.01, 0.000001, 100000,
                1.0, 2.0, 0.5, 0.5, false);

    *shift_x = opt[0];
    *shift_y = opt[1];

    *tilt_x = -opt[2]*scale;
    *tilt_y = -opt[3]*scale;

    *tilt_xx = 1.0;
    *tilt_xy = opt[4];
    *tilt_yy = opt[5];

    std::cout << opt[0] << ", " << opt[1] << ", " << opt[2]
        << ", " << opt[3] << ", " << opt[4] << ", " << opt[5] << "\n";

    std::cout << "tilt_x = " << *tilt_x << "\n";
    std::cout << "tilt_y = " << *tilt_y << "\n";
    std::cout << "tilt_xx = " << *tilt_xx << "\n";
    std::cout << "tilt_xy = " << *tilt_xy << "\n";
    std::cout << "tilt_yy = " << *tilt_yy << "\n";

    if (fit != 0)
    {
        const int w = xy.data.xdim;
        const int h = xy.data.ydim;
        const RFLOAT as = (RFLOAT)h * angpix;

        *fit = Image<RFLOAT>(w,h);
        drawPhaseShift(opt[0], opt[1], opt[2], opt[3], 1.0, opt[4], opt[5], w, h, as, mag, fit);
    }
}

void TiltHelper::drawPhaseShift(
        double shift_x, double shift_y,
        double tilt_x, double tilt_y,
        int w, int h, double as,
        const Matrix2D<RFLOAT>& mag,
        Image<RFLOAT> *tgt)
{
	const double m00 = mag(0,0), m01 = mag(0,1), m10 = mag(1,0), m11 = mag(1,1);
	for (long yi = 0; yi < h; yi++)
    for (long xi = 0; xi < w; xi++)
    {
        const double x0 = xi;
        const double y0 = yi < w? yi : yi-h;

		const double x = (m00 * x0 + m01 * y0) / as;
		const double y = (m10 * x0 + m11 * y0) / as;

		const double q = x*x + y*y;

        DIRECT_A2D_ELEM(tgt->data, yi, xi) = x * shift_x + y * shift_y + q * x * tilt_x + q * y * tilt_y;
    }
}

void TiltHelper::drawPhaseShift(
        double shift_x, double shift_y,
        double tilt_x, double tilt_y,
        double tilt_xx, double tilt_xy, double tilt_yy,
        int w, int h, double as,
        const Matrix2D<RFLOAT>& mag,
        Image<RFLOAT> *tgt)
{
	const double m00 = mag(0,0), m01 = mag(0,1), m10 = mag(1,0), m11 = mag(1,1);
    for (long yi = 0; yi < h; yi++)
    for (long xi = 0; xi < w; xi++)
    {
		const double x0 = xi;
        const double y0 = yi < w? yi : yi-h;

        const double x = (m00 * x0 + m01 * y0) / as;
		const double y = (m10 * x0 + m11 * y0) / as;

        const double q = tilt_xx * x * x + 2.0 * tilt_xy * x * y + tilt_yy * y * y;

        DIRECT_A2D_ELEM(tgt->data, yi, xi) = x * shift_x + y * shift_y + q * x * tilt_x + q * y * tilt_y;
    }
}

TiltOptimization::TiltOptimization(
	const Image<Complex> &xy,
    const Image<RFLOAT> &weight,
	double angpix, const Matrix2D<RFLOAT> &mag,
	bool L1, bool anisotropic)
:
	xy(xy),
	weight(weight),
	angpix(angpix),
	mag(mag),
	L1(L1),
	anisotropic(anisotropic)
{
    const int w = xy.data.xdim;
    const int h = xy.data.ydim;
    const double as = (double)h * angpix;
    const double m00 = mag(0,0), m01 = mag(0,1), m10 = mag(1,0), m11 = mag(1,1);

    size_t n_act = 0;
    for (long yi = 0; yi < h; yi++)
    for (long xi = 0; xi < w; xi++)
        if (weight(yi, xi) != 0.0) n_act++;

    p_xd.reserve(n_act);
    p_yd.reserve(n_act);
    p_rr.reserve(n_act);
    p_xy_re.reserve(n_act);
    p_xy_im.reserve(n_act);
    p_w.reserve(n_act);

    for (long yi = 0; yi < h; yi++)
    {
        // Exact Nyquist convention preserved: yi < w ? yi/as : (yi - h)/as
        const double yd0 = yi < w? yi/as : (yi-h)/as;
        for (long xi = 0; xi < w; xi++)
        {
            const double wg = weight(yi, xi);
            if (wg == 0.0) continue;

            const double xd0 = xi/as;
            const double xd = m00 * xd0 + m01 * yd0;
            const double yd = m10 * xd0 + m11 * yd0;
            const Complex z = xy(yi, xi);

            p_xd.push_back(xd);
            p_yd.push_back(yd);
            p_rr.push_back(xd * xd + yd * yd);
            p_xy_re.push_back(z.real);
            p_xy_im.push_back(z.imag);
            p_w.push_back(wg);
        }
    }
}

double TiltOptimization::f(const std::vector<double> &x, void* tempStorage) const
{
    double out = 0.0;
    const size_t n = p_w.size();
    const double *xd_a = p_xd.data();
    const double *yd_a = p_yd.data();
    const double *rr_a = p_rr.data();
    const double *zr_a = p_xy_re.data();
    const double *zi_a = p_xy_im.data();
    const double *w_a  = p_w.data();

    const double x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];

    if (!anisotropic)
    {
        if (!L1)
        {
            for (size_t k = 0; k < n; k++)
            {
                const double xd = xd_a[k];
                const double yd = yd_a[k];
                const double rr = rr_a[k];
                const double phi = x0*xd + x1*yd + rr*x2*xd + rr*x3*yd;
                double sp, cp;
                SINCOS(phi, &sp, &cp);
                const double dr = zr_a[k] - cp;
                const double di = zi_a[k] - sp;
                out += w_a[k] * (dr * dr + di * di);
            }
        }
        else
        {
            for (size_t k = 0; k < n; k++)
            {
                const double xd = xd_a[k];
                const double yd = yd_a[k];
                const double rr = rr_a[k];
                const double phi = x0*xd + x1*yd + rr*x2*xd + rr*x3*yd;
                double sp, cp;
                SINCOS(phi, &sp, &cp);
                const double dr = zr_a[k] - cp;
                const double di = zi_a[k] - sp;
                out += w_a[k] * sqrt(dr * dr + di * di);
            }
        }
    }
    else
    {
        const double x4 = x[4], x5 = x[5];
        for (size_t k = 0; k < n; k++)
        {
            const double xd = xd_a[k];
            const double yd = yd_a[k];
            const double rr = xd*xd + 2.0*x4*xd*yd + x5*yd*yd;
            const double phi = x0*xd + x1*yd + rr*x2*xd + rr*x3*yd;
            double sp, cp;
            SINCOS(phi, &sp, &cp);
            const double dr = zr_a[k] - cp;
            const double di = zi_a[k] - sp;
            const double e = dr * dr + di * di;
            out += L1 ? (w_a[k] * sqrt(e)) : (w_a[k] * e);
        }
    }

    return out;
}


BasisOptimisation::BasisOptimisation(
		const Image<Complex> &xy,
		const Image<RFLOAT> &weight,
		const std::vector<Image<RFLOAT> > &basis,
		bool L1)
:	w(xy.data.xdim),
	h(xy.data.ydim),
	cc(basis.size()),
	xy(xy),
	weight(weight),
	basis(basis),
	L1(L1)
{
	size_t n_act = 0;
	for (int y = 0; y < h; y++)
	for (int x = 0; x < w; x++)
		if (weight(y, x) != 0.0) n_act++;

	p_w.reserve(n_act);
	p_xy_re.reserve(n_act);
	p_xy_im.reserve(n_act);
	p_basis.reserve(n_act * static_cast<size_t>(cc));

	for (int y = 0; y < h; y++)
	for (int x = 0; x < w; x++)
	{
		const double wg = weight(y, x);
		if (wg == 0.0) continue;

		const Complex z = xy(y, x);
		p_w.push_back(wg);
		p_xy_re.push_back(z.real);
		p_xy_im.push_back(z.imag);
		for (int c = 0; c < cc; c++)
		{
			p_basis.push_back(basis[c](y, x));
		}
	}
}

double BasisOptimisation::f(const std::vector<double> &x, void *tempStorage) const
{
	(void)tempStorage;
	const size_t n = p_w.size();
	const double *w_a  = p_w.data();
	const double *zr_a = p_xy_re.data();
	const double *zi_a = p_xy_im.data();
	const double *b_a  = p_basis.data();
	const double *x_a  = x.data();

	double sum = 0.0;
	for (size_t k = 0; k < n; k++)
	{
		const double *brow = b_a + k * static_cast<size_t>(cc);
		double phase = 0.0;
		for (int c = 0; c < cc; c++)
		{
			phase += x_a[c] * brow[c];
		}
		double sp, cp;
		SINCOS(phase, &sp, &cp);
		const double dr = cp - zr_a[k];
		const double di = sp - zi_a[k];
		sum += w_a[k] * (dr * dr + di * di);
	}

	return sum;
}

void *BasisOptimisation::allocateTempStorage() const
{
	return nullptr;
}

void BasisOptimisation::deallocateTempStorage(void *ts) const
{
	(void)ts;
}

AnisoBasisOptimisation::AnisoBasisOptimisation(
		const Image<Complex> &xy,
		const Image<RFLOAT> &weight0,
		const Image<RFLOAT>& Axx,
		const Image<RFLOAT>& Axy,
		const Image<RFLOAT>& Ayy,
		const std::vector<Image<RFLOAT> > &basis,
		bool L1)
:	w(xy.data.xdim),
	h(xy.data.ydim),
	cc(basis.size()),
	xy(xy),
	weight0(weight0),
	Axx(Axx),
	Axy(Axy),
	Ayy(Ayy),
	basis(basis),
	L1(L1)
{
	size_t n_act = 0;
	for (int y = 0; y < h; y++)
	for (int x = 0; x < w; x++)
		if (weight0(y, x) != 0.0) n_act++;

	p_w0.reserve(n_act);
	p_Axx.reserve(n_act);
	p_Axy.reserve(n_act);
	p_Ayy.reserve(n_act);
	p_xy_re.reserve(n_act);
	p_xy_im.reserve(n_act);
	p_basis.reserve(n_act * static_cast<size_t>(cc));

	for (int y = 0; y < h; y++)
	for (int x = 0; x < w; x++)
	{
		const double w0 = weight0(y, x);
		if (w0 == 0.0) continue;

		const Complex z = xy(y, x);
		p_w0.push_back(w0);
		p_Axx.push_back(Axx(y, x));
		p_Axy.push_back(Axy(y, x));
		p_Ayy.push_back(Ayy(y, x));
		p_xy_re.push_back(z.real);
		p_xy_im.push_back(z.imag);
		for (int c = 0; c < cc; c++)
		{
			p_basis.push_back(basis[c](y, x));
		}
	}
}

double AnisoBasisOptimisation::f(const std::vector<double> &x, void *tempStorage) const
{
	(void)tempStorage;
	const size_t n = p_w0.size();
	const double *w0_a  = p_w0.data();
	const double *axx_a = p_Axx.data();
	const double *axy_a = p_Axy.data();
	const double *ayy_a = p_Ayy.data();
	const double *zr_a  = p_xy_re.data();
	const double *zi_a  = p_xy_im.data();
	const double *b_a   = p_basis.data();
	const double *x_a   = x.data();

	double sum = 0.0;
	for (size_t k = 0; k < n; k++)
	{
		const double *brow = b_a + k * static_cast<size_t>(cc);
		double phase = 0.0;
		for (int c = 0; c < cc; c++)
		{
			phase += x_a[c] * brow[c];
		}
		double sp, cp;
		SINCOS(phase, &sp, &cp);
		const double ex = cp - zr_a[k];
		const double ey = sp - zi_a[k];
		sum += w0_a[k] * (axx_a[k] * ex * ex + 2.0 * axy_a[k] * ex * ey + ayy_a[k] * ey * ey);
	}

	return sum;
}

void* AnisoBasisOptimisation::allocateTempStorage() const
{
	return nullptr;
}

void AnisoBasisOptimisation::deallocateTempStorage(void *ts) const
{
	(void)ts;
}
