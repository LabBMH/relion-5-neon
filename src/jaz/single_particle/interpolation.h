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

#ifndef JAZ_INTERPOLATION_H
#define JAZ_INTERPOLATION_H

#include <cmath>
#include <limits>
#include <src/image.h>
#include <src/fftw.h>
#include <src/jaz/gravis/t2Vector.h>
#include <src/jaz/gravis/t4Matrix.h>

#define INTERPOL_WRAP(i,n) ((i) >= 0 ? (i) % (n) : -(i) % (n) ? (n) - (-(i) % (n)) : 0)

class Interpolation
{
    public:

        static bool isInSlice(const Image<RFLOAT>& img, double x, double y);
        static double getTaperWeight(const Image<RFLOAT>& img, double x, double y, double rx, double ry);

        static double linearXY(const Image<RFLOAT>& img, double x, double y, int n);
        static Complex linear3D(const Image<Complex>& img, double x, double y, double z);
        static Complex linearFFTW3D(const Image<Complex>& img, double x, double y, double z);
        static Complex linearFFTW2D(const Image<Complex>& img, double x, double y);

        template<typename T>
        static gravis::d2Vector quadraticMaxXY(const Image<T>& img, double eps = 1e-25)
        {
            const int w = img.data.xdim;
            const int h = img.data.ydim;

            int xmax = -1, ymax = -1;
            double vmax = 0.0;

            for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                T v = DIRECT_A2D_ELEM(img.data, y, x);

                if (xmax < 0 || v > vmax)
                {
                    vmax = v;
                    xmax = x;
                    ymax = y;
                }
            }

            gravis::d2Vector p(xmax, ymax);

            if (xmax > 0 && xmax < w-1)
            {
                const T vp = DIRECT_A2D_ELEM(img.data, ymax, xmax+1);
                const T vn = DIRECT_A2D_ELEM(img.data, ymax, xmax-1);

                if (std::abs(vp + vn - 2.0*vmax) > eps)
                {
                    p.x -= 0.5 * (vp - vn) / (vp + vn - 2.0*vmax);
                }
            }

            if (xmax > 0 && xmax < w-1)
            {
                const T vp = DIRECT_A2D_ELEM(img.data, ymax+1, xmax);
                const T vn = DIRECT_A2D_ELEM(img.data, ymax-1, xmax);

                if (std::abs(vp + vn - 2.0*vmax) > eps)
                {
                    p.y -= 0.5 * (vp - vn) / (vp + vn - 2.0*vmax);
                }
            }

            return p;
        }

        template<typename T>
        static gravis::d2Vector quadraticMaxWrapXY(
				const Image<T>& img, double eps = 1e-25,
				int wMax = -1, int hMax = -1)
        {
            const int w = img.data.xdim;
            const int h = img.data.ydim;
			
			if (wMax < 0) wMax = w;
			if (hMax < 0) hMax = h;

            int xmax = -1, ymax = -1;
            double vmax = 0.0;

            for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
				if ((x > wMax && w - x > wMax)
				  || y > hMax && h - x > hMax)
				{
					continue;
				}
					
                T v = DIRECT_A2D_ELEM(img.data, y, x);

                if (xmax < 0 || v > vmax)
                {
                    vmax = v;
                    xmax = x;
                    ymax = y;
                }
            }

            gravis::d2Vector p(xmax, ymax);

            {
                const T vp = DIRECT_A2D_ELEM(img.data, ymax, (xmax+1)%w);
                const T vn = DIRECT_A2D_ELEM(img.data, ymax, (xmax-1+w)%w);

                if (std::abs(vp + vn - 2.0*vmax) > eps)
                {
                    p.x -= 0.5 * (vp - vn) / (vp + vn - 2.0*vmax);
                }
            }

            {
                const T vp = DIRECT_A2D_ELEM(img.data, (ymax+1)%w, xmax);
                const T vn = DIRECT_A2D_ELEM(img.data, (ymax-1+w)%w, xmax);

                if (std::abs(vp + vn - 2.0*vmax) > eps)
                {
                    p.y -= 0.5 * (vp - vn) / (vp + vn - 2.0*vmax);
                }
            }

            return p;
        }

        static double cubic1D(double y0, double y1, double y2, double y3, double t);

        static inline int wrapIndexSafe(long long i, int n)
        {
            long long r = i % (long long)n;
            return (int)(r < 0 ? r + n : r);
        }

        static inline int clampIndexSafe(long long i, int n)
        {
            if (i < 0) return 0;
            if (i >= n) return n - 1;
            return (int)i;
        }

        template<typename T>
        static T cubicXY(const Image<T>& img, double x, double y, int z = 0, int n = 0, bool wrap = false)
        {
            if (!std::isfinite(x) || !std::isfinite(y) || std::abs(x) > 1e15 || std::abs(y) > 1e15)
            {
                return (T)std::numeric_limits<double>::quiet_NaN();
            }

            const int w = img.data.xdim;
            const int h = img.data.ydim;

            const double fx_fl = std::floor(x);
            const double fy_fl = std::floor(y);
            const long long xi_ll = (long long)fx_fl;
            const long long yi_ll = (long long)fy_fl;

            const double xf = x - fx_fl;
            const double yf = y - fy_fl;

            int xi_n1, xi, xi_p1, xi_p2;
            int yi_n1, yi, yi_p1, yi_p2;

            if (wrap)
            {
                xi_n1 = wrapIndexSafe(xi_ll - 1, w);
                xi    = wrapIndexSafe(xi_ll,     w);
                xi_p1 = wrapIndexSafe(xi_ll + 1, w);
                xi_p2 = wrapIndexSafe(xi_ll + 2, w);

                yi_n1 = wrapIndexSafe(yi_ll - 1, h);
                yi    = wrapIndexSafe(yi_ll,     h);
                yi_p1 = wrapIndexSafe(yi_ll + 1, h);
                yi_p2 = wrapIndexSafe(yi_ll + 2, h);
            }
            else
            {
                xi_n1 = clampIndexSafe(xi_ll - 1, w);
                xi    = clampIndexSafe(xi_ll,     w);
                xi_p1 = clampIndexSafe(xi_ll + 1, w);
                xi_p2 = clampIndexSafe(xi_ll + 2, w);

                yi_n1 = clampIndexSafe(yi_ll - 1, h);
                yi    = clampIndexSafe(yi_ll,     h);
                yi_p1 = clampIndexSafe(yi_ll + 1, h);
                yi_p2 = clampIndexSafe(yi_ll + 2, h);
            }

            // Separable Catmull-Rom cubic basis weights (exact algebraically with A * V * A^T)
            const double xf2 = xf * xf;
            const double xf3 = xf2 * xf;
            const double wx0 = -0.5 * xf3 +       xf2 - 0.5 * xf;
            const double wx1 =  1.5 * xf3 - 2.5 * xf2 + 1.0;
            const double wx2 = -1.5 * xf3 + 2.0 * xf2 + 0.5 * xf;
            const double wx3 =  0.5 * xf3 - 0.5 * xf2;

            const double yf2 = yf * yf;
            const double yf3 = yf2 * yf;
            const double wy0 = -0.5 * yf3 +       yf2 - 0.5 * yf;
            const double wy1 =  1.5 * yf3 - 2.5 * yf2 + 1.0;
            const double wy2 = -1.5 * yf3 + 2.0 * yf2 + 0.5 * yf;
            const double wy3 =  0.5 * yf3 - 0.5 * yf2;

            const double r0 = wx0 * (double)DIRECT_NZYX_ELEM(img.data, n, z, yi_n1, xi_n1)
                            + wx1 * (double)DIRECT_NZYX_ELEM(img.data, n, z, yi_n1, xi)
                            + wx2 * (double)DIRECT_NZYX_ELEM(img.data, n, z, yi_n1, xi_p1)
                            + wx3 * (double)DIRECT_NZYX_ELEM(img.data, n, z, yi_n1, xi_p2);

            const double r1 = wx0 * (double)DIRECT_NZYX_ELEM(img.data, n, z, yi,    xi_n1)
                            + wx1 * (double)DIRECT_NZYX_ELEM(img.data, n, z, yi,    xi)
                            + wx2 * (double)DIRECT_NZYX_ELEM(img.data, n, z, yi,    xi_p1)
                            + wx3 * (double)DIRECT_NZYX_ELEM(img.data, n, z, yi,    xi_p2);

            const double r2 = wx0 * (double)DIRECT_NZYX_ELEM(img.data, n, z, yi_p1, xi_n1)
                            + wx1 * (double)DIRECT_NZYX_ELEM(img.data, n, z, yi_p1, xi)
                            + wx2 * (double)DIRECT_NZYX_ELEM(img.data, n, z, yi_p1, xi_p1)
                            + wx3 * (double)DIRECT_NZYX_ELEM(img.data, n, z, yi_p1, xi_p2);

            const double r3 = wx0 * (double)DIRECT_NZYX_ELEM(img.data, n, z, yi_p2, xi_n1)
                            + wx1 * (double)DIRECT_NZYX_ELEM(img.data, n, z, yi_p2, xi)
                            + wx2 * (double)DIRECT_NZYX_ELEM(img.data, n, z, yi_p2, xi_p1)
                            + wx3 * (double)DIRECT_NZYX_ELEM(img.data, n, z, yi_p2, xi_p2);

            return (T)(wy0 * r0 + wy1 * r1 + wy2 * r2 + wy3 * r3);
        }

        template<typename T>
        static gravis::t2Vector<T> cubicXYgrad(const Image<T>& img, double x, double y, int z = 0, int n = 0, bool wrap = false)
        {
            double val_unused = 0.0;
            gravis::d2Vector g;
            cubicXYValAndGrad(img, x, y, val_unused, g, z, n, wrap);
            return gravis::t2Vector<T>((T)g.x, (T)g.y);
        }

        template<typename T>
        static void cubicXYValAndGrad(
                const Image<T>& img, double x, double y,
                double& outVal, gravis::d2Vector& outGrad,
                int z = 0, int n = 0, bool wrap = false)
        {
            if (!std::isfinite(x) || !std::isfinite(y) || std::abs(x) > 1e15 || std::abs(y) > 1e15)
            {
                const double nan_v = std::numeric_limits<double>::quiet_NaN();
                outVal = nan_v;
                outGrad.x = nan_v;
                outGrad.y = nan_v;
                return;
            }

            const int w = img.data.xdim;
            const int h = img.data.ydim;

            const double fx_fl = std::floor(x);
            const double fy_fl = std::floor(y);
            const long long xi_ll = (long long)fx_fl;
            const long long yi_ll = (long long)fy_fl;

            const double xf = x - fx_fl;
            const double yf = y - fy_fl;

            int xi_n1, xi, xi_p1, xi_p2;
            int yi_n1, yi, yi_p1, yi_p2;

            if (wrap)
            {
                xi_n1 = wrapIndexSafe(xi_ll - 1, w);
                xi    = wrapIndexSafe(xi_ll,     w);
                xi_p1 = wrapIndexSafe(xi_ll + 1, w);
                xi_p2 = wrapIndexSafe(xi_ll + 2, w);

                yi_n1 = wrapIndexSafe(yi_ll - 1, h);
                yi    = wrapIndexSafe(yi_ll,     h);
                yi_p1 = wrapIndexSafe(yi_ll + 1, h);
                yi_p2 = wrapIndexSafe(yi_ll + 2, h);
            }
            else
            {
                xi_n1 = clampIndexSafe(xi_ll - 1, w);
                xi    = clampIndexSafe(xi_ll,     w);
                xi_p1 = clampIndexSafe(xi_ll + 1, w);
                xi_p2 = clampIndexSafe(xi_ll + 2, w);

                yi_n1 = clampIndexSafe(yi_ll - 1, h);
                yi    = clampIndexSafe(yi_ll,     h);
                yi_p1 = clampIndexSafe(yi_ll + 1, h);
                yi_p2 = clampIndexSafe(yi_ll + 2, h);
            }

            const double xf2 = xf * xf;
            const double xf3 = xf2 * xf;
            const double wx0  = -0.5 * xf3 +       xf2 - 0.5 * xf;
            const double wx1  =  1.5 * xf3 - 2.5 * xf2 + 1.0;
            const double wx2  = -1.5 * xf3 + 2.0 * xf2 + 0.5 * xf;
            const double wx3  =  0.5 * xf3 - 0.5 * xf2;
            const double dwx0 = -1.5 * xf2 + 2.0 * xf - 0.5;
            const double dwx1 =  4.5 * xf2 - 5.0 * xf;
            const double dwx2 = -4.5 * xf2 + 4.0 * xf + 0.5;
            const double dwx3 =  1.5 * xf2 -       xf;

            const double yf2 = yf * yf;
            const double yf3 = yf2 * yf;
            const double wy0  = -0.5 * yf3 +       yf2 - 0.5 * yf;
            const double wy1  =  1.5 * yf3 - 2.5 * yf2 + 1.0;
            const double wy2  = -1.5 * yf3 + 2.0 * yf2 + 0.5 * yf;
            const double wy3  =  0.5 * yf3 - 0.5 * yf2;
            const double dwy0 = -1.5 * yf2 + 2.0 * yf - 0.5;
            const double dwy1 =  4.5 * yf2 - 5.0 * yf;
            const double dwy2 = -4.5 * yf2 + 4.0 * yf + 0.5;
            const double dwy3 =  1.5 * yf2 -       yf;

            const double f00 = (double)DIRECT_NZYX_ELEM(img.data, n, z, yi_n1, xi_n1);
            const double f01 = (double)DIRECT_NZYX_ELEM(img.data, n, z, yi_n1, xi);
            const double f02 = (double)DIRECT_NZYX_ELEM(img.data, n, z, yi_n1, xi_p1);
            const double f03 = (double)DIRECT_NZYX_ELEM(img.data, n, z, yi_n1, xi_p2);

            const double f10 = (double)DIRECT_NZYX_ELEM(img.data, n, z, yi,    xi_n1);
            const double f11 = (double)DIRECT_NZYX_ELEM(img.data, n, z, yi,    xi);
            const double f12 = (double)DIRECT_NZYX_ELEM(img.data, n, z, yi,    xi_p1);
            const double f13 = (double)DIRECT_NZYX_ELEM(img.data, n, z, yi,    xi_p2);

            const double f20 = (double)DIRECT_NZYX_ELEM(img.data, n, z, yi_p1, xi_n1);
            const double f21 = (double)DIRECT_NZYX_ELEM(img.data, n, z, yi_p1, xi);
            const double f22 = (double)DIRECT_NZYX_ELEM(img.data, n, z, yi_p1, xi_p1);
            const double f23 = (double)DIRECT_NZYX_ELEM(img.data, n, z, yi_p1, xi_p2);

            const double f30 = (double)DIRECT_NZYX_ELEM(img.data, n, z, yi_p2, xi_n1);
            const double f31 = (double)DIRECT_NZYX_ELEM(img.data, n, z, yi_p2, xi);
            const double f32 = (double)DIRECT_NZYX_ELEM(img.data, n, z, yi_p2, xi_p1);
            const double f33 = (double)DIRECT_NZYX_ELEM(img.data, n, z, yi_p2, xi_p2);

            const double r0  = wx0  * f00 + wx1  * f01 + wx2  * f02 + wx3  * f03;
            const double r1  = wx0  * f10 + wx1  * f11 + wx2  * f12 + wx3  * f13;
            const double r2  = wx0  * f20 + wx1  * f21 + wx2  * f22 + wx3  * f23;
            const double r3  = wx0  * f30 + wx1  * f31 + wx2  * f32 + wx3  * f33;

            const double dr0 = dwx0 * f00 + dwx1 * f01 + dwx2 * f02 + dwx3 * f03;
            const double dr1 = dwx0 * f10 + dwx1 * f11 + dwx2 * f12 + dwx3 * f13;
            const double dr2 = dwx0 * f20 + dwx1 * f21 + dwx2 * f22 + dwx3 * f23;
            const double dr3 = dwx0 * f30 + dwx1 * f31 + dwx2 * f32 + dwx3 * f33;

            outVal    = wy0  * r0  + wy1  * r1  + wy2  * r2  + wy3  * r3;
            outGrad.x = wy0  * dr0 + wy1  * dr1 + wy2  * dr2 + wy3  * dr3;
            outGrad.y = dwy0 * r0  + dwy1 * r1  + dwy2 * r2  + dwy3 * r3;
        }

        static void test2D();
};

#endif
