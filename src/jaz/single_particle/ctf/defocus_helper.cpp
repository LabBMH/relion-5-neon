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

#include "defocus_helper.h"

#include <src/jaz/single_particle/slice_helper.h>
#include <src/jaz/single_particle/img_proc/filter_helper.h>
#include <src/jaz/single_particle/refinement_helper.h>
#include <src/jaz/optimization/nelder_mead.h>
#include <src/jaz/gravis/t4Matrix.h>

#include <src/projector.h>

using namespace gravis;

RFLOAT DefocusHelper::findDefocus1D(
        const Image<Complex> &prediction,
        const Image<Complex> &observation,
        const Image<RFLOAT>& weight,
        const CTF &ctf0, RFLOAT angpix,
        double *destU, double *destV,
        RFLOAT range, int steps,
        int recDepth, RFLOAT recScale)
{
    const RFLOAT delta = ctf0.DeltafV - ctf0.DeltafU;
    const long w = prediction.data.xdim;
    const long h = prediction.data.ydim;

    // Precompute active pixels (weight != 0) with (P2, OP, u2, gamma0, damp_scale) once
    // across all steps * (recDepth + 1) evaluations.
    const RFLOAT inv_xs = (RFLOAT)1.0 / ((RFLOAT)h * angpix);
    const RFLOAT inv_ys = inv_xs;
    bool hasMag = false;
    RFLOAT m00 = 1.0, m01 = 0.0, m10 = 0.0, m11 = 1.0;
    ctf0.getMagMatrixCoeffs(hasMag, m00, m01, m10, m11);

    ObservationModel *obsModel = ctf0.getObsModel();
    const int og = ctf0.getOpticsGroup();
    const bool hasEvenZernike = (obsModel != 0 && obsModel->hasEvenZernike);
    const BufferedImage<RFLOAT> *gammaOffset = nullptr;
    if (hasEvenZernike)
    {
        gammaOffset = &obsModel->getGammaOffset(og, h);
    }

    const RFLOAT K1 = ctf0.getK1();
    const RFLOAT K2 = ctf0.getK2();
    const RFLOAT K3 = ctf0.getK3();
    const RFLOAT K4 = ctf0.getK4();
    const RFLOAT K5 = ctf0.getK5();
    const RFLOAT K1_Axx = K1 * ctf0.getAxx();
    const RFLOAT K1_2Axy = K1 * (RFLOAT)2.0 * ctf0.getAxy();
    const RFLOAT K1_Ayy = K1 * ctf0.getAyy();
    const RFLOAT gamma_const = -K5 - K3;
    const RFLOAT scale = ctf0.scale;
    const RFLOAT dose = ctf0.dose;

    std::vector<double> p2_vec, op_vec, u2_vec, gamma0_vec, damp_scale_vec;
    p2_vec.reserve(static_cast<size_t>(w) * static_cast<size_t>(h));
    op_vec.reserve(static_cast<size_t>(w) * static_cast<size_t>(h));
    u2_vec.reserve(static_cast<size_t>(w) * static_cast<size_t>(h));
    gamma0_vec.reserve(static_cast<size_t>(w) * static_cast<size_t>(h));
    damp_scale_vec.reserve(static_cast<size_t>(w) * static_cast<size_t>(h));

    double o2_sum = 0.0;
    const long half_y = h / 2;

    for (long y1 = 0; y1 < h; y1++)
    {
        const RFLOAT y_raw = hasEvenZernike
            ? ((y1 <= half_y) ? (y1 * inv_ys) : ((y1 - h) * inv_ys))
            : (((y1 < w) ? y1 : (y1 - h)) * inv_ys);
        const int y0 = hasEvenZernike
            ? static_cast<int>((y1 <= half_y) ? y1 : (gammaOffset->ydim + y1 - h))
            : 0;

        for (long x1 = 0; x1 < w; x1++)
        {
            const double vw = DIRECT_A2D_ELEM(weight.data, y1, x1);
            if (vw == 0.0) continue;

            const Complex vx = DIRECT_A2D_ELEM(prediction.data, y1, x1);
            const Complex vy = DIRECT_A2D_ELEM(observation.data, y1, x1);

            double x = static_cast<double>(x1) * inv_xs;
            double y = y_raw;
            if (hasMag)
            {
                const double xd = m00 * x + m01 * y;
                const double yd = m10 * x + m11 * y;
                x = xd; y = yd;
            }

            const double u2 = x * x + y * y;
            double g0 = K1_Axx * x * x + K1_2Axy * x * y + K1_Ayy * y * y
                      + K2 * (u2 * u2) + gamma_const;
            if (hasEvenZernike)
            {
                g0 += (*gammaOffset)(x1, y0);
            }

            double ds = scale;
            if (dose >= 0.0)
            {
                const double d0 = 0.245 * pow(u2, -0.8325) + 2.81;
                ds *= exp(-0.5 * dose / d0);
            }
            else if (K4 != 0.0)
            {
                ds *= exp(K4 * u2);
            }

            p2_vec.push_back(vw * (vx.real * vx.real + vx.imag * vx.imag));
            op_vec.push_back(vw * (vy.real * vx.real + vy.imag * vx.imag));
            o2_sum += vw * (vy.real * vy.real + vy.imag * vy.imag);
            u2_vec.push_back(u2);
            gamma0_vec.push_back(g0);
            damp_scale_vec.push_back(ds);
        }
    }

    const size_t n_act = p2_vec.size();
    const double *p2_arr = p2_vec.data();
    const double *op_arr = op_vec.data();
    const double *u2_arr = u2_vec.data();
    const double *g0_arr = gamma0_vec.data();
    const double *ds_arr = damp_scale_vec.data();

    double curU = ctf0.DeltafU;
    double curRange = range;
    double topMinErr = std::numeric_limits<double>::max();
    double bestU = ctf0.DeltafU;
    double bestV = ctf0.DeltafV;

    for (int d = 0; d <= recDepth; d++)
    {
        double minErr = std::numeric_limits<double>::max();
        double lvlBestU = curU;
        double lvlBestV = curU + delta;

        for (int s = -steps/2; s <= steps/2; s++)
        {
            const double u = curU + s * curRange / (steps/2);
            const double v = u + delta;
            const double k1_du = -K1 * (u - ctf0.DeltafU);

            double err = o2_sum;
            for (size_t k = 0; k < n_act; k++)
            {
                double vm = -sin(g0_arr[k] + k1_du * u2_arr[k]) * ds_arr[k];
                if (fabs(vm) < 1e-8)
                    vm = SGN(vm) * 1e-8;
                err += vm * (vm * p2_arr[k] - 2.0 * op_arr[k]);
            }

            if (err < minErr)
            {
                minErr = err;
                lvlBestU = u;
                lvlBestV = v;
            }
        }

        if (d == 0) topMinErr = minErr;
        bestU = lvlBestU;
        bestV = lvlBestV;
        curU = bestU;
        curRange /= recScale;
    }

    *destU = bestU;
    *destV = bestV;

    return topMinErr;
}

void DefocusHelper::findAstigmatismNM(
        const Image<Complex> &prediction,
        const Image<Complex> &observation,
        const Image<RFLOAT> &weight,
        const CTF &ctf0, RFLOAT angpix,
        double *destU, double *destV, double *destPhi)
{
    AstigmatismOptimizationAcc opt(prediction, observation, weight, ctf0, false, false, angpix);

    std::vector<double> initial = opt.getInitialParams();

    std::vector<double> params = NelderMead::optimize(initial, opt, 50.0, 1.0, 1000);

    *destU = opt.getU(params);
    *destV = opt.getV(params);
    *destPhi = opt.getPhi(params);
}

void DefocusHelper::findAstigmatismAndPhaseNM(
        const std::vector<Image<Complex>>& prediction,
        const std::vector<Image<Complex>>& observation,
        const Image<RFLOAT> &weight,
        const CTF &ctf0, RFLOAT angpix,
        double *destU, double *destV, double *destPhi, double *destPhase)
{
    AstigmatismOptimizationAcc opt(prediction, observation, weight, ctf0, true, false, angpix);

    std::vector<double> initial = opt.getInitialParams();

    std::vector<double> params = NelderMead::optimize(initial, opt, 5.0, 0.01, 100000);

    *destU = opt.getU(params);
    *destV = opt.getV(params);
    *destPhi = opt.getPhi(params);
    *destPhase = opt.getPhase(params);
}

void DefocusHelper::findAstigmatismPhaseAndCsNM(
        const std::vector<Image<Complex>>& prediction,
        const std::vector<Image<Complex>>& observation,
        const Image<RFLOAT> &weight,
        const CTF &ctf0, RFLOAT angpix,
        double *destU, double *destV, double *destPhi, double *destPhase, double* destCs)
{
    AstigmatismOptimizationAcc opt(prediction, observation, weight, ctf0, true, true, angpix);

    std::vector<double> initial = opt.getInitialParams();

    std::vector<double> params = NelderMead::optimize(initial, opt, 5.0, 0.01, 100000);

    *destU = opt.getU(params);
    *destV = opt.getV(params);
    *destPhi = opt.getPhi(params);
    *destPhase = opt.getPhase(params);
    *destCs = opt.getCs(params);
}

void DefocusHelper::findAstigmatismNM(
        const std::vector<Image<Complex>>& prediction,
        const std::vector<Image<Complex>>& observation,
        const Image<RFLOAT> &weight,
        const CTF &ctf0, RFLOAT angpix,
        double *destU, double *destV, double *destPhi)
{
    AstigmatismOptimizationAcc opt(prediction, observation, weight, ctf0, false, false, angpix);

    std::vector<double> initial = opt.getInitialParams();

    std::vector<double> params = NelderMead::optimize(initial, opt, 50.0, 1.0, 1000);

    *destU = opt.getU(params);
    *destV = opt.getV(params);
    *destPhi = opt.getPhi(params);
}

std::vector<d2Vector> DefocusHelper::diagnoseDefocus(
        const Image<Complex> &prediction,
        const Image<Complex> &observation,
        const Image<RFLOAT> &weight,
        const CTF &ctf0, RFLOAT angpix,
        double range, int steps, int threads)
{
    const RFLOAT delta = ctf0.DeltafV - ctf0.DeltafU;

    std::vector<d2Vector> out(steps);

    #pragma omp parallel for num_threads(threads)
    for (int s = 0; s < steps; s++)
    {
        CTF ctf(ctf0);
        const RFLOAT u = ctf0.DeltafU + (s - steps/2) * range / (double)steps;
        const RFLOAT v = u + delta;

        ctf.DeltafU = u;
        ctf.DeltafV = v;
        ctf.initialise();

        out[s][0] = u;
        out[s][1] = RefinementHelper::squaredDiff(prediction, observation, ctf, angpix, weight);
    }

    return out;
}

AstigmatismOptimization::AstigmatismOptimization(
        const Image<Complex>& prediction, const Image<Complex>& observation,
        const Image<RFLOAT>& weight, const CTF& ctf0, RFLOAT angpix)
:   prediction(prediction),
    observation(observation),
    weight(weight),
    ctf0(ctf0),
    angpix(angpix)
{
}

double AstigmatismOptimization::f(const std::vector<double>& x) const
{
    CTF ctf(ctf0);

    ctf.DeltafU = x[0];
    ctf.DeltafV = x[1];
    ctf.azimuthal_angle = x[2];
    ctf.initialise();

    return RefinementHelper::squaredDiff(prediction, observation, ctf, angpix, weight);
}

AstigmatismOptimizationAcc::AstigmatismOptimizationAcc(const Image<Complex>& prediction,
        const Image<Complex>& observation,
        const Image<RFLOAT>& weight,
        const CTF& ctf0,
        bool phaseShift,
        bool spherAberr,
        RFLOAT angpix,
        RFLOAT phiScale,
        RFLOAT csScale)
:   ctf0(ctf0),
    phaseShift(phaseShift),
    spherAberr(spherAberr),
    angpix(angpix),
    phiScale(phiScale),
    csScale(csScale)
{
    const long w = prediction.data.xdim;
    const long h = prediction.data.ydim;

    data = Image<Complex>(w,h);

    for (long y = 0; y < h; y++)
    for (long x = 0; x < w; x++)
    {
        Complex vx = DIRECT_A2D_ELEM(prediction.data, y, x);
        const Complex vy = DIRECT_A2D_ELEM(observation.data, y, x);
        const RFLOAT vw = DIRECT_A2D_ELEM(weight.data, y, x);

        const RFLOAT x2 = vx.real*vx.real + vx.imag*vx.imag;

        const RFLOAT yxb = x2 > 0.0? (vy.real*vx.real + vy.imag*vx.imag)/x2 : 0.0;
        const RFLOAT wp = vw * x2;

        DIRECT_A2D_ELEM(data.data, y, x) = Complex(yxb, wp);
    }
    buildActivePixels();
}

AstigmatismOptimizationAcc::AstigmatismOptimizationAcc(
        const std::vector<Image<Complex>>& prediction,
        const std::vector<Image<Complex>>& observation,
        const Image<RFLOAT>& weight,
        const CTF& ctf0,
        bool phaseShift,
        bool spherAberr,
        RFLOAT angpix,
        RFLOAT phiScale,
        RFLOAT csScale)
:   ctf0(ctf0),
    phaseShift(phaseShift),
    spherAberr(spherAberr),
    angpix(angpix),
    phiScale(phiScale),
    csScale(csScale)
{
    const long w = prediction[0].data.xdim;
    const long h = prediction[0].data.ydim;

    data = Image<Complex>(w,h);
    data.data.initZeros();

    for (int i = 0; i < prediction.size(); i++)
    {
        for (long y = 0; y < h; y++)
        for (long x = 0; x < w; x++)
        {
            Complex vx = DIRECT_A2D_ELEM(prediction[i].data, y, x);
            const Complex vy = DIRECT_A2D_ELEM(observation[i].data, y, x);
            const RFLOAT vw = DIRECT_A2D_ELEM(weight.data, y, x);

            const RFLOAT x2 = vx.real*vx.real + vx.imag*vx.imag;

            const RFLOAT yxb = x2 > 0.0? (vy.real*vx.real + vy.imag*vx.imag)/x2 : 0.0;
            const RFLOAT wp = vw * x2;

            DIRECT_A2D_ELEM(data.data, y, x) += Complex(yxb, wp);
        }
    }
    buildActivePixels();
}

void AstigmatismOptimizationAcc::buildActivePixels()
{
    const long w = data.data.xdim;
    const long h = data.data.ydim;
    const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
    const Complex *ptr = MULTIDIM_ARRAY(data.data);

    actIdx.clear();
    actYxb.clear();
    actWp.clear();
    actIdx.reserve(n);
    actYxb.reserve(n);
    actWp.reserve(n);

    for (size_t i = 0; i < n; i++)
    {
        if (ptr[i].imag != 0.0)
        {
            actIdx.push_back(static_cast<int>(i));
            actYxb.push_back(ptr[i].real);
            actWp.push_back(ptr[i].imag);
        }
    }
}

void* AstigmatismOptimizationAcc::allocateTempStorage() const
{
    return new Image<RFLOAT>(data.data.xdim, data.data.ydim);
}

void AstigmatismOptimizationAcc::deallocateTempStorage(void* ts) const
{
    delete static_cast<Image<RFLOAT>*>(ts);
}

double AstigmatismOptimizationAcc::f(const std::vector<double> &x, void* tempStorage) const
{
    CTF ctf(ctf0);

    ctf.DeltafU = x[0];
    ctf.DeltafV = x[1];
    ctf.azimuthal_angle = x[2]/phiScale;

    if (phaseShift) ctf.phase_shift = x[3]/phiScale;
    if (spherAberr) ctf.Cs = x[phaseShift?4:3]/csScale;

    ctf.initialise();

    const long w = data.data.xdim;
    const long h = data.data.ydim;

    Image<RFLOAT> localImg;
    Image<RFLOAT> *ctfImgPtr = static_cast<Image<RFLOAT>*>(tempStorage);
    if (ctfImgPtr == nullptr)
    {
        localImg = Image<RFLOAT>(w, h);
        ctfImgPtr = &localImg;
    }

    ctf.getFftwImage((*ctfImgPtr)(), h, h, angpix);

    const RFLOAT *ctfPtr = MULTIDIM_ARRAY(ctfImgPtr->data);
    const size_t n_act = actIdx.size();
    const int *idxPtr = actIdx.data();
    const double *yxbPtr = actYxb.data();
    const double *wpPtr = actWp.data();

    double out = 0.0;
    for (size_t k = 0; k < n_act; k++)
    {
        const double dx = yxbPtr[k] - ctfPtr[idxPtr[k]];
        out += wpPtr[k] * dx * dx;
    }

    return out;
}

double AstigmatismOptimizationAcc::getU(const std::vector<double> &x)
{
    return x[0];
}

double AstigmatismOptimizationAcc::getV(const std::vector<double> &x)
{
    return x[1];
}

double AstigmatismOptimizationAcc::getPhi(const std::vector<double> &x)
{
    return x[2] / phiScale;
}

double AstigmatismOptimizationAcc::getPhase(const std::vector<double> &x)
{
    return x[3] / phiScale;
}

double AstigmatismOptimizationAcc::getCs(const std::vector<double> &x)
{
    return x[phaseShift?4:3] / csScale;
}

std::vector<double> AstigmatismOptimizationAcc::getInitialParams()
{
    int num = 3;
    if (phaseShift) num++;
    if (spherAberr) num++;

    std::vector<double> initial(num);

    initial[0] = ctf0.DeltafU;
    initial[1] = ctf0.DeltafU;
    initial[2] = phiScale * ctf0.azimuthal_angle;

    if (phaseShift) initial[3] = phiScale * ctf0.phase_shift;
    if (spherAberr) initial[phaseShift?4:3] = csScale * ctf0.Cs;

    return initial;
}
