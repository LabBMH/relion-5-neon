// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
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

// CPU polishing engine (relion-opt POL-M05/M11): the GP motion model of
// gp_motion_fit.h with cropped correlation maps (crop origins + out-of-bounds
// flag for the full-map retry) and a deterministic, thread-count invariant
// evaluation order. Kept separate from GpMotionFit (used by the GPU path and
// parameter training) so that each path keeps its validated arithmetic.
#ifndef M11_GP_MOTION_FIT_H
#define M11_GP_MOTION_FIT_H

#include <src/image.h>
#include <src/jaz/optimization/optimization.h>
#include <src/jaz/gravis/t2Vector.h>
#include <atomic>
#include <vector>

class M11GpMotionFit : public DifferentiableOptimization
{
    public:

        M11GpMotionFit(
                const std::vector<std::vector<Image<double>>>& correlation,
                double cc_pad,
				double sig_vel_px, double sig_div_px, double sig_acc_px,
                int maxDims,
                const std::vector<gravis::d2Vector>& positions,
                const std::vector<gravis::d2Vector>& perFrameOffsets,
                int threads, bool expKer,
                const std::vector<std::vector<gravis::t2Vector<int>>>* cropOrigins = NULL);

        M11GpMotionFit(
                const std::vector<std::vector<Image<float>>>& correlationFloat,
                double cc_pad,
				double sig_vel_px, double sig_div_px, double sig_acc_px,
                int maxDims,
                const std::vector<gravis::d2Vector>& positions,
                const std::vector<gravis::d2Vector>& perFrameOffsets,
                int threads, bool expKer,
                const std::vector<std::vector<gravis::t2Vector<int>>>* cropOrigins = NULL);

        // Safe cropped Catmull-Rom cubic evaluation (guards non-finite / >1e15 coords, 64-bit indices)
        static double evalCubicCroppedSafe(
                const Image<double>& img, double x, double y, int ox, int oy,
                std::atomic<bool>& oob);
        static double evalCubicCroppedSafe(
                const Image<float>& img, double x, double y, int ox, int oy,
                std::atomic<bool>& oob);
        static gravis::d2Vector evalCubicGradCroppedSafe(
                const Image<double>& img, double x, double y, int ox, int oy,
                std::atomic<bool>& oob);
        static gravis::d2Vector evalCubicGradCroppedSafe(
                const Image<float>& img, double x, double y, int ox, int oy,
                std::atomic<bool>& oob);

        long evaluations() const { return evalCount.load(std::memory_order_relaxed); }

        bool hadCropOutOfBounds() const
        {
            return cropOutOfBounds.load(std::memory_order_relaxed);
        }

        double f(const std::vector<double>& x) const;
        double f(const std::vector<double>& x, void* tempStorage) const;

        void grad(const std::vector<double>& x, std::vector<double>& gradDest) const;
        void grad(const std::vector<double>& x, std::vector<double>& gradDest, void* tempStorage) const;

        void* allocateTempStorage() const;
        void deallocateTempStorage(void* ts) const;

        void paramsToPos(const std::vector<double>& x,
                         std::vector<std::vector<gravis::d2Vector>>& pos) const;

        void posOfParticle(const std::vector<double>& x, int p,
                           std::vector<gravis::d2Vector>& pos) const;

        void posToParams(const std::vector<std::vector<gravis::d2Vector>>& pos,
                         std::vector<double>& x) const;

        class TempStorage
        {
            public:

                int pad;

                std::vector<std::vector<gravis::d2Vector>> pos, ccg_pf;
                std::vector<std::vector<double>> gradDestT;
                std::vector<double> e_t;
                std::vector<std::vector<double>> ccv;
        };

    private:

        bool expKer;
        int pc, fc, dc, threads;
        double cc_pad, sig_vel_px, sig_div_px, sig_acc_px;

        Matrix2D<RFLOAT> basis;
        std::vector<double> eigenVals;

        void initBasis(int maxDims);

        const std::vector<std::vector<Image<double>>>* correlationD;
        const std::vector<std::vector<Image<float>>>* correlationF;
        const std::vector<gravis::d2Vector>& positions;
        const std::vector<gravis::d2Vector>& perFrameOffsets;
        const std::vector<std::vector<gravis::t2Vector<int>>>* cropOrigins;
        mutable std::atomic<bool> cropOutOfBounds;
        mutable std::atomic<long> evalCount;

        double evalCorrelation(int p, int f, double x, double y) const;
        gravis::d2Vector evalCorrelationGrad(int p, int f, double x, double y) const;
};

#endif
