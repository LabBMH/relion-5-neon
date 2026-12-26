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

#ifndef ALIGNMENT_SET_H
#define ALIGNMENT_SET_H

#include <src/image.h>
#include <src/metadata_table.h>
#include <src/mrcs_writer.h>
#include <src/neon_env.h>
#include <src/jaz/gravis/t2Vector.h>
#include <src/jaz/gravis/t3Vector.h>
#include <algorithm>
#include <cmath>
#include <vector>
#include <omp.h>


template<class T>
class AlignmentSet
{
    public:

        struct RowSpan
        {
            int y_signed;
            int i_start;
            int i_end;
        };

        AlignmentSet();
        AlignmentSet(const std::vector<MetaDataTable>& mdts,
                     int fc, int s, int k0, int k1);

            int mc, fc, s, sh, k0, k1, accPix, maxAccX;
            bool useDoubleUV;

            // micrograph < particle < frame <pixels> > >
            std::vector<std::vector<std::vector< Image<T> >>> CCs;
            // micrograph < particle < frame <pixels> > >
            std::vector<std::vector<std::vector< std::vector<gravis::t2Vector<T>> >>> obs;
            // micrograph < particle <pixels> >
            std::vector<std::vector< std::vector<gravis::t2Vector<T>> >> pred;
            // frame <pixels>
            std::vector< std::vector<double> > damage;

            std::vector<std::vector<gravis::d2Vector>> positions;
            std::vector<std::vector<std::vector<gravis::d2Vector>>> initialTracks;
            std::vector<std::vector<gravis::d2Vector>> globComp;

            std::vector<gravis::t2Vector<int>> accCoords;
            std::vector<int> accX;
            std::vector<RowSpan> rowSpans;

            // Precomputed track-invariant norms & cross-terms per micrograph
            std::vector<bool> mgFinalized;
            std::vector<double> normObsMg, normPredMg;
            // Flat [(p * fc + f) * accPix + i] per micrograph:
            // When useDoubleUV: stores (dmg * U, dmg * V) in double (exact, zero underflow).
            // Otherwise: stores (U, V) in float without dmg (multiplied by double damage[f][i] at eval, avoiding float32 underflow).
            std::vector<std::vector<double>> uvDoubleU, uvDoubleV;
            std::vector<std::vector<float>>  uvFloatU,  uvFloatV;


		template<class T2>
        void copyCC(int m, int p, int f, const Image<T2>& src);
		
        void accelerate(const Image<Complex>& img, std::vector<gravis::t2Vector<T>>& dest);
        void accelerate(const Image<RFLOAT>& img, std::vector<double>& dest);

        // Precompute track-invariant norms & (U, V) for micrograph mg and immediately free obs[mg]/pred[mg]
        void finalizeMicrograph(int mg);

        gravis::d3Vector updateTsc(
            const std::vector<std::vector<gravis::d2Vector>>& tracks,
            int mg, int threads) const;
};

template<class T>
AlignmentSet<T>::AlignmentSet()
:   mc(0), fc(0), s(0), sh(0), k0(0), k1(0), accPix(0), maxAccX(0), useDoubleUV(true)
{
}

template<class T>
AlignmentSet<T>::AlignmentSet(
        const std::vector<MetaDataTable> &mdts,
        int fc, int s, int k0, int k1)
:   mc(static_cast<int>(mdts.size())),
    fc(fc),
    s(s),
    sh(s/2+1),
    k0(k0),
    k1(k1),
    accPix(0),
    maxAccX(0),
    useDoubleUV(true)
{
    accCoords.reserve(sh*s);
    accX.reserve(sh*s);

    int num = 0;

    for (int y = 0; y < s; y++)
    {
        const int row_start = num;
        const int y_signed = (y < sh) ? y : (y - s);
        const double yy = static_cast<double>(y_signed);

        for (int x = 0; x < sh; x++)
        {
            const double xx = static_cast<double>(x);
            int r = ROUND(sqrt(xx*xx + yy*yy));

            if (r >= k0 && r < k1)
            {
                accCoords.push_back(gravis::t2Vector<int>(x, y));
                accX.push_back(x);
                if (x > maxAccX) maxAccX = x;
                num++;
            }
        }
        if (num > row_start)
        {
            rowSpans.push_back(RowSpan{y_signed, row_start, num});
        }
    }

    accPix = num;

    // Decide FP64 (dmg*U, dmg*V) vs FP32 (U, V) + separate FP64 damage based on dynamic MemAvailable
    size_t total_pf = 0;
    for (int m = 0; m < mc; m++)
    {
        total_pf += static_cast<size_t>(mdts[m].numberOfObjects()) * static_cast<size_t>(fc);
    }
    const uint64_t double_uv_bytes = static_cast<uint64_t>(total_pf) * static_cast<uint64_t>(accPix) * 16ULL;
    const uint64_t avail_ram = relion_io::getAvailableRamBytes();
    const uint64_t uv_budget = std::min<uint64_t>(2ULL << 30, static_cast<uint64_t>(avail_ram * 0.15));
    useDoubleUV = neon_env::stockParity() ? true : (double_uv_bytes <= uv_budget);

    CCs.resize(mc);
    obs.resize(mc);
    pred.resize(mc);

    positions.resize(mc);
    initialTracks.resize(mc);
    globComp.resize(mc);

    mgFinalized.assign(mc, false);
    normObsMg.assign(mc, 0.0);
    normPredMg.assign(mc, 0.0);
    uvDoubleU.resize(mc);
    uvDoubleV.resize(mc);
    uvFloatU.resize(mc);
    uvFloatV.resize(mc);

    for (int m = 0; m < mc; m++)
    {
        const int pc = mdts[m].numberOfObjects();

        positions[m].resize(pc);
        globComp[m].resize(fc);

        initialTracks[m].resize(pc);
        CCs[m].resize(pc);
        obs[m].resize(pc);
        pred[m].resize(pc);

        for (int p = 0; p < pc; p++)
        {
            initialTracks[m][p].resize(fc);
            pred[m][p].resize(accPix);

            CCs[m][p].resize(fc);
            obs[m][p].resize(fc);

            for (int f = 0; f < fc; f++)
            {
                obs[m][p][f].resize(accPix);
            }
        }
    }

    damage.resize(fc);

    for (int f = 0; f < fc; f++)
    {
        damage[f].resize(accPix);
    }
}

template<class T>
template<class T2>
void AlignmentSet<T>::copyCC(int m, int p, int f, const Image<T2> &src)
{
    if (m < 0 || m >= mc ||
        p < 0 || p >= (int)CCs[m].size() ||
        f < 0 || f >= fc)
    {
        REPORT_ERROR_STR("AlignmentSet::copyCC: bad CC-index: "
            << m << ", " << p << ", " << f << " for "
            << mc << ", " << ((m >= 0 && m < mc)? CCs[m].size() : 0) << ", " << fc << ".");
    }

	CCs[m][p][f] = Image<T>(src.data.xdim, src.data.ydim);
	
    for (int y = 0; y < src.data.ydim; y++)
    for (int x = 0; x < src.data.xdim; x++)
    {
        CCs[m][p][f](y,x) = (T)src(y,x);
    }
}

template<class T>
void AlignmentSet<T>::accelerate(
        const Image<Complex> &img,
        std::vector<gravis::t2Vector<T>>& dest)
{
    for (int i = 0; i < accPix; i++)
    {
        gravis::t2Vector<int> c = accCoords[i];

        Complex z = img(c.y, c.x);

        dest[i] = gravis::t2Vector<T>(z.real, z.imag);
    }
}

template<class T>
void AlignmentSet<T>::accelerate(const Image<RFLOAT> &img, std::vector<double>& dest)
{
    for (int i = 0; i < accPix; i++)
    {
        gravis::t2Vector<int> c = accCoords[i];
        dest[i] = img(c.y, c.x);
    }
}

template<class T>
void AlignmentSet<T>::finalizeMicrograph(int mg)
{
    if (mg < 0 || mg >= mc || mgFinalized[mg])
        return;

    const int pc = static_cast<int>(obs[mg].size());
    const size_t total_elems = static_cast<size_t>(pc) * static_cast<size_t>(fc) * static_cast<size_t>(accPix);

    double n_obs = 0.0;
    double n_pred = 0.0;

    if (useDoubleUV)
    {
        uvDoubleU[mg].resize(total_elems);
        uvDoubleV[mg].resize(total_elems);
    }
    else
    {
        uvFloatU[mg].resize(total_elems);
        uvFloatV[mg].resize(total_elems);
    }

    for (int p = 0; p < pc; p++)
    {
        const auto &pred_p = pred[mg][p];
        for (int f = 0; f < fc; f++)
        {
            const auto &obs_pf = obs[mg][p][f];
            const double *dmg_f = damage[f].data();
            const size_t base = (static_cast<size_t>(p) * static_cast<size_t>(fc) + static_cast<size_t>(f))
                              * static_cast<size_t>(accPix);

            if (useDoubleUV)
            {
                double *dst_u = uvDoubleU[mg].data() + base;
                double *dst_v = uvDoubleV[mg].data() + base;
                for (int i = 0; i < accPix; i++)
                {
                    const double c  = static_cast<double>(obs_pf[i].x);
                    const double d  = static_cast<double>(obs_pf[i].y);
                    const double pr = static_cast<double>(pred_p[i].x);
                    const double pi = static_cast<double>(pred_p[i].y);
                    const double dmg = dmg_f[i];

                    n_obs  += dmg * (c * c + d * d);
                    n_pred += dmg * (pr * pr + pi * pi);
                    dst_u[i] = dmg * (pr * c + pi * d);
                    dst_v[i] = dmg * (pi * c - pr * d);
                }
            }
            else
            {
                float *dst_u = uvFloatU[mg].data() + base;
                float *dst_v = uvFloatV[mg].data() + base;
                for (int i = 0; i < accPix; i++)
                {
                    const double c  = static_cast<double>(obs_pf[i].x);
                    const double d  = static_cast<double>(obs_pf[i].y);
                    const double pr = static_cast<double>(pred_p[i].x);
                    const double pi = static_cast<double>(pred_p[i].y);
                    const double dmg = dmg_f[i];

                    n_obs  += dmg * (c * c + d * d);
                    n_pred += dmg * (pr * pr + pi * pi);
                    dst_u[i] = static_cast<float>(pr * c + pi * d);
                    dst_v[i] = static_cast<float>(pi * c - pr * d);
                }
            }
        }
    }

    normObsMg[mg] = n_obs;
    normPredMg[mg] = n_pred;
    mgFinalized[mg] = true;

    // Immediately release obs/pred memory for this micrograph
    std::vector<std::vector<std::vector<gravis::t2Vector<T>>>>().swap(obs[mg]);
    std::vector<std::vector<gravis::t2Vector<T>>>().swap(pred[mg]);
}

template<class T>
gravis::d3Vector AlignmentSet<T>::updateTsc(
    const std::vector<std::vector<gravis::d2Vector>>& tracks,
    int mg, int threads) const
{
    const int pc = static_cast<int>(tracks.size());
    if (pc == 0 || fc == 0 || accPix == 0)
        return gravis::d3Vector(0.0, 0.0, 0.0);

    if (threads < 1) threads = 1;
    const bool use_omp = (threads > 1 && pc > 1);
    const int n_rows = static_cast<int>(rowSpans.size());
    const int x_len = maxAccX + 1;
    const double inv_s = 1.0 / static_cast<double>(s);
    const int *ax = accX.data();

    if (mgFinalized[mg])
    {
        std::vector<double> part_sum0(pc, 0.0);

        #pragma omp parallel num_threads(threads) if(use_omp)
        {
            std::vector<double> cx(x_len), sx(x_len);

            #pragma omp for schedule(static)
            for (int p = 0; p < pc; p++)
            {
                double s0 = 0.0;
                for (int f = 0; f < fc; f++)
                {
                    const double twopi_sx = 2.0 * PI * tracks[p][f].x * inv_s;
                    const double twopi_sy = 2.0 * PI * tracks[p][f].y * inv_s;

                    for (int x = 0; x < x_len; x++)
                    {
                        SINCOS(twopi_sx * static_cast<double>(x), &sx[x], &cx[x]);
                    }

                    const size_t base = (static_cast<size_t>(p) * static_cast<size_t>(fc) + static_cast<size_t>(f))
                                      * static_cast<size_t>(accPix);

                    if (useDoubleUV)
                    {
                        const double *u_arr = uvDoubleU[mg].data() + base;
                        const double *v_arr = uvDoubleV[mg].data() + base;
                        for (int r = 0; r < n_rows; r++)
                        {
                            double sy, cy;
                            SINCOS(twopi_sy * static_cast<double>(rowSpans[r].y_signed), &sy, &cy);
                            const int i0 = rowSpans[r].i_start;
                            const int i1 = rowSpans[r].i_end;
                            for (int i = i0; i < i1; i++)
                            {
                                const int x = ax[i];
                                const double a = cx[x] * cy - sx[x] * sy;
                                const double b = sx[x] * cy + cx[x] * sy;
                                s0 += a * u_arr[i] + b * v_arr[i];
                            }
                        }
                    }
                    else
                    {
                        const float *u_arr = uvFloatU[mg].data() + base;
                        const float *v_arr = uvFloatV[mg].data() + base;
                        const double *dmg_f = damage[f].data();
                        for (int r = 0; r < n_rows; r++)
                        {
                            double sy, cy;
                            SINCOS(twopi_sy * static_cast<double>(rowSpans[r].y_signed), &sy, &cy);
                            const int i0 = rowSpans[r].i_start;
                            const int i1 = rowSpans[r].i_end;
                            for (int i = i0; i < i1; i++)
                            {
                                const int x = ax[i];
                                const double a = cx[x] * cy - sx[x] * sy;
                                const double b = sx[x] * cy + cx[x] * sy;
                                s0 += dmg_f[i] * (a * static_cast<double>(u_arr[i]) + b * static_cast<double>(v_arr[i]));
                            }
                        }
                    }
                }
                part_sum0[p] = s0;
            }
        }

        double tot0 = 0.0;
        for (int p = 0; p < pc; p++) tot0 += part_sum0[p];
        return gravis::d3Vector(tot0, normObsMg[mg], normPredMg[mg]);
    }

    // Fallback when finalizeMicrograph() was not called
    std::vector<gravis::d3Vector> part_out(pc, gravis::d3Vector(0.0, 0.0, 0.0));

    #pragma omp parallel num_threads(threads) if(use_omp)
    {
        std::vector<double> cx(x_len), sx(x_len);

        #pragma omp for schedule(static)
        for (int p = 0; p < pc; p++)
        {
            double s0 = 0.0, s1 = 0.0, s2 = 0.0;
            const auto &pred_p = pred[mg][p];

            for (int f = 0; f < fc; f++)
            {
                const double twopi_sx = 2.0 * PI * tracks[p][f].x * inv_s;
                const double twopi_sy = 2.0 * PI * tracks[p][f].y * inv_s;

                for (int x = 0; x < x_len; x++)
                {
                    SINCOS(twopi_sx * static_cast<double>(x), &sx[x], &cx[x]);
                }

                const auto &obs_pf = obs[mg][p][f];
                const double *dmg_f = damage[f].data();

                for (int r = 0; r < n_rows; r++)
                {
                    double sy, cy;
                    SINCOS(twopi_sy * static_cast<double>(rowSpans[r].y_signed), &sy, &cy);
                    const int i0 = rowSpans[r].i_start;
                    const int i1 = rowSpans[r].i_end;
                    for (int i = i0; i < i1; i++)
                    {
                        const int x = ax[i];
                        const double a = cx[x] * cy - sx[x] * sy;
                        const double b = sx[x] * cy + cx[x] * sy;
                        const double c  = static_cast<double>(obs_pf[i].x);
                        const double d  = static_cast<double>(obs_pf[i].y);
                        const double pr = static_cast<double>(pred_p[i].x);
                        const double pi = static_cast<double>(pred_p[i].y);
                        const double dmg = dmg_f[i];

                        const double zr = a * c - b * d;
                        const double zi = a * d + b * c;
                        s0 += dmg * (pr * zr + pi * zi);
                        s1 += dmg * (zr * zr + zi * zi);
                        s2 += dmg * (pr * pr + pi * pi);
                    }
                }
            }
            part_out[p] = gravis::d3Vector(s0, s1, s2);
        }
    }

    gravis::d3Vector out(0.0, 0.0, 0.0);
    for (int p = 0; p < pc; p++)
    {
        out += part_out[p];
    }
    return out;
}



#endif
