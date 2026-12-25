// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
// Unit regression tests for v5.1.0 Wave 1A fixes (NEON-S1-01, NEON-S1-02, NEON-S2-03).

#include "catch2/catch.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>
#include <vector>

#include "src/image.h"
#include "src/ml_optimiser.h"

namespace {

std::string makeTempDirWave1A()
{
    std::string tmpl = "/tmp/relion_v510_w1a_XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char *dir = mkdtemp(buf.data());
    REQUIRE(dir != nullptr);
    return std::string(dir);
}

} // namespace

TEST_CASE("NEON-S1-01 normalisePerParticleScales isolates half-sets during consensus_init", "[v510][wave1a][pps]")
{
    auto run_norm = [](double h2_mult) -> std::vector<double>
    {
        MlOptimiser opt;
        opt.verb = 0;
        opt.do_split_random_halves = false; // Class3D K > 1 always has do_split_random_halves == false
        opt.do_per_particle_scale = true;
        opt.do_per_particle_scale_consensus_init = true;
        opt.per_particle_scale_min = (RFLOAT)0.05;
        opt.per_particle_scale_max = (RFLOAT)10.0;

        opt.mydata.MDimg.clear();
        opt.mydata.MDimg.addLabel(EMDL_PARTICLE_RANDOM_SUBSET);
        opt.mydata.MDimg.addLabel(EMDL_CTF_SCALEFACTOR);

        const double h1_vals[4] = {0.8, 1.0, 1.2, 1.4};
        const double h2_vals[4] = {0.7, 0.9, 1.1, 1.3};
        for (int i = 0; i < 4; i++)
        {
            opt.mydata.MDimg.addObject();
            opt.mydata.MDimg.setValue(EMDL_PARTICLE_RANDOM_SUBSET, 1);
            opt.mydata.MDimg.setValue(EMDL_CTF_SCALEFACTOR, (RFLOAT)h1_vals[i]);
        }
        for (int i = 0; i < 4; i++)
        {
            opt.mydata.MDimg.addObject();
            opt.mydata.MDimg.setValue(EMDL_PARTICLE_RANDOM_SUBSET, 2);
            opt.mydata.MDimg.setValue(EMDL_CTF_SCALEFACTOR, (RFLOAT)(h2_vals[i] * h2_mult));
        }

        opt.normalisePerParticleScales(/*force=*/true);

        std::vector<double> out_h1(4, 0.0);
        for (int i = 0; i < 4; i++)
        {
            RFLOAT v = 0.;
            opt.mydata.MDimg.getValue(EMDL_CTF_SCALEFACTOR, v, i);
            out_h1[(size_t)i] = (double)v;
        }
        return out_h1;
    };

    const std::vector<double> clean_h1 = run_norm(1.0);
    const std::vector<double> corrupt_h1 = run_norm(50.0);
    REQUIRE(clean_h1.size() == 4);
    double sum_h1 = 0.0;
    for (size_t i = 0; i < 4; i++)
    {
        CHECK(clean_h1[i] == Approx(corrupt_h1[i]).margin(1e-12));
        sum_h1 += clean_h1[i];
    }
    CHECK(sum_h1 / 4.0 == Approx(1.0).margin(1e-6));

    // Single-subset fallback when cnt_s[2] == 0 should still normalize globally to mean 1.0
    MlOptimiser opt_single;
    opt_single.verb = 0;
    opt_single.do_split_random_halves = false;
    opt_single.do_per_particle_scale = true;
    opt_single.do_per_particle_scale_consensus_init = true;
    opt_single.per_particle_scale_min = (RFLOAT)0.05;
    opt_single.per_particle_scale_max = (RFLOAT)10.0;
    opt_single.mydata.MDimg.addLabel(EMDL_PARTICLE_RANDOM_SUBSET);
    opt_single.mydata.MDimg.addLabel(EMDL_CTF_SCALEFACTOR);
    for (int i = 0; i < 4; i++)
    {
        opt_single.mydata.MDimg.addObject();
        opt_single.mydata.MDimg.setValue(EMDL_PARTICLE_RANDOM_SUBSET, 1);
        opt_single.mydata.MDimg.setValue(EMDL_CTF_SCALEFACTOR, (RFLOAT)(2.0 + 0.5 * i));
    }
    opt_single.normalisePerParticleScales(/*force=*/true);
    double s_all = 0.0;
    for (int i = 0; i < 4; i++)
    {
        RFLOAT v = 0.;
        opt_single.mydata.MDimg.getValue(EMDL_CTF_SCALEFACTOR, v, i);
        s_all += (double)v;
    }
    CHECK(s_all / 4.0 == Approx(1.0).margin(1e-6));
}

TEST_CASE("NEON-S1-02 checkMask checks YSIZE and ZSIZE and initializes mask_pixel_size", "[v510][wave1a][mask]")
{
    const std::string tmp = makeTempDirWave1A();
    const FileName fn_in = tmp + "/noncubic_mask.mrc";
    FileName fn_mask = fn_in;

    // Create a non-cubic 3D mask: XSIZE == 16 (matches ori_size), YSIZE == 12, ZSIZE == 12
    Image<RFLOAT> Imask(16, 12, 12);
    Imask().initConstant((RFLOAT)1.0);
    Imask.setSamplingRateInHeader((RFLOAT)1.5);
    Imask.write(fn_in);

    MlOptimiser opt;
    opt.verb = 0;
    opt.fn_out = tmp + "/run";
    opt.mymodel.ori_size = 16;
    opt.mymodel.ref_dim = 3;
    opt.mymodel.pixel_size = (RFLOAT)1.5;
    opt.mymodel.Iref.resize(1);
    opt.mymodel.Iref[0].initZeros(16, 16, 16);

    opt.checkMask(fn_mask, 1, 0);

    // Must have detected YSIZE/ZSIZE mismatch and written a re-windowed 16x16x16 mask
    CHECK(fn_mask != fn_in);
    Image<RFLOAT> Iout;
    Iout.read(fn_mask);
    CHECK(XSIZE(Iout()) == 16);
    CHECK(YSIZE(Iout()) == 16);
    CHECK(ZSIZE(Iout()) == 16);

    std::remove(fn_in.c_str());
    std::remove(fn_mask.c_str());
    rmdir(tmp.c_str());
}

TEST_CASE("NEON-S2-03 PPS guards and serial split-random-halves early rejection", "[v510][wave1a][pps]")
{
    MlOptimiser opt;
    opt.do_per_particle_scale = true;
    opt.do_ctf_correction = true;
    opt.refs_are_ctf_corrected = true;
    opt.mymodel.nr_bodies = 1;
    opt.mydata.is_tomo = false;
    opt.mymodel.data_dim = 2;
    opt.do_skip_maximization = false;
    opt.do_map = true;
    opt.gradient_refine = false;
    opt.do_grad = false;
    opt.subset_size = -1;
    opt.iter = 2;
    opt.per_particle_scale_start_iter = 1;
    opt.per_particle_scale_freeze_after_iter = -1;
    opt.do_firstiter_cc = false;
    opt.do_always_cc = false;

    CHECK(opt.shouldUpdatePerParticleScale() == true);

    opt.gradient_refine = true;
    CHECK(opt.shouldUpdatePerParticleScale() == false);

    opt.gradient_refine = false;
    opt.do_map = false;
    CHECK(opt.shouldUpdatePerParticleScale() == false);

    // Serial MlOptimiser::initialise() must reject do_split_random_halves BEFORE any mutations/writes
    MlOptimiser opt_serial;
    opt_serial.do_split_random_halves = true;
    opt_serial.debug_split_random_half = 0;
    opt_serial.do_per_particle_scale = true;
    opt_serial.do_scale_correction = true;
    opt_serial.iter = 2;
    opt_serial.mydata.MDimg.addLabel(EMDL_CTF_SCALEFACTOR);
    opt_serial.mydata.MDimg.addObject();
    opt_serial.mydata.MDimg.setValue(EMDL_CTF_SCALEFACTOR, (RFLOAT)1.25);

    CHECK_THROWS_AS(opt_serial.initialise(), RelionError);

    RFLOAT kfac_after = 0.;
    opt_serial.mydata.MDimg.getValue(EMDL_CTF_SCALEFACTOR, kfac_after, 0);
    CHECK((double)kfac_after == Approx(1.25));
}
