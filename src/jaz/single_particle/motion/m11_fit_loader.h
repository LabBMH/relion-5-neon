// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
#ifndef M11_FIT_LOADER_H
#define M11_FIT_LOADER_H

// POL-M11: fused, frame-batched loader of the Fourier observations used by
// motion fitting. For 8-bit LZW stripped TIFF movies it replaces
// MicrographHandler::loadMovie (+ the per-particle power normalisation) with
// one pass per frame batch:
//   strip-parallel decode -> gain (and --hot) -> defect repair -> particle x
//   frame window extraction / r2c FFT / crop, all frames' tasks in one
//   dynamically scheduled loop, with persistent per-thread FFT plans and
//   frame buffers (no per-frame allocations).
// The observation values are bitwise identical to the stock loader except for
// the defect-repair random draws: by default they come from a per-movie
// counter-based generator (deterministic for any thread / worker layout);
// RELION_M11_STOCK_RNG=1 reproduces the stock single-threaded rand() sequence
// (bitwise identical to stock --j 1; forces one micrograph worker).
// The counter-based seed is the canonical (metadata) movie name, so staging
// and rank assignment do not change the repaired pixels.
// RELION_M11_LOADER=0 restores the stock loader.

#include <memory>
#include <cmath>
#include <vector>
#include <src/image.h>
#include <src/metadata_table.h>
#include <src/jaz/image/buffered_image.h>
#include <src/jaz/gravis/t2Vector.h>

class MicrographHandler;

// POL-M11 fast path: single-precision Fourier observations, not yet
// normalised, with the partial sums needed for the per-particle power
// normalisation and the radial noise spectrum.
struct M11FastObs
{
	int pc = 0, fc = 0, h = 0, wh = 0;
	std::unique_ptr<float[]> data; // [p][f][y][x] interleaved complex
	size_t capacity = 0;
	std::vector<double> power;  // [p][f]: sum of (x>0 ? 2 : 1)|z|^2
	std::vector<double> spec;   // [p][f][r]: sum of |z|^2 over radial bin r
	std::vector<int> rbin;      // [y][x]: radial bin (StackHelper::powerSpectrum)
	std::vector<long> binCount; // [r]: pixels per bin in one image
	std::shared_ptr<void> ccState; // per-worker CC FFT buffers (m11_fast_fit.cpp)

	void resize(int pc_, int fc_, int h_, int wh_)
	{
		const bool geom = (h_ != h || wh_ != wh);
		pc = pc_; fc = fc_; h = h_; wh = wh_;
		const size_t n = (size_t) pc * fc * h * wh * 2;
		if (capacity < n)
		{
			// grow without copying or zero-filling (every element is written)
			data.reset();
			data.reset(new float[n]);
			capacity = n;
		}
		power.assign((size_t) pc * fc, 0.0);
		if (spec.size() < (size_t) pc * fc * wh) spec.resize((size_t) pc * fc * wh);

		if (geom || rbin.empty())
		{
			rbin.assign((size_t) h * wh, 0);
			binCount.assign(wh, 0);
			for (int y = 0; y < h; y++)
			for (int x = 0; x < wh; x++)
			{
				const double yy = y < wh ? y : y - h;
				const double xx = x;
				const int r = (int) sqrt(xx*xx + yy*yy);
				rbin[y * wh + x] = r;
				if (r < wh) binCount[r]++;
			}
		}
	}

	float* at(long p, long f) { return data.get() + ((size_t) p * fc + f) * h * wh * 2; }
	const float* at(long p, long f) const { return data.get() + ((size_t) p * fc + f) * h * wh * 2; }
	double* specAt(long p, long f) { return spec.data() + ((size_t) p * fc + f) * wh; }
};

class M11FitLoader
{
	public:

		M11FitLoader();
		~M11FitLoader();
		M11FitLoader(const M11FitLoader&) = delete;
		M11FitLoader& operator=(const M11FitLoader&) = delete;

		static bool enabled();

		// single-precision, output-pruned extraction FFT (default);
		// RELION_M11_FFT=exact keeps the stock double-precision transform
		static bool fastExtraction();

		// Lightweight pre-probe of a TIFF file (uint8/uint16, LZW/DEFLATE/NONE, stripped).
		static bool probeTiffFile(
			const std::string& path, long& outW, long& outH, int& outFrames,
			uint16_t* outBits = NULL, uint16_t* outComp = NULL);

		// Lightweight pre-probe of a movie BEFORE spawning concurrent workers.
		// Checks format, bit depth, compression, sqMg >= s, and frame range.
		static bool probeMovieFast(
			const MetaDataTable& mdt, MicrographHandler& mh,
			int s, double outPs, int fc_needed, bool requireFirstFrameZero,
			long* outW = NULL, long* outH = NULL);

		// Returns false (and leaves 'movie' untouched) if this movie cannot be
		// handled (not uint8/uint16 stripped LZW/DEFLATE/NONE TIFF, IMOD 4-bit
		// packed, EER, Fourier upsampling, ...); the caller then uses the stock loader.
		// Throws RelionError if reading fails; callers fall back to the stock reader.
		bool load(
			const MetaDataTable& mdt, MicrographHandler& mh,
			int s, double angpix, int nthreads,
			std::vector<std::vector<Image<Complex>>>& movie);

		// fast path: float observations + partial sums (see M11FastObs)
		bool loadFast(
			const MetaDataTable& mdt, MicrographHandler& mh,
			int s, double angpix, int nthreads,
			M11FastObs& out);

		// POL-R1: fast frame recombination of one movie (stock
		// FrameRecombiner::process semantics for streamed movies): per frame,
		// extract each particle's window at its rounded track position,
		// transform (single-precision, output-pruned, like loadFast), apply the
		// residual sub-pixel shift and the frame's dose weight and add it to
		// sumStack(x, y, p) in frame order (deterministic for any layout).
		// priorShift[p][f]: track in pixels at outPs. sumStack is resized and
		// overwritten. Returns false (sumStack untouched) for movies the stock
		// path must handle (not 8-bit LZW TIFF, EER, compressed MRC,
		// upsampling, --first_frame > 1, ...).
		bool recombine(
			const MetaDataTable& mdt, MicrographHandler& mh,
			int s_out, double outPs, double dataPs, int nthreads,
			const std::vector<std::vector<gravis::d2Vector>>& priorShift,
			const std::vector<Image<RFLOAT>>& freqWeights,
			BufferedImage<Complex>& sumStack);

		// wall seconds of the last successful recombine
		double tRDecode = 0, tRDefect = 0, tRExtract = 0, tRSum = 0;

		// free the decoded-frame batch buffers (re-allocated by the next load)
		void releaseFrames();
		size_t decodedFramesBytes() const;

		// wall seconds of the last successful load
		double tDecode, tDefect, tExtract, tNorm;

	private:

		bool loadImpl(
			const MetaDataTable& mdt, MicrographHandler& mh,
			int s, double angpix, int nthreads,
			std::vector<std::vector<Image<Complex>>>* movie,
			M11FastObs* fastOut);

		struct Impl;
		std::unique_ptr<Impl> d;
};

#endif
