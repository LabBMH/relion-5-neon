// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
#include "m11_fit_loader.h"
#include "src/neon_env.h"
#include "m11_fit_timers.h"
#include "m11_omp_error.h"

#include <src/jaz/single_particle/micrograph_handler.h>
#include <src/jaz/single_particle/parallel_ft.h>
#include <src/jaz/single_particle/stack_helper.h>
#include <src/jaz/image/raw_image.h>
#include <src/funcs.h>

#include <tiffio.h>
#include <fftw3.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace
{
	double since(std::chrono::steady_clock::time_point t0)
	{
		return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
	}

	bool envIs(const char* name, const char* value)
	{
		const char* v = std::getenv(name);
		return v && std::strcmp(v, value) == 0;
	}

	uint64_t splitmix64(uint64_t x)
	{
		x += 0x9E3779B97F4A7C15ULL;
		x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
		x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
		return x ^ (x >> 31);
	}

	uint64_t hashString(const std::string& s)
	{
		uint64_t h = 1469598103934665603ULL;
		for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
		return h;
	}

	struct Defect
	{
		long idx;
		int nOk;
		long nb[24]; // non-defect neighbours in stock pbuf order (dy, dx = -2..2)
	};
}

struct M11FitLoader::Impl
{
	// --- TIFF session (one handle + strip buffer per decoding thread) ---
	std::string tiffName;
	long W = 0, H = 0;
	uint32_t rows = 0, strips = 0;
	uint16_t bits = 0;
	uint64_t stripBytes = 0;
	std::vector<toff_t> dirs;
	std::vector<TIFF*> handles;
	std::vector<std::vector<unsigned char>> scratch;

	// --- defect plan of the current movie (keyed by the handler's mask generation) ---
	long defectGen = -1;
	std::vector<Defect> defects;
	bool defectsNeedStats = false;

	// --- per-thread extraction state ---
	int sqMg = 0;
	std::vector<std::unique_ptr<ParFourierTransformer>> fts;
	std::vector<std::unique_ptr<Image<RFLOAT>>> aux;

	// --- frame batch buffers (reused across movies) ---
	std::vector<std::vector<float>> frames;

	// POL-R1: particle-frame observation chunk of the recombination
	std::vector<float> rbuf;

	// --- fast (single-precision, output-pruned) extraction FFT ---
	// rows: RB batched r2c transforms of length sqMg, keeping K = s/2+1
	// columns (transposed into colT); columns: K c2c transforms of length
	// sqMg in place; then the stock crop. FFTW_ESTIMATE plans (deterministic).
	int fsq = 0, fK = 0, fRB = 0;
	fftwf_plan fRowPlan = 0, fColPlan = 0;
	struct FBuf { float* rowIn = 0; fftwf_complex* rowOut = 0; fftwf_complex* colT = 0; };
	std::vector<FBuf> fbuf;

	~Impl()
	{
		closeTiff();
		freeFast();
	}

	void freeFast()
	{
		for (FBuf& b : fbuf)
		{
			fftwf_free(b.rowIn); fftwf_free(b.rowOut); fftwf_free(b.colT);
		}
		fbuf.clear();
		#pragma omp critical(FourierTransformer_fftw_plan)
		{
			if (fRowPlan) fftwf_destroy_plan(fRowPlan);
			if (fColPlan) fftwf_destroy_plan(fColPlan);
		}
		fRowPlan = fColPlan = 0;
		fsq = fK = fRB = fMaxRB = 0;
	}

	// maxRB: largest row batch (the fit keeps its validated 32; the
	// recombination uses 8, faster for 1600-px windows with FFTW_ESTIMATE)
	int fMaxRB = 0;

	void ensureFast(int threads, int sq, int K, int maxRB = 32)
	{
		if (sq != fsq || K != fK || maxRB != fMaxRB) freeFast();

		if (!fRowPlan || !fColPlan)
		{
			fsq = sq; fK = K; fMaxRB = maxRB;
			fRB = 1;
			for (int rb : {32, 16, 8, 4, 2}) if (rb <= maxRB && sq % rb == 0) { fRB = rb; break; }
		}

		fbuf.reserve(threads);
		while ((int) fbuf.size() < threads)
		{
			FBuf b;
			b.rowIn = fftwf_alloc_real((size_t) fRB * fsq);
			b.rowOut = fftwf_alloc_complex((size_t) fRB * (fsq/2 + 1));
			b.colT = fftwf_alloc_complex((size_t) fK * fsq);
			if (!b.rowIn || !b.rowOut || !b.colT)
			{
				fftwf_free(b.rowIn); fftwf_free(b.rowOut); fftwf_free(b.colT);
				REPORT_ERROR("M11FitLoader: out of memory (FFT buffers)");
			}
			std::memset(b.rowIn, 0, sizeof(float) * fRB * fsq);
			fbuf.push_back(b);
		}

		if (!fRowPlan || !fColPlan)
		{
			// create both plans or neither
			int n1 = fsq;
			fftwf_plan rowP = 0, colP = 0;
			#pragma omp critical(FourierTransformer_fftw_plan)
			{
				if (fRowPlan) fftwf_destroy_plan(fRowPlan);
				if (fColPlan) fftwf_destroy_plan(fColPlan);
				fRowPlan = fColPlan = 0;
#if defined(MKLFFT) || defined(HAVE_FFTW_THREADS)
				fftwf_plan_with_nthreads(1);
#endif
				rowP = fftwf_plan_many_dft_r2c(1, &n1, fRB,
					fbuf[0].rowIn, NULL, 1, fsq,
					fbuf[0].rowOut, NULL, 1, fsq/2 + 1, FFTW_ESTIMATE);
				colP = fftwf_plan_many_dft(1, &n1, fK,
					fbuf[0].colT, NULL, 1, fsq,
					fbuf[0].colT, NULL, 1, fsq, FFTW_FORWARD, FFTW_ESTIMATE);
				if (!rowP || !colP)
				{
					if (rowP) fftwf_destroy_plan(rowP);
					if (colP) fftwf_destroy_plan(colP);
					rowP = colP = 0;
				}
			}
			if (!rowP) REPORT_ERROR("M11FitLoader: FFTW single-precision plans failed");
			fRowPlan = rowP;
			fColPlan = colP;
		}
	}

	void closeTiff()
	{
		for (TIFF* t : handles) if (t) TIFFClose(t);
		handles.clear();
		scratch.clear();
		dirs.clear();
		tiffName.clear();
	}

	bool openTiff(const std::string& name)
	{
		if (name == tiffName && !dirs.empty()) return true;
		closeTiff();

		TIFF* first = TIFFOpen(name.c_str(), "r");
		if (!first) return false;

		uint32_t w = 0, h = 0, r = 0;
		uint16_t bits = 0, sample = 0, samples = 0, compression = 0;
		TIFFGetField(first, TIFFTAG_IMAGEWIDTH, &w);
		TIFFGetField(first, TIFFTAG_IMAGELENGTH, &h);
		TIFFGetFieldDefaulted(first, TIFFTAG_BITSPERSAMPLE, &bits);
		TIFFGetFieldDefaulted(first, TIFFTAG_SAMPLEFORMAT, &sample);
		TIFFGetFieldDefaulted(first, TIFFTAG_SAMPLESPERPIXEL, &samples);
		TIFFGetFieldDefaulted(first, TIFFTAG_COMPRESSION, &compression);
		TIFFGetFieldDefaulted(first, TIFFTAG_ROWSPERSTRIP, &r);

		// IMOD 4-bit packed K2/K3 super-resolution TIFFs (stock rwTIFF.h test):
		// two pixels per byte; leave them to the stock reader
		const bool packed4 = bits == 8 &&
			((w == 5760 && h == 8184) || (w == 8184 && h == 5760) ||
			 (w == 4092 && h == 11520) || (w == 11520 && h == 4092) ||
			 (w == 3710 && h == 7676) || (w == 7676 && h == 3710) ||
			 (w == 3838 && h == 7420) || (w == 7420 && h == 3838));

		const uint32_t ns = TIFFNumberOfStrips(first);
		const bool supportedBits = (bits == 8 || bits == 16);
		const bool supportedComp = (compression == COMPRESSION_LZW
		                         || compression == COMPRESSION_ADOBE_DEFLATE
		                         || compression == COMPRESSION_DEFLATE
		                         || compression == COMPRESSION_NONE);
		const uint64_t bytesPerSample = supportedBits ? (uint64_t)(bits / 8) : 0ULL;
		const uint64_t sb = (uint64_t) w * std::min<uint32_t>(h, r) * bytesPerSample;

		if (packed4 || !w || !h || !r || !supportedBits || sample != SAMPLEFORMAT_UINT || samples != 1
		    || TIFFIsTiled(first) || !supportedComp
		    || ns < 1 || ns != 1 + (h - 1) / r || sb == 0 || sb > (4u << 20)
		    || TIFFStripSize(first) != (tmsize_t) sb)
		{
			TIFFClose(first);
			return false;
		}

		std::vector<toff_t> d;
		do
		{
			uint32_t fw = 0, fh = 0, fr = 0;
			uint16_t fb = 0, fs = 0, fsp = 0, fc = 0;
			TIFFGetField(first, TIFFTAG_IMAGEWIDTH, &fw);
			TIFFGetField(first, TIFFTAG_IMAGELENGTH, &fh);
			TIFFGetFieldDefaulted(first, TIFFTAG_ROWSPERSTRIP, &fr);
			TIFFGetFieldDefaulted(first, TIFFTAG_BITSPERSAMPLE, &fb);
			TIFFGetFieldDefaulted(first, TIFFTAG_SAMPLEFORMAT, &fs);
			TIFFGetFieldDefaulted(first, TIFFTAG_SAMPLESPERPIXEL, &fsp);
			TIFFGetFieldDefaulted(first, TIFFTAG_COMPRESSION, &fc);

			if (fw != w || fh != h || fr != r || fb != bits || fs != sample || fsp != samples
			    || fc != compression || TIFFIsTiled(first) || TIFFNumberOfStrips(first) != ns)
			{
				TIFFClose(first);
				return false;
			}

			d.push_back(TIFFCurrentDirOffset(first));
		}
		while (TIFFReadDirectory(first));

		W = w; H = h; rows = r; strips = ns; this->bits = bits; stripBytes = sb;
		dirs.swap(d);
		handles.assign(1, first);
		scratch.assign(1, std::vector<unsigned char>(stripBytes));
		tiffName = name;
		return true;
	}

	void ensureHandles(int threads)
	{
		while ((int) handles.size() < threads)
		{
			TIFF* t = TIFFOpen(tiffName.c_str(), "r");
			if (!t) REPORT_ERROR("M11FitLoader: unable to reopen " + tiffName);
			handles.push_back(t);
			scratch.push_back(std::vector<unsigned char>(stripBytes));
		}
	}

	void ensureExtraction(int threads, int sq)
	{
		if (sq != sqMg)
		{
			fts.clear();
			aux.clear();
			sqMg = sq;
		}

		while ((int) fts.size() < threads)
		{
			fts.emplace_back(new ParFourierTransformer());
			aux.emplace_back(new Image<RFLOAT>(sqMg, sqMg));
		}
	}

	void buildDefects(const MultidimArray<bool>& mask, long generation, int threads)
	{
		if (generation == defectGen) return;

		defectGen = -1;
		defects.clear();
		defectsNeedStats = false;

		const long w0 = XSIZE(mask), h0 = YSIZE(mask);
		const bool* m = MULTIDIM_ARRAY(mask);
		const int d_max = 2, min_num_ok = 6;

		std::vector<std::vector<long>> rowHits(h0);
		m11::OmpError err;

		#pragma omp parallel for num_threads(threads) schedule(static)
		for (long y = 0; y < h0; y++)
		{
			if (err.failed()) continue;
			try
			{
				for (long x = 0; x < w0; x++)
				{
					if (m[y * w0 + x]) rowHits[y].push_back(x);
				}
			}
			catch (...) { err.capture(); }
		}
		err.rethrow();

		for (long y = 0; y < h0; y++)
		{
			for (long x : rowHits[y])
			{
				Defect d;
				d.idx = y * w0 + x;
				d.nOk = 0;

				for (int dy = -d_max; dy <= d_max; dy++)
				for (int dx = -d_max; dx <= d_max; dx++)
				{
					const long yy = y + dy;
					const long xx = x + dx;

					if (xx < 0 || xx >= w0 || yy < 0 || yy >= h0 || m[yy * w0 + xx]) continue;

					d.nb[d.nOk++] = yy * w0 + xx;
				}

				if (d.nOk <= min_num_ok) defectsNeedStats = true;
				defects.push_back(d);
			}
		}

		defectGen = generation;
	}

	// Decode frames [frame0 + b0, frame0 + b0 + nb) into frames[0..nb) and
	// repair defects (shared by the fit and recombination loaders).
	void decodeBatch(const std::string& readFn, int frame0, int b0, int nb, int T,
	                 const RFLOAT* gain, const float* gainF, RFLOAT hot,
	                 bool hasDefect, const bool* defMask, bool stockRng, uint64_t movieKey,
	                 double& tDec, double& tDef)
	{
		Impl& D = *this;
		const long W = D.W, H = D.H, pixCt = W * H;

		// 1. strip-parallel decode + gain (+ hot clip), stock arithmetic:
		//    frame[i] = (float)(-gain[i] * (RFLOAT)(float)pixel), Y flipped.
		auto tA = std::chrono::steady_clock::now();
		const long tasks = (long) nb * D.strips;
		const long chunk = std::max<long>(1, std::min<long>(32, tasks / std::max(1, 4 * T)));
		const long bytesPerSample = (long)(D.bits / 8);
		int failed = 0;

		#pragma omp parallel num_threads(T) reduction(|:failed)
		{
			const int t = omp_get_thread_num();
			TIFF* const tif = D.handles[t];
			unsigned char* const buf = D.scratch[t].data();

			#pragma omp for schedule(dynamic, chunk)
			for (long task = 0; task < tasks; task++)
			{
				const int j = (int)(task / D.strips);
				const uint32_t strip = (uint32_t)(task % D.strips);
				const toff_t dir = D.dirs[frame0 + b0 + j];

				if (TIFFCurrentDirOffset(tif) != dir && !TIFFSetSubDirectory(tif, dir))
				{
					failed = 1;
					continue;
				}

				const long y0 = (long) strip * D.rows;
				const long count = std::min<long>(H - y0, D.rows);
				const tmsize_t bytes = count * W * bytesPerSample;

				if (TIFFReadEncodedStrip(tif, strip, buf, bytes) != bytes)
				{
					failed = 1;
					continue;
				}

				float* const frame = D.frames[j].data();

				if (D.bits == 8)
				{
					for (long y = 0; y < count; y++)
					{
						const unsigned char* src = buf + W * y;
						const long row = H - 1 - y0 - y;
						float* dst = frame + row * W;
						const RFLOAT* g = gain ? gain + row * W : 0;

						if (hot > 0.0)
						{
							for (long x = 0; x < W; x++)
							{
								RFLOAT val = (float) src[x];
								const RFLOAT gn = g ? g[x] : 1;
								if (val > hot) val = hot;
								dst[x] = -gn * val;
							}
						}
						else if (gainF)
						{
							const float* gf = gainF + row * W;
							for (long x = 0; x < W; x++)
							{
								dst[x] = -(gf[x] * (float) src[x]);
							}
						}
						else if (g)
						{
							for (long x = 0; x < W; x++)
							{
								const RFLOAT val = (float) src[x];
								dst[x] = -g[x] * val;
							}
						}
						else
						{
							for (long x = 0; x < W; x++)
							{
								dst[x] = -(float) src[x];
							}
						}
					}
				}
				else
				{
					const uint16_t* buf16 = reinterpret_cast<const uint16_t*>(buf);
					for (long y = 0; y < count; y++)
					{
						const uint16_t* src = buf16 + W * y;
						const long row = H - 1 - y0 - y;
						float* dst = frame + row * W;
						const RFLOAT* g = gain ? gain + row * W : 0;

						if (hot > 0.0)
						{
							for (long x = 0; x < W; x++)
							{
								RFLOAT val = (float) src[x];
								const RFLOAT gn = g ? g[x] : 1;
								if (val > hot) val = hot;
								dst[x] = -gn * val;
							}
						}
						else if (gainF)
						{
							const float* gf = gainF + row * W;
							for (long x = 0; x < W; x++)
							{
								dst[x] = -(gf[x] * (float) src[x]);
							}
						}
						else if (g)
						{
							for (long x = 0; x < W; x++)
							{
								const RFLOAT val = (float) src[x];
								dst[x] = -g[x] * val;
							}
						}
						else
						{
							for (long x = 0; x < W; x++)
							{
								dst[x] = -(float) src[x];
							}
						}
					}
				}
			}
		}

		if (failed)
		{
			REPORT_ERROR_STR("M11FitLoader: failed to decode TIFF " << readFn
			                 << " frames " << frame0 + b0 + 1 << "-" << frame0 + b0 + nb);
		}

		tDec += since(tA);
		tA = std::chrono::steady_clock::now();

		// 2. defect repair (MovieLoader::fixDefects semantics)
		if (hasDefect && !D.defects.empty())
		{
			for (int j = 0; j < nb; j++)
			{
				float* const frame = D.frames[j].data();
				const bool* m = defMask;

				RFLOAT frame_mean = 0, frame_std = 0;

				if (D.defectsNeedStats)
				{
					long n_valid = 0;

					if (stockRng)
					{
						// single-thread stock order
						for (long n = 0; n < pixCt; n++)
						{
							if (!m[n]) { frame_mean += frame[n]; n_valid++; }
						}
						if (n_valid > 0)
						{
							frame_mean /= n_valid;
							if (n_valid > 1)
							{
								RFLOAT frame_var = 0;
								for (long n = 0; n < pixCt; n++)
								{
									if (!m[n]) { const RFLOAT dd = frame[n] - frame_mean; frame_var += dd * dd; }
								}
								frame_std = std::sqrt(frame_var / (n_valid - 1));
							}
						}
					}
					else
					{
						// fixed-partition (per row) reduction: deterministic for any T
						std::vector<RFLOAT> rs(H, 0.0), rv(H, 0.0);
						std::vector<long> rn(H, 0);

						#pragma omp parallel for num_threads(T) schedule(static)
						for (long y = 0; y < H; y++)
						{
							RFLOAT a = 0; long c = 0;
							for (long x = 0; x < W; x++)
							{
								const long n = y * W + x;
								if (!m[n]) { a += frame[n]; c++; }
							}
							rs[y] = a; rn[y] = c;
						}

						for (long y = 0; y < H; y++) { frame_mean += rs[y]; n_valid += rn[y]; }
						if (n_valid > 0)
						{
							frame_mean /= n_valid;
							if (n_valid > 1)
							{
								#pragma omp parallel for num_threads(T) schedule(static)
								for (long y = 0; y < H; y++)
								{
									RFLOAT a = 0;
									for (long x = 0; x < W; x++)
									{
										const long n = y * W + x;
										if (!m[n]) { const RFLOAT dd = frame[n] - frame_mean; a += dd * dd; }
									}
									rv[y] = a;
								}

								RFLOAT frame_var = 0;
								for (long y = 0; y < H; y++) frame_var += rv[y];
								frame_std = std::sqrt(frame_var / (n_valid - 1));
							}
						}
					}
				}

				const int min_num_ok = 6;
				const long absFrame = frame0 + b0 + j;

				for (size_t k = 0; k < D.defects.size(); k++)
				{
					const Defect& df = D.defects[k];

					if (stockRng)
					{
						if (df.nOk > min_num_ok)
						{
							frame[df.idx] = (RFLOAT) frame[df.nb[rand() % df.nOk]];
						}
						else
						{
							frame[df.idx] = rnd_gaus(frame_mean, frame_std);
						}
					}
					else
					{
						const uint64_t u = splitmix64(movieKey ^ splitmix64(((uint64_t) absFrame << 32) ^ k));

						if (df.nOk > min_num_ok)
						{
							frame[df.idx] = (RFLOAT) frame[df.nb[u % (uint64_t) df.nOk]];
						}
						else
						{
							const double u1 = ((u >> 11) + 0.5) * (1.0 / 9007199254740992.0);
							const double u2 = ((splitmix64(u) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
							const double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * PI * u2);
							frame[df.idx] = (float)(frame_mean + frame_std * z);
						}
					}
				}
			}
		}

		tDef += since(tA);
	}
};

M11FitLoader::M11FitLoader()
	: tDecode(0), tDefect(0), tExtract(0), tNorm(0), d(new Impl())
{
}

M11FitLoader::~M11FitLoader()
{
}

void M11FitLoader::releaseFrames()
{
	std::vector<std::vector<float>>().swap(d->frames);
	std::vector<float>().swap(d->rbuf);
}

size_t M11FitLoader::decodedFramesBytes() const
{
	size_t total = d->rbuf.capacity() * sizeof(float);
	for (const auto& f : d->frames) total += f.capacity() * sizeof(float);
	return total;
}

bool M11FitLoader::enabled()
{
	return neon_env::flag("RELION_M11_LOADER", true);
}

bool M11FitLoader::fastExtraction()
{
	// RELION_M11_FFT=exact: stock double-precision 2D FFT (bitwise stock values)
	if (neon_env::stockParity() || neon_env::flag("RELION_M11_EXACT", false, /*honor_parity=*/false)) return false;
	const char* v = std::getenv("RELION_M11_FFT");
	return !(v && std::strcmp(v, "exact") == 0);
}

bool M11FitLoader::probeTiffFile(
		const std::string& path, long& outW, long& outH, int& outFrames,
		uint16_t* outBits, uint16_t* outComp)
{
	outW = 0; outH = 0; outFrames = 0;
	if (outBits) *outBits = 0;
	if (outComp) *outComp = 0;

	Impl probe;
	if (!probe.openTiff(path)) return false;

	outW = probe.W;
	outH = probe.H;
	outFrames = (int) probe.dirs.size();
	if (outBits) *outBits = probe.bits;
	if (outComp && !probe.handles.empty() && probe.handles[0])
	{
		uint16_t comp = 0;
		TIFFGetFieldDefaulted(probe.handles[0], TIFFTAG_COMPRESSION, &comp);
		*outComp = comp;
	}
	return true;
}

bool M11FitLoader::probeMovieFast(
		const MetaDataTable& mdt, MicrographHandler& mh,
		int s, double outPs, int fc_needed, bool requireFirstFrameZero,
		long* outW, long* outH)
{
	if (outW) *outW = 0;
	if (outH) *outH = 0;
	if (!enabled()) return false;
	if (s <= 0 || (s % 2) != 0) return false;
	if (requireFirstFrameZero && mh.firstFrame != 0) return false;

	const double moviePs = mh.movie_angpix;
	if (moviePs <= 0.0 || outPs <= 0.0) return false;
	const int sqMg = 2 * (int)(0.5 * s * outPs / moviePs + 0.5);
	if (sqMg < s) return false;

	FileName movieFn;
	try
	{
		movieFn = mh.getMovieFilename(mdt, false);
	}
	catch (...)
	{
		return false;
	}
	if (movieFn.empty() || EERRenderer::isEER(movieFn)) return false;

	const FileName ext = movieFn.getFileFormat();
	if ((ext != "tif" && ext != "tiff") || movieFn.find_first_of("@:%") != std::string::npos)
	{
		return false;
	}

	long w = 0, h = 0;
	int nFrames = 0;
	if (!probeTiffFile(movieFn, w, h, nFrames)) return false;

	const int frame0 = requireFirstFrameZero ? 0 : mh.firstFrame;
	if (frame0 < 0 || fc_needed < 1 || nFrames < frame0 + fc_needed) return false;

	if (outW) *outW = w;
	if (outH) *outH = h;
	return true;
}

bool M11FitLoader::load(
		const MetaDataTable& mdt, MicrographHandler& mh,
		int s, double angpix, int nthreads,
		std::vector<std::vector<Image<Complex>>>& movie)
{
	return loadImpl(mdt, mh, s, angpix, nthreads, &movie, 0);
}

bool M11FitLoader::loadFast(
		const MetaDataTable& mdt, MicrographHandler& mh,
		int s, double angpix, int nthreads,
		M11FastObs& out)
{
	return loadImpl(mdt, mh, s, angpix, nthreads, 0, &out);
}

bool M11FitLoader::loadImpl(
		const MetaDataTable& mdt, MicrographHandler& mh,
		int s, double angpix, int nthreads,
		std::vector<std::vector<Image<Complex>>>* moviePtr,
		M11FastObs* fastOut)
{
	const auto t0 = std::chrono::steady_clock::now();

	FileName readFn;
	bool hasGain = false, hasDefect = false, isEER = false;
	mh.prepareMovieSource(mdt, readFn, hasGain, hasDefect, isEER);
	m11::fitStats().add(m11::SRC, since(t0));

	if (isEER) return false;

	const FileName ext = readFn.getFileFormat();
	if ((ext != "tif" && ext != "tiff") || readFn.find_first_of("@:%") != std::string::npos)
	{
		return false;
	}

	const double outPs = angpix;
	const double moviePs = mh.movie_angpix;
	const double coordsPs = mh.coords_angpix;
	const double dataPs = outPs;

	if (s <= 0 || (s % 2) != 0) return false;

	Impl& D = *d;

	const auto tT0 = std::chrono::steady_clock::now();
	if (!D.openTiff(readFn)) return false;
	m11::fitStats().add(m11::TIFFOPEN, since(tT0));

	const int frame0 = mh.firstFrame;
	const int fc = mh.lastFrame - mh.firstFrame + 1;

	if (frame0 < 0 || fc < 1 || (long) D.dirs.size() < (long) frame0 + fc) return false;

	const long W = D.W, H = D.H, pixCt = W * H;

	const RFLOAT* gain = 0;
	if (hasGain)
	{
		const Image<RFLOAT>& g = mh.cpuGainRef();
		if (W != XSIZE(g()) || H != YSIZE(g()))
		{
			REPORT_ERROR_STR("MovieLoader::readDense: incompatible gain reference - size is different from " << readFn);
		}
		gain = MULTIDIM_ARRAY(g());
	}

	if (hasDefect)
	{
		const MultidimArray<bool>& m = mh.cpuDefectMask();
		if (W != XSIZE(m) || H != YSIZE(m))
		{
			REPORT_ERROR_STR("MovieLoader::readDense: incompatible defect mask - size is different from " << readFn);
		}
		const auto tD0 = std::chrono::steady_clock::now();
		D.buildDefects(m, mh.cpuDefectMaskGeneration(), std::max(1, nthreads));
		m11::fitStats().add(m11::DMASK, since(tD0));
	}

	const RFLOAT hot = mh.hotCutoff;
	const float* gainF = 0;
	if (gain && !(hot > 0.0) && !envIs("RELION_M11_GAINF", "0") && mh.cpuGainEntry())
	{
		gainF = mh.cpuGainEntry()->floatCopy(nthreads);
	}
	const bool stockRng = envIs("RELION_M11_STOCK_RNG", "1");
	const bool fastFFT = fastOut != 0 || fastExtraction();

	const int T = std::max(1, nthreads);
	const long pc = mdt.numberOfObjects();
	const int sqMg = 2*(int)(0.5 * s * outPs / moviePs + 0.5);
	const int wOut = s/2 + 1, hOut = s;

	// Fourier upsampling (movie window smaller than the box) needs the stock
	// zero padding on both axes: leave it to the stock loader.
	if (sqMg < s) return false;

	// Frames per batch: enough particle x frame tasks to keep T threads busy.
	// --sbs (saveMem) strictly forces B = 1 to bound decoded frame RAM.
	int B = mh.saveMem ? 1 : (int) std::ceil(2.0 * T / std::max(1L, pc));
	if (!mh.saveMem)
	{
		if (const char* e = std::getenv("RELION_M11_FRAME_BATCH"))
		{
			if (e[0] != '\0') B = std::atoi(e);
		}
	}
	// at most ~1 GiB of decoded frames per worker (one 8k frame = 256 MiB)
	const int maxB = (int) std::max<long>(1L, (1L << 30) / std::max<long>(1L, pixCt * (long) sizeof(float)));
	B = mh.saveMem ? 1 : std::max(1, std::min(std::min(std::min(B, 8), maxB), fc));

	const auto tH0 = std::chrono::steady_clock::now();
	D.ensureHandles(T);
	m11::fitStats().add(m11::TIFFOPEN, since(tH0));
	if (fastFFT) D.ensureFast(T, sqMg, wOut);
	else D.ensureExtraction(T, sqMg);

	// resize to exactly B: buffers above the current batch are released
	D.frames.resize(B);
	for (int j = 0; j < B; j++)
	{
		if ((long) D.frames[j].size() != pixCt) D.frames[j].assign(pixCt, 0.f);
	}

	// particle window origins (SpaExtraction::extractMovieStackFS, no offsets)
	std::vector<int> wx0(pc), wy0(pc);
	for (long p = 0; p < pc; p++)
	{
		double xpC, ypC;
		mdt.getValue(EMDL_IMAGE_COORD_X, xpC, p);
		mdt.getValue(EMDL_IMAGE_COORD_Y, ypC, p);

		const double xpO = (int)(coordsPs * xpC / dataPs);
		const double ypO = (int)(coordsPs * ypC / dataPs);

		wx0[p] = (int)round(xpO * dataPs / moviePs) - sqMg / 2;
		wy0[p] = (int)round(ypO * dataPs / moviePs) - sqMg / 2;
	}

	if (moviePtr)
	{
		moviePtr->assign(pc, std::vector<Image<Complex>>(fc));
	}
	else
	{
		fastOut->resize(pc, fc, hOut, wOut);
	}
	std::vector<std::vector<Image<Complex>>> dummyMovie;
	std::vector<std::vector<Image<Complex>>>& movie = moviePtr ? *moviePtr : dummyMovie;

	// defect-repair seed from the canonical movie name (not the staged read path)
	const uint64_t movieKey = hashString(mh.cpuMovieName());
	double tDec = 0, tDef = 0, tExt = 0;
	m11::fitStats().add(m11::SETUP, since(t0));

	for (int b0 = 0; b0 < fc; b0 += B)
	{
		const int nb = std::min(B, fc - b0);

		// 1.+2. strip-parallel decode + gain, defect repair
		D.decodeBatch(readFn, frame0, b0, nb, T, gain, gainF, hot, hasDefect,
		              hasDefect ? MULTIDIM_ARRAY(mh.cpuDefectMask()) : 0, stockRng, movieKey, tDec, tDef);
		auto tA = std::chrono::steady_clock::now();

		// 3. particle x frame extraction (SpaExtraction::extractMovieStackFS values)
		const long etasks = (long) nb * pc;
		m11::OmpError extErr;

		#pragma omp parallel for num_threads(T) schedule(dynamic, 1)
		for (long task = 0; task < etasks; task++)
		{
			if (extErr.failed()) continue;
			try
			{
			const int j = (int)(task / pc);
			const long p = task % pc;
			const int f = b0 + j;
			const int t = omp_get_thread_num();

			const float* frame = D.frames[j].data();

			if (fastFFT)
			{
				Impl::FBuf& fb = D.fbuf[t];
				const int x0 = wx0[p], y0 = wy0[p];
				const int xl = std::min(sqMg, std::max(0, -x0));
				const int xr = std::max(xl, std::min(sqMg, (int)(W - x0)));
				const int RB = D.fRB, K = D.fK, wr = sqMg/2 + 1;

				for (int yb = 0; yb < sqMg; yb += RB)
				{
					for (int r = 0; r < RB; r++)
					{
						int yy = y0 + yb + r;
						if (yy < 0) yy = 0;
						else if (yy >= H) yy = H - 1;

						const float* row = frame + (long) yy * W;
						float* dst = fb.rowIn + (long) r * sqMg;

						const float left = row[0], right = row[W - 1];
						for (int x = 0; x < xl; x++) dst[x] = left;
						if (xr > xl) std::memcpy(dst + xl, row + x0 + xl, sizeof(float) * (xr - xl));
						for (int x = xr; x < sqMg; x++) dst[x] = right;
					}

					fftwf_execute_dft_r2c(D.fRowPlan, fb.rowIn, fb.rowOut);

					for (int k = 0; k < K; k++)
					{
						fftwf_complex* col = fb.colT + (long) k * sqMg + yb;
						for (int r = 0; r < RB; r++)
						{
							col[r][0] = fb.rowOut[(long) r * wr + k][0];
							col[r][1] = fb.rowOut[(long) r * wr + k][1];
						}
					}
				}

				fftwf_execute_dft(D.fColPlan, fb.colT, fb.colT);

				const double size = (double) sqMg * (double) sqMg;

				if (fastOut)
				{
					// float observation (stock scaling 1/size, DC = 0) and the
					// partial sums for the power normalisation and the radial
					// noise spectrum of this particle-frame
					float* o = fastOut->at(p, f);
					double pw = 0.0;
					double* sp = fastOut->specAt(p, f);
					for (int r = 0; r < wOut; r++) sp[r] = 0.0;
					const int* rb = fastOut->rbin.data();

					for (int yo = 0; yo < hOut; yo++)
					{
						const int y = yo < hOut/2 ? yo : sqMg - (hOut - yo);
						float* orow = o + 2L * yo * K;

						for (int k = 0; k < K; k++)
						{
							const fftwf_complex& c = fb.colT[(long) k * sqMg + y];
							float re = (float)(c[0] / size), im = (float)(c[1] / size);
							if (yo == 0 && k == 0) re = im = 0.f;
							orow[2*k] = re;
							orow[2*k+1] = im;
							const double n2 = (double) re * re + (double) im * im;
							pw += (k > 0 ? 2.0 : 1.0) * n2;
							const int r = rb[yo * K + k];
							if (r < wOut) sp[r] += n2;
						}
					}

					fastOut->power[(long) p * fc + f] = pw;
					continue;
				}
				Image<Complex>& out = movie[p][f];
				out = Image<Complex>(wOut, hOut);
				MultidimArray<Complex>& O = out.data;

				for (int yo = 0; yo < hOut; yo++)
				{
					const int y = yo < hOut/2 ? yo : sqMg - (hOut - yo);

					for (int k = 0; k < K; k++)
					{
						const fftwf_complex& c = fb.colT[(long) k * sqMg + y];
						DIRECT_A2D_ELEM(O, yo, k) = Complex(c[0] / size, c[1] / size);
					}
				}

				out(0,0) = Complex(0.0,0.0);
				continue;
			}

			Image<RFLOAT>& a0 = *D.aux[t];
			ParFourierTransformer& ft = *D.fts[t];
			RFLOAT* A = MULTIDIM_ARRAY(a0());

			const int x0 = wx0[p], y0 = wy0[p];
			const int xl = std::min(sqMg, std::max(0, -x0));               // [0, xl): clamped to 0
			const int xr = std::max(xl, std::min(sqMg, (int)(W - x0)));      // [xl, xr): direct

			for (int y = 0; y < sqMg; y++)
			{
				int yy = y0 + y;
				if (yy < 0) yy = 0;
				else if (yy >= H) yy = H - 1;

				const float* row = frame + (long) yy * W;
				RFLOAT* dst = A + (long) y * sqMg;

				const RFLOAT left = row[0], right = row[W - 1];
				for (int x = 0; x < xl; x++) dst[x] = left;
				for (int x = xl; x < xr; x++) dst[x] = row[x0 + x];
				for (int x = xr; x < sqMg; x++) dst[x] = right;
			}

			ft.setReal(a0());
#ifdef RELION_SINGLE_PRECISION
			fftwf_execute_dft_r2c(ft.fPlanForward, MULTIDIM_ARRAY(a0()),
					(fftwf_complex*) MULTIDIM_ARRAY(ft.fFourier));
#else
			fftw_execute_dft_r2c(ft.fPlanForward, MULTIDIM_ARRAY(a0()),
					(fftw_complex*) MULTIDIM_ARRAY(ft.fFourier));
#endif
			const unsigned long size = MULTIDIM_SIZE(a0());
			const MultidimArray<Complex>& F = ft.fFourier;
			const int h1 = YSIZE(F), w1 = XSIZE(F);

			Image<Complex>& out = movie[p][f];
			out = Image<Complex>(wOut, hOut);
			MultidimArray<Complex>& O = out.data;

			for (int yo = 0; yo < hOut; yo++)
			{
				const int y1 = yo < hOut/2 ? yo : yo - hOut;
				if (y1 >= h1/2 || y1 < -h1/2) continue;
				const int y = y1 < 0 ? y1 + h1 : y1;

				for (int x = 0; x < wOut && x < w1; x++)
				{
					Complex v = DIRECT_A2D_ELEM(F, y, x);
					v /= size;
					DIRECT_A2D_ELEM(O, yo, x) = v;
				}
			}

			out(0,0) = Complex(0.0,0.0);
			}
			catch (...) { extErr.capture(); }
		}
		extErr.rethrow();

		tExt += since(tA);
	}

	// 4. per-particle power normalisation (MicrographHandler::loadMovie)
	const auto tN = std::chrono::steady_clock::now();

	m11::OmpError normErr;
	#pragma omp parallel for num_threads(T) schedule(dynamic, 1)
	for (long p = 0; p < (moviePtr ? pc : 0); p++)
	{
		if (normErr.failed()) continue;
		try
		{
			RFLOAT scale2 = StackHelper::computePower(movie[p], false);

			for (int f = 0; f < fc; f++)
			{
				RawImage<Complex>(movie[p][f]) /= s * sqrt(scale2 / fc);
			}
		}
		catch (...) { normErr.capture(); }
	}
	normErr.rethrow();

	tDecode = tDec;
	tDefect = tDef;
	tExtract = tExt;
	tNorm = since(tN);

	m11::FitStats& st = m11::fitStats();
	st.add(m11::DECODE, tDec);
	st.add(m11::DEFECT, tDef);
	st.add(m11::EXTRACT, tExt);
	st.add(m11::NORM, tNorm);

	return true;
}


// ---------------------------------------------------------------------------
// POL-R1: fast frame recombination
// ---------------------------------------------------------------------------

bool M11FitLoader::recombine(
		const MetaDataTable& mdt, MicrographHandler& mh,
		int s_out, double outPs, double dataPs, int nthreads,
		const std::vector<std::vector<gravis::d2Vector>>& priorShift,
		const std::vector<Image<RFLOAT>>& freqWeights,
		BufferedImage<Complex>& sumStack)
{
	FileName readFn;
	bool hasGain = false, hasDefect = false, isEER = false;
	mh.prepareMovieSource(mdt, readFn, hasGain, hasDefect, isEER);

	if (isEER) return false;

	const FileName ext = readFn.getFileFormat();
	if ((ext != "tif" && ext != "tiff") || readFn.find_first_of("@:%") != std::string::npos)
	{
		return false;
	}

	const double moviePs = mh.movie_angpix;
	const double coordsPs = mh.coords_angpix;
	if (dataPs < 0) dataPs = outPs;
	if (s_out <= 0 || (s_out % 2) != 0) return false;

	// Stock recombination reads frame index f (0-based, relative to the file)
	// for track entry f; only the default frame range is reproduced here.
	if (mh.firstFrame != 0) return false;

	Impl& D = *d;
	if (!D.openTiff(readFn)) return false;

	const long pc = mdt.numberOfObjects();
	const int fc = (int) freqWeights.size();
	if (pc < 1 || fc < 1 || (long) priorShift.size() != pc) return false;
	for (long p = 0; p < pc; p++) if ((int) priorShift[p].size() < fc) return false;
	if ((long) D.dirs.size() < (long) fc) return false;

	const int sqMg = 2*(int)(0.5 * s_out * outPs / moviePs + 0.5);
	const int wOut = s_out/2 + 1, hOut = s_out;
	if (sqMg < s_out) return false;
	for (int f = 0; f < fc; f++)
	{
		if (XSIZE(freqWeights[f]()) != wOut || YSIZE(freqWeights[f]()) != hOut) return false;
	}

	const long W = D.W, H = D.H, pixCt = W * H;

	const RFLOAT* gain = 0;
	if (hasGain)
	{
		const Image<RFLOAT>& g = mh.cpuGainRef();
		if (W != XSIZE(g()) || H != YSIZE(g()))
		{
			REPORT_ERROR_STR("MovieLoader::readDense: incompatible gain reference - size is different from " << readFn);
		}
		gain = MULTIDIM_ARRAY(g());
	}

	const int T = std::max(1, nthreads);

	if (hasDefect)
	{
		const MultidimArray<bool>& m = mh.cpuDefectMask();
		if (W != XSIZE(m) || H != YSIZE(m))
		{
			REPORT_ERROR_STR("MovieLoader::readDense: incompatible defect mask - size is different from " << readFn);
		}
		D.buildDefects(m, mh.cpuDefectMaskGeneration(), T);
	}

	const RFLOAT hot = mh.hotCutoff;
	const float* gainF = 0;
	if (gain && !(hot > 0.0) && !envIs("RELION_M11_GAINF", "0") && mh.cpuGainEntry())
	{
		gainF = mh.cpuGainEntry()->floatCopy(nthreads);
	}
	const bool stockRng = envIs("RELION_M11_STOCK_RNG", "1");
	const uint64_t movieKey = hashString(mh.cpuMovieName());

	// window origins without the track (SpaExtraction::extractMovieStackFS)
	std::vector<int> bx(pc), by(pc);
	for (long p = 0; p < pc; p++)
	{
		double xpC, ypC;
		mdt.getValue(EMDL_IMAGE_COORD_X, xpC, p);
		mdt.getValue(EMDL_IMAGE_COORD_Y, ypC, p);

		const double xpO = (int)(coordsPs * xpC / dataPs);
		const double ypO = (int)(coordsPs * ypC / dataPs);

		bx[p] = (int)round(xpO * dataPs / moviePs) - sqMg / 2;
		by[p] = (int)round(ypO * dataPs / moviePs) - sqMg / 2;
	}

	// integer window offset and residual shift per particle-frame (stock
	// offsets_in -> offsets_out arithmetic)
	std::vector<int> ox((size_t) pc * fc), oy((size_t) pc * fc);
	std::vector<double> rx((size_t) pc * fc), ry((size_t) pc * fc);
	for (long p = 0; p < pc; p++)
	for (int f = 0; f < fc; f++)
	{
		const double dxM = priorShift[p][f].x * outPs / moviePs;
		const double dyM = priorShift[p][f].y * outPs / moviePs;
		const int dxI = (int)round(dxM);
		const int dyI = (int)round(dyM);
		const size_t i = (size_t) p * fc + f;
		ox[i] = bx[p] + dxI;
		oy[i] = by[p] + dyI;
		rx[i] = (dxM - dxI) * moviePs / outPs;
		ry[i] = (dyM - dyI) * moviePs / outPs;
	}

	// frames per batch: enough particle x frame tasks for T threads, at
	// most ~1 GiB of decoded frames (--sbs strictly forces B = 1)
	int B = mh.saveMem ? 1 : (int) std::ceil(2.0 * T / std::max(1L, pc));
	if (!mh.saveMem)
	{
		if (const char* e = std::getenv("RELION_R1_FRAME_BATCH"))
		{
			if (e[0] != '\0') B = std::atoi(e);
		}
	}
	const int maxB = (int) std::max<long>(1L, (1L << 30) / std::max<long>(1L, pixCt * (long) sizeof(float)));
	B = mh.saveMem ? 1 : std::max(1, std::min(std::min(std::min(B, 8), maxB), fc));

	int maxRB = 8;
	if (const char* e = std::getenv("RELION_R1_ROW_BATCH"))
	{
		if (e[0] != '\0') maxRB = std::max(1, std::atoi(e));
	}
	D.ensureHandles(T);
	D.ensureFast(T, sqMg, wOut, maxRB);

	D.frames.resize(B);
	for (int j = 0; j < B; j++)
	{
		if ((long) D.frames[j].size() != pixCt) D.frames[j].assign(pixCt, 0.f);
	}

	// particle-frame observations of one chunk (float, interleaved complex):
	// at most ~256 MiB, at least one particle x the batch
	const size_t obsFloats = (size_t) hOut * wOut * 2;
	long chunkP = (long) std::max<size_t>(1, ((size_t) 256 << 20) / (sizeof(float) * obsFloats * B));
	chunkP = std::min(chunkP, pc);
	std::vector<float>& obsBuf = D.rbuf;
	if (obsBuf.size() < obsFloats * B * chunkP) obsBuf.resize(obsFloats * B * chunkP);

	sumStack = BufferedImage<Complex>(wOut, hOut, pc);
	sumStack.fill(Complex(0,0));

	double tDec = 0, tDef = 0, tExt = 0, tSum = 0;
	const double size = (double) sqMg * (double) sqMg;
	const double xsc = 2.0 * PI / (double)(2 * (wOut - 1));
	const double ysc = 2.0 * PI / (double) hOut;

	for (int b0 = 0; b0 < fc; b0 += B)
	{
		const int nb = std::min(B, fc - b0);

		D.decodeBatch(readFn, 0, b0, nb, T, gain, gainF, hot, hasDefect,
		              hasDefect ? MULTIDIM_ARRAY(mh.cpuDefectMask()) : 0, stockRng, movieKey, tDec, tDef);

		for (long p0 = 0; p0 < pc; p0 += chunkP)
		{
			const long np = std::min(chunkP, pc - p0);

			// a) extraction + transform, one task per particle-frame
			auto tA = std::chrono::steady_clock::now();
			const long etasks = np * nb;
			m11::OmpError extErr;

			#pragma omp parallel for num_threads(T) schedule(dynamic, 1)
			for (long task = 0; task < etasks; task++)
			{
				if (extErr.failed()) continue;
				try
				{
					const long pl = task / nb;
					const int j = (int)(task % nb);
					const long p = p0 + pl;
					const int f = b0 + j;
					const int t = omp_get_thread_num();
					const size_t i = (size_t) p * fc + f;

					const float* frame = D.frames[j].data();
					Impl::FBuf& fb = D.fbuf[t];
					const int x0 = ox[i], y0 = oy[i];
					const int xl = std::min(sqMg, std::max(0, -x0));
					const int xr = std::max(xl, std::min(sqMg, (int)(W - x0)));
					const int RB = D.fRB, K = D.fK, wr = sqMg/2 + 1;

					for (int yb = 0; yb < sqMg; yb += RB)
					{
						for (int r = 0; r < RB; r++)
						{
							int yy = y0 + yb + r;
							if (yy < 0) yy = 0;
							else if (yy >= H) yy = H - 1;

							const float* row = frame + (long) yy * W;
							float* dst = fb.rowIn + (long) r * sqMg;

							const float left = row[0], right = row[W - 1];
							for (int x = 0; x < xl; x++) dst[x] = left;
							if (xr > xl) std::memcpy(dst + xl, row + x0 + xl, sizeof(float) * (xr - xl));
							for (int x = xr; x < sqMg; x++) dst[x] = right;
						}

						fftwf_execute_dft_r2c(D.fRowPlan, fb.rowIn, fb.rowOut);

						for (int k = 0; k < K; k++)
						{
							fftwf_complex* col = fb.colT + (long) k * sqMg + yb;
							for (int r = 0; r < RB; r++)
							{
								col[r][0] = fb.rowOut[(long) r * wr + k][0];
								col[r][1] = fb.rowOut[(long) r * wr + k][1];
							}
						}
					}

					fftwf_execute_dft(D.fColPlan, fb.colT, fb.colT);

					float* o = obsBuf.data() + ((size_t) pl * nb + j) * obsFloats;

					for (int yo = 0; yo < hOut; yo++)
					{
						const int y = yo < hOut/2 ? yo : sqMg - (hOut - yo);
						float* orow = o + 2L * yo * K;

						for (int k = 0; k < K; k++)
						{
							const fftwf_complex& c = fb.colT[(long) k * sqMg + y];
							orow[2*k] = c[0];
							orow[2*k+1] = c[1];
						}
					}
				}
				catch (...) { extErr.capture(); }
			}
			extErr.rethrow();
			tExt += since(tA);

			// b) residual shift, dose weight and accumulation in frame order;
			//    tasks = particle x row block (each element still sums its
			//    frames in order: deterministic for any thread count)
			tA = std::chrono::steady_clock::now();
			m11::OmpError sumErr;
			const int YB = 32;
			const int nyb = (hOut + YB - 1) / YB;
			const long stasks = np * nyb;

			// per-thread phase scratch, allocated outside the parallel region
			// (an allocation failure inside it could not be captured)
			const size_t phaseStride = 2 * (size_t) wOut + 2 * YB;
			std::vector<double> phaseScratch((size_t) T * phaseStride);

			#pragma omp parallel num_threads(T)
			{
				double* ex = phaseScratch.data() + (size_t) omp_get_thread_num() * phaseStride;
				double* ey = ex + 2 * wOut;

				#pragma omp for schedule(dynamic, 1)
				for (long task = 0; task < stasks; task++)
				{
					if (sumErr.failed()) continue;
					try
					{
						const long pl = task / nyb;
						const int ya = (int)(task % nyb) * YB;
						const int yz = std::min(hOut, ya + YB);
						const long p = p0 + pl;
						Complex* S = &sumStack(0, 0, p);

						for (int j = 0; j < nb; j++)
						{
							const int f = b0 + j;
							const size_t i = (size_t) p * fc + f;

							// Translation::shiftInFourierSpace2D(obs, -rx, -ry):
							// phase = 2 pi (x rx / w0 + yy ry / h0), separable
							for (int x = 0; x < wOut; x++)
							{
								const double a = xsc * x * rx[i];
								ex[2*x] = cos(a); ex[2*x+1] = sin(a);
							}
							for (int y = ya; y < yz; y++)
							{
								const double yy = y < hOut/2 ? y : y - hOut;
								const double a = ysc * yy * ry[i];
								ey[2*(y-ya)] = cos(a); ey[2*(y-ya)+1] = sin(a);
							}

							const float* o = obsBuf.data() + ((size_t) pl * nb + j) * obsFloats;
							const MultidimArray<RFLOAT>& Wf = freqWeights[f]();

							for (int y = ya; y < yz; y++)
							{
								const double cy = ey[2*(y-ya)], sy = ey[2*(y-ya)+1];
								const float* orow = o + 2L * y * wOut;
								const RFLOAT* wrow = &DIRECT_A2D_ELEM(Wf, y, 0);
								Complex* srow = S + (size_t) y * wOut;

								for (int x = (y == 0 ? 1 : 0); x < wOut; x++)
								{
									// e^{i(ax+ay)}
									const double ca = ex[2*x] * cy - ex[2*x+1] * sy;
									const double sa = ex[2*x] * sy + ex[2*x+1] * cy;
									const double re = orow[2*x] / size, im = orow[2*x+1] / size;
									const double w = wrow[x];
									srow[x].real += w * (re * ca - im * sa);
									srow[x].imag += w * (re * sa + im * ca);
								}
							}
						}
					}
					catch (...) { sumErr.capture(); }
				}
			}
			sumErr.rethrow();
			tSum += since(tA);
		}
	}

	tRDecode = tDec;
	tRDefect = tDef;
	tRExtract = tExt;
	tRSum = tSum;

	return true;
}
