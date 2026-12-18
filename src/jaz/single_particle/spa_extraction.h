#ifndef SPA_EXTRACTION_H
#define SPA_EXTRACTION_H

#include <src/metadata_table.h>
#include <src/image.h>
#include <src/fftw_plan_cache.h>
#include <src/jaz/image/raw_image.h>
#include <src/jaz/gravis/t2Vector.h>
#include <src/jaz/single_particle/parallel_ft.h>
#include <src/jaz/single_particle/img_proc/filter_helper.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>


class SpaExtraction
{
	public:

		struct ParticleCoordCache
		{
			int pc = 0;
			int sqMg = 0;
			double outPs = 1.0, moviePs = 1.0;
			std::vector<int> x0_base;
			std::vector<int> y0_base;

			void init(
					const MetaDataTable& mdt,
					int boxSize,
					double outPs_in,
					double coordsPs,
					double moviePs_in,
					double dataPs_in)
			{
				pc = static_cast<int>(mdt.numberOfObjects());
				outPs = outPs_in;
				moviePs = moviePs_in;
				const double dataPs = (dataPs_in < 0.0) ? outPs_in : dataPs_in;
				sqMg = 2 * static_cast<int>(0.5 * boxSize * outPs / moviePs + 0.5);

				x0_base.resize(pc);
				y0_base.resize(pc);

				for (int p = 0; p < pc; p++)
				{
					double xpC = 0.0, ypC = 0.0;
					mdt.getValue(EMDL_IMAGE_COORD_X, xpC, p);
					mdt.getValue(EMDL_IMAGE_COORD_Y, ypC, p);

					const double xpO = static_cast<int>(coordsPs * xpC / dataPs);
					const double ypO = static_cast<int>(coordsPs * ypC / dataPs);

					x0_base[p] = static_cast<int>(std::round(xpO * dataPs / moviePs)) - sqMg / 2;
					y0_base[p] = static_cast<int>(std::round(ypO * dataPs / moviePs)) - sqMg / 2;
				}
			}
		};

		// Fast interior-memcpy / exact edge-clamp patch extraction directly to float32 (for GPU H2D)
		static inline void extractPatchF32(
				const float *frame,
				int w0, int h0,
				int x0, int y0,
				int sqMg,
				float *dst)
		{
			if (x0 >= 0 && x0 + sqMg <= w0 && y0 >= 0 && y0 + sqMg <= h0)
			{
				const size_t row_bytes = static_cast<size_t>(sqMg) * sizeof(float);
				for (int y = 0; y < sqMg; y++)
				{
					const float *src_row = frame + static_cast<size_t>(y0 + y) * static_cast<size_t>(w0) + static_cast<size_t>(x0);
					std::memcpy(dst + static_cast<size_t>(y) * static_cast<size_t>(sqMg), src_row, row_bytes);
				}
			}
			else
			{
				for (int y = 0; y < sqMg; y++)
				{
					int yy = y0 + y;
					if (yy < 0) yy = 0;
					else if (yy >= h0) yy = h0 - 1;
					const float *src_row = frame + static_cast<size_t>(yy) * static_cast<size_t>(w0);
					float *dst_row = dst + static_cast<size_t>(y) * static_cast<size_t>(sqMg);
					for (int x = 0; x < sqMg; x++)
					{
						int xx = x0 + x;
						if (xx < 0) xx = 0;
						else if (xx >= w0) xx = w0 - 1;
						dst_row[x] = src_row[xx];
					}
				}
			}
		}

		// Fast interior / exact edge-clamp patch extraction directly to aligned FP64 (for CPU FFTW)
		template <typename T>
		static inline void extractPatchF64(
				const T *frame,
				int w0, int h0,
				int x0, int y0,
				int sqMg,
				double *dst)
		{
			if (x0 >= 0 && x0 + sqMg <= w0 && y0 >= 0 && y0 + sqMg <= h0)
			{
				for (int y = 0; y < sqMg; y++)
				{
					const T *src_row = frame + static_cast<size_t>(y0 + y) * static_cast<size_t>(w0) + static_cast<size_t>(x0);
					double *dst_row = dst + static_cast<size_t>(y) * static_cast<size_t>(sqMg);
					for (int x = 0; x < sqMg; x++)
					{
						dst_row[x] = static_cast<double>(src_row[x]);
					}
				}
			}
			else
			{
				for (int y = 0; y < sqMg; y++)
				{
					int yy = y0 + y;
					if (yy < 0) yy = 0;
					else if (yy >= h0) yy = h0 - 1;
					const T *src_row = frame + static_cast<size_t>(yy) * static_cast<size_t>(w0);
					double *dst_row = dst + static_cast<size_t>(y) * static_cast<size_t>(sqMg);
					for (int x = 0; x < sqMg; x++)
					{
						int xx = x0 + x;
						if (xx < 0) xx = 0;
						else if (xx >= w0) xx = w0 - 1;
						dst_row[x] = static_cast<double>(src_row[xx]);
					}
				}
			}
		}

		// Exact match to ParFourierTransformer (/ (sqMg*sqMg)) + FilterHelper::cropCorner2D (negative Nyquist) + zero DC
		static inline void cropAndNormalizeR2C(
				const fftw_complex *src,
				int sqMg,
				int boxSize,
				Complex *dst)
		{
			const int sh_in  = sqMg / 2 + 1;
			const int sh_out = boxSize / 2 + 1;
			const double scale = static_cast<double>(sqMg) * static_cast<double>(sqMg);

			if (sqMg == boxSize)
			{
				const size_t n2d = static_cast<size_t>(boxSize) * static_cast<size_t>(sh_out);
				for (size_t k = 0; k < n2d; k++)
				{
					dst[k].real = static_cast<RFLOAT>(src[k][0] / scale);
					dst[k].imag = static_cast<RFLOAT>(src[k][1] / scale);
				}
				dst[0] = Complex(0.0, 0.0);
				return;
			}

			// Exact match to FilterHelper::cropCorner2D(aux1, boxSize/2+1, boxSize) in filter_helper.cpp:385-408
			// Negative Nyquist: y1 = (y < h/2) ? y : (y - h)
			const int half_out = boxSize / 2;
			const int half_in  = sqMg / 2;
			const int copy_x   = std::min(sh_in, sh_out);

			for (int y_out = 0; y_out < boxSize; y_out++)
			{
				const int y1 = (y_out < half_out) ? y_out : (y_out - boxSize);
				Complex *dst_row = dst + static_cast<size_t>(y_out) * static_cast<size_t>(sh_out);

				if (y1 < half_in && y1 >= -half_in)
				{
					const int y_in = (y1 < 0) ? (y1 + sqMg) : y1;
					const fftw_complex *src_row = src + static_cast<size_t>(y_in) * static_cast<size_t>(sh_in);
					for (int x = 0; x < copy_x; x++)
					{
						dst_row[x].real = static_cast<RFLOAT>(src_row[x][0] / scale);
						dst_row[x].imag = static_cast<RFLOAT>(src_row[x][1] / scale);
					}
					for (int x = copy_x; x < sh_out; x++)
					{
						dst_row[x] = Complex(0.0, 0.0);
					}
				}
				else
				{
					for (int x = 0; x < sh_out; x++)
					{
						dst_row[x] = Complex(0.0, 0.0);
					}
				}
			}

			dst[0] = Complex(0.0, 0.0);
		}

		// Extract a streamed batch of decoded frames [f_start .. f_start + count - 1]
		// directly into movie[p][f] across ALL num_threads using aligned 1-thread FFTW plans.
		static void extractBatchToMovieFS(
				const ParticleCoordCache& coords,
				const std::vector<std::vector<float>>& batch_frames,
				int w0, int h0,
				int f_start, int count,
				int boxSize,
				const std::vector<std::vector<gravis::d2Vector>>* offsets_in,
				std::vector<std::vector<gravis::d2Vector>>* offsets_out,
				std::vector<std::vector<Image<Complex>>>& out_movie,
				int num_threads)
		{
			const int pc = coords.pc;
			if (pc == 0 || count <= 0) return;

			const int sqMg = coords.sqMg;
			const int sh_sq = sqMg / 2 + 1;
			const int sh_out = boxSize / 2 + 1;
			const double out_over_mov = coords.outPs / coords.moviePs;
			const double mov_over_out = coords.moviePs / coords.outPs;
			const bool has_offsets = (offsets_in != NULL && offsets_out != NULL);

			if (num_threads < 1) num_threads = 1;
			fftw_plan plan = relion_fftw::AlignedPlanCache2D::getR2C(sqMg, sqMg);

			const long long total = static_cast<long long>(count) * static_cast<long long>(pc);

			#pragma omp parallel num_threads(num_threads) if(num_threads > 1 && total > 1)
			{
				relion_fftw::AlignedBuffer<double> real_buf(static_cast<size_t>(sqMg) * static_cast<size_t>(sqMg));
				relion_fftw::AlignedBuffer<fftw_complex> fft_buf(static_cast<size_t>(sqMg) * static_cast<size_t>(sh_sq));
				double *r_ptr = real_buf.data();
				fftw_complex *c_ptr = fft_buf.data();

				#pragma omp for schedule(static)
				for (long long idx = 0; idx < total; idx++)
				{
					const int b = static_cast<int>(idx / pc);
					const int p = static_cast<int>(idx - static_cast<long long>(b) * pc);
					const int f = f_start + b;

					int x0 = coords.x0_base[p];
					int y0 = coords.y0_base[p];

					if (has_offsets)
					{
						const double dxM = (*offsets_in)[p][f].x * out_over_mov;
						const double dyM = (*offsets_in)[p][f].y * out_over_mov;
						const int dxI = static_cast<int>(std::round(dxM));
						const int dyI = static_cast<int>(std::round(dyM));
						x0 += dxI;
						y0 += dyI;
						(*offsets_out)[p][f] = gravis::d2Vector((dxM - dxI) * mov_over_out, (dyM - dyI) * mov_over_out);
					}

					extractPatchF64(batch_frames[b].data(), w0, h0, x0, y0, sqMg, r_ptr);
					fftw_execute_dft_r2c(plan, r_ptr, c_ptr);

					out_movie[p][f].data.resizeNoCp(1, 1, boxSize, sh_out);
					out_movie[p][f].data.xinit = 0;
					out_movie[p][f].data.yinit = 0;
					cropAndNormalizeR2C(c_ptr, sqMg, boxSize, MULTIDIM_ARRAY(out_movie[p][f].data));
				}
			}
		}

		// Legacy full-movie extraction API (now parallelized across (f, p) with aligned FFTW!)
		template <typename T>
		static std::vector<std::vector<Image<Complex>>> extractMovieStackFS(
				const MetaDataTable& mdt, 
				const RawImage<T>& movie,
				int boxSize,
				double outPs, double coordsPs, double moviePs, double dataPs,
				const std::vector<std::vector<gravis::d2Vector>>* offsets_in,
				std::vector<std::vector<gravis::d2Vector>>* offsets_out,
				int num_threads);
};

template <typename T>
std::vector<std::vector<Image<Complex>>> SpaExtraction::extractMovieStackFS(
		const MetaDataTable& mdt, 
		const RawImage<T>& movie,
		int boxSize,
		double outPs, double coordsPs, double moviePs, double dataPs,
		const std::vector<std::vector<gravis::d2Vector>>* offsets_in,
		std::vector<std::vector<gravis::d2Vector>>* offsets_out,
		int num_threads)
{
	const int pc = static_cast<int>(mdt.numberOfObjects());
	const int w0 = static_cast<int>(movie.xdim);
	const int h0 = static_cast<int>(movie.ydim);
	const int fc = static_cast<int>(movie.zdim);

	std::vector<std::vector<Image<Complex>>> out(pc);
	for (int p = 0; p < pc; p++)
	{
		out[p].resize(fc);
	}
	if (pc == 0 || fc == 0) return out;

	ParticleCoordCache coords;
	coords.init(mdt, boxSize, outPs, coordsPs, moviePs, dataPs);

	const int sqMg = coords.sqMg;
	const int sh_sq = sqMg / 2 + 1;
	const int sh_out = boxSize / 2 + 1;
	const double out_over_mov = coords.outPs / coords.moviePs;
	const double mov_over_out = coords.moviePs / coords.outPs;
	const bool has_offsets = (offsets_in != NULL && offsets_out != NULL);

	if (num_threads < 1) num_threads = 1;
	fftw_plan plan = relion_fftw::AlignedPlanCache2D::getR2C(sqMg, sqMg);

	const long long total = static_cast<long long>(fc) * static_cast<long long>(pc);

	#pragma omp parallel num_threads(num_threads) if(num_threads > 1 && total > 1)
	{
		relion_fftw::AlignedBuffer<double> real_buf(static_cast<size_t>(sqMg) * static_cast<size_t>(sqMg));
		relion_fftw::AlignedBuffer<fftw_complex> fft_buf(static_cast<size_t>(sqMg) * static_cast<size_t>(sh_sq));
		double *r_ptr = real_buf.data();
		fftw_complex *c_ptr = fft_buf.data();

		#pragma omp for schedule(static)
		for (long long idx = 0; idx < total; idx++)
		{
			const int f = static_cast<int>(idx / pc);
			const int p = static_cast<int>(idx - static_cast<long long>(f) * pc);

			int x0 = coords.x0_base[p];
			int y0 = coords.y0_base[p];

			if (has_offsets)
			{
				const double dxM = (*offsets_in)[p][f].x * out_over_mov;
				const double dyM = (*offsets_in)[p][f].y * out_over_mov;
				const int dxI = static_cast<int>(std::round(dxM));
				const int dyI = static_cast<int>(std::round(dyM));
				x0 += dxI;
				y0 += dyI;
				(*offsets_out)[p][f] = gravis::d2Vector((dxM - dxI) * mov_over_out, (dyM - dyI) * mov_over_out);
			}

			const T *frame_ptr = movie.getData() + static_cast<size_t>(f) * static_cast<size_t>(w0) * static_cast<size_t>(h0);
			extractPatchF64(frame_ptr, w0, h0, x0, y0, sqMg, r_ptr);
			fftw_execute_dft_r2c(plan, r_ptr, c_ptr);

			out[p][f].data.resizeNoCp(1, 1, boxSize, sh_out);
			out[p][f].data.xinit = 0;
			out[p][f].data.yinit = 0;
			cropAndNormalizeR2C(c_ptr, sqMg, boxSize, MULTIDIM_ARRAY(out[p][f].data));
		}
	}

	return out;
}


#endif
