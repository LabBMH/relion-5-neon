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

#include <src/jaz/single_particle/stack_helper.h>
#include <src/jaz/single_particle/slice_helper.h>
#include <src/projector.h>
#include <src/jaz/single_particle/img_proc/filter_helper.h>
#include <src/jaz/single_particle/Fourier_helper.h>
#include <src/jaz/optimization/nelder_mead.h>
#include <src/jaz/gravis/t4Matrix.h>
#include <src/jaz/single_particle/image_log.h>
#include <src/fftw.h>
#include <src/micrograph_model.h>
#include <src/jaz/single_particle/resampling_helper.h>
#include <src/jaz/single_particle/parallel_ft.h>
#include <src/jaz/single_particle/new_ft.h>
#include <src/mrcs_reader.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <omp.h>

using namespace gravis;

namespace
{

// Cache of 1-threaded, SIMD-aligned forward-only 2D r2c FFTW plans keyed by (ny, nx).
// Restores AVX2/AVX-512 SIMD (no FFTW_UNALIGNED) and executes lock-free across OpenMP threads.
class AlignedR2CPlanCache2D
{
public:
#ifdef RELION_SINGLE_PRECISION
	using PlanT = fftwf_plan;
#else
	using PlanT = fftw_plan;
#endif

	PlanT get(int ny, int nx)
	{
		const std::pair<int, int> key(ny, nx);
		{
			std::shared_lock<std::shared_mutex> rlock(mtx_);
			auto it = plans_.find(key);
			if (it != plans_.end())
				return it->second;
		}

		std::unique_lock<std::shared_mutex> wlock(mtx_);
		auto it = plans_.find(key);
		if (it != plans_.end())
			return it->second;

		const size_t n_real = static_cast<size_t>(ny) * static_cast<size_t>(nx);
		const size_t n_cplx = static_cast<size_t>(ny) * static_cast<size_t>(nx / 2 + 1);
		PlanT plan = nullptr;

		#pragma omp critical(FourierTransformer_fftw_plan)
		{
			const int savedThreads = FourierTransformer::getFftwPlanThreads();
#if defined(MKLFFT) || defined(HAVE_FFTW_THREADS)
			if (savedThreads != 1)
			{
#ifdef RELION_SINGLE_PRECISION
				fftwf_plan_with_nthreads(1);
#else
				fftw_plan_with_nthreads(1);
#endif
			}
#endif
#ifdef RELION_SINGLE_PRECISION
			float *dr = static_cast<float *>(fftwf_malloc(n_real * sizeof(float)));
			fftwf_complex *dc = static_cast<fftwf_complex *>(fftwf_malloc(n_cplx * sizeof(fftwf_complex)));
			if (dr != nullptr && dc != nullptr)
				plan = fftwf_plan_dft_r2c_2d(ny, nx, dr, dc, FFTW_ESTIMATE);
			if (dr != nullptr) fftwf_free(dr);
			if (dc != nullptr) fftwf_free(dc);
#else
			double *dr = static_cast<double *>(fftw_malloc(n_real * sizeof(double)));
			fftw_complex *dc = static_cast<fftw_complex *>(fftw_malloc(n_cplx * sizeof(fftw_complex)));
			if (dr != nullptr && dc != nullptr)
				plan = fftw_plan_dft_r2c_2d(ny, nx, dr, dc, FFTW_ESTIMATE);
			if (dr != nullptr) fftw_free(dr);
			if (dc != nullptr) fftw_free(dc);
#endif
#if defined(MKLFFT) || defined(HAVE_FFTW_THREADS)
			if (savedThreads != 1)
			{
#ifdef RELION_SINGLE_PRECISION
				fftwf_plan_with_nthreads(savedThreads);
#else
				fftw_plan_with_nthreads(savedThreads);
#endif
			}
#endif
		}

		if (plan == nullptr)
			REPORT_ERROR("StackHelper: failed to create aligned 2D FFTW r2c plan.");

		plans_[key] = plan;
		return plan;
	}

	~AlignedR2CPlanCache2D()
	{
		#pragma omp critical(FourierTransformer_fftw_plan)
		{
			for (auto &kv : plans_)
			{
				if (kv.second != nullptr)
				{
#ifdef RELION_SINGLE_PRECISION
					fftwf_destroy_plan(kv.second);
#else
					fftw_destroy_plan(kv.second);
#endif
				}
			}
			plans_.clear();
		}
	}

private:
	std::shared_mutex mtx_;
	std::map<std::pair<int, int>, PlanT> plans_;
};

AlignedR2CPlanCache2D &getAlignedR2CPlanCache2D()
{
	static AlignedR2CPlanCache2D cache;
	return cache;
}

struct AlignedScratch2D
{
	RFLOAT *buf_r = nullptr;
	Complex *buf_c = nullptr;
	size_t cap_r = 0;
	size_t cap_c = 0;

	void ensure(size_t nr, size_t nc)
	{
		if (nr > cap_r)
		{
#ifdef RELION_SINGLE_PRECISION
			if (buf_r) fftwf_free(buf_r);
			buf_r = static_cast<RFLOAT *>(fftwf_malloc(nr * sizeof(RFLOAT)));
#else
			if (buf_r) fftw_free(buf_r);
			buf_r = static_cast<RFLOAT *>(fftw_malloc(nr * sizeof(RFLOAT)));
#endif
			cap_r = buf_r ? nr : 0;
		}
		if (nc > cap_c)
		{
#ifdef RELION_SINGLE_PRECISION
			if (buf_c) fftwf_free(buf_c);
			buf_c = static_cast<Complex *>(fftwf_malloc(nc * sizeof(Complex)));
#else
			if (buf_c) fftw_free(buf_c);
			buf_c = static_cast<Complex *>(fftw_malloc(nc * sizeof(Complex)));
#endif
			cap_c = buf_c ? nc : 0;
		}
		if (!buf_r || !buf_c)
			REPORT_ERROR("StackHelper: failed to allocate aligned FFTW scratch buffers.");
	}

	~AlignedScratch2D()
	{
#ifdef RELION_SINGLE_PRECISION
		if (buf_r) fftwf_free(buf_r);
		if (buf_c) fftwf_free(buf_c);
#else
		if (buf_r) fftw_free(buf_r);
		if (buf_c) fftw_free(buf_c);
#endif
	}
};

} // anonymous namespace


std::vector<MetaDataTable> StackHelper::splitByMicrographName(const MetaDataTable& mdt)
{
	std::vector<MetaDataTable> out(0);

	if (!mdt.containsLabel(EMDL_MICROGRAPH_NAME))
	{
		REPORT_ERROR("StackHelper::splitByMicrographName: "
					 + EMDL::label2Str(EMDL_MICROGRAPH_NAME)
					 + " missing from MetaDataTable.\n");
	}

	MetaDataTable md2(mdt);
	md2.newSort(EMDL_MICROGRAPH_NAME);

	const long lc = md2.numberOfObjects();
	std::string lastName = "", curName;
	long curInd = -1;

	for (int i = 0; i < lc; i++)
	{
		md2.getValue(EMDL_MICROGRAPH_NAME, curName, i);

		if (curName != lastName)
		{
			lastName = curName;
			curInd++;
			out.push_back(MetaDataTable());
		}

		out[curInd].addObject(md2.getObject(i));
	}

	for (int i = 0; i <= curInd; i++)
	{
		out[i].newSort(EMDL_IMAGE_NAME, false, false, true);
	}

	return out;
}

MetaDataTable StackHelper::merge(const std::vector<MetaDataTable> &mdts)
{
	MetaDataTable out;

	for (int i = 0; i < mdts.size(); i++)
	{
		out.append(mdts[i]);
	}

	return out;
}

std::vector<MetaDataTable> StackHelper::splitByStack(const MetaDataTable* mdt)
{
	std::vector<MetaDataTable> out(0);

	if (!mdt->containsLabel(EMDL_IMAGE_NAME))
	{
		REPORT_ERROR("StackHelper::splitByStack: "+EMDL::label2Str(EMDL_IMAGE_NAME)+" missing in meta_data_table.\n");
	}

	std::string testString;
	mdt->getValue(EMDL_IMAGE_NAME, testString, 0);

	if (testString.find("@") < 0)
	{
		REPORT_ERROR("StackHelper::splitByStack: "+EMDL::label2Str(EMDL_IMAGE_NAME)+" does not contain an '@'.\n");
	}

	MetaDataTable md2(*mdt);
	md2.newSort(EMDL_IMAGE_NAME, false, true);

	const long lc = md2.numberOfObjects();
	std::string lastName = "", curName, curFullName;
	long curInd = -1;

	for (int i = 0; i < lc; i++)
	{
		md2.getValue(EMDL_IMAGE_NAME, curFullName, i);

		curName = curFullName.substr(curFullName.find("@")+1);

		if (curName != lastName)
		{
			lastName = curName;
			curInd++;
			out.push_back(MetaDataTable());
		}

		out[curInd].addObject(md2.getObject(i));
	}

	for (int i = 0; i <= curInd; i++)
	{
		out[i].newSort(EMDL_IMAGE_NAME, false, false, true);
	}

	return out;
}

std::vector<Image<RFLOAT> > StackHelper::loadStack(const MetaDataTable* mdt, std::string path, int threads)
{
	std::vector<Image<RFLOAT>> out(mdt->numberOfObjects());
	const long ic = mdt->numberOfObjects();

	std::string name, fullName;
	mdt->getValue(EMDL_IMAGE_NAME, fullName, 0);
	name = fullName.substr(fullName.find("@")+1);

	if (path != "")
	{
		name = path + "/" + name.substr(name.find_last_of("/")+1);
	}

	#pragma omp parallel for num_threads(threads)
	for (long i = 0; i < ic; i++)
	{
		std::string sliceName;
		mdt->getValue(EMDL_IMAGE_NAME, sliceName, i);	
		out[i].read(sliceName, true, -1, false, true);
	}

	return out;
}

std::vector<Image<Complex> > StackHelper::transformLoadedStackFS(
		std::vector<MultidimArray<RFLOAT> >& realImgs,
		const MetaDataTable& mdt,
		int threads, bool centerParticle, ObservationModel* obs)
{
	const long ic = static_cast<long>(realImgs.size());
	std::vector<Image<Complex> > out(ic);

	if (ic == 0)
		return out;

	if (centerParticle && obs == 0)
	{
		REPORT_ERROR("StackHelper::transformLoadedStackFS: centering particles requires an observation model.");
	}

	if (threads < 1) threads = 1;

	AlignedR2CPlanCache2D &planCache = getAlignedR2CPlanCache2D();
	std::atomic<bool> failed(false);
	std::exception_ptr first_exc = nullptr;

	#pragma omp parallel num_threads(threads)
	{
		AlignedScratch2D scratch;
		std::vector<RFLOAT> cx, sx;

		#pragma omp for schedule(static)
		for (long i = 0; i < ic; i++)
		{
			if (failed.load(std::memory_order_relaxed))
				continue;
			try
			{
				MultidimArray<RFLOAT> &inArr = realImgs[i];
				const int ny = static_cast<int>(inArr.ydim);
				const int nx = static_cast<int>(inArr.xdim);
				const int nh = nx / 2 + 1;
				const size_t n_real = static_cast<size_t>(ny) * static_cast<size_t>(nx);
				const size_t n_cplx = static_cast<size_t>(ny) * static_cast<size_t>(nh);

				out[i].data.resizeNoCp(1, 1, ny, nh);

				AlignedR2CPlanCache2D::PlanT plan = planCache.get(ny, nx);

				RFLOAT *inPtr = MULTIDIM_ARRAY(inArr);
				Complex *outPtr = MULTIDIM_ARRAY(out[i].data);

#ifdef RELION_SINGLE_PRECISION
				const bool in_aligned = (fftwf_alignment_of(inPtr) == 0);
				const bool out_aligned = (fftwf_alignment_of(reinterpret_cast<float *>(outPtr)) == 0);
#else
				const bool in_aligned = (fftw_alignment_of(inPtr) == 0);
				const bool out_aligned = (fftw_alignment_of(reinterpret_cast<double *>(outPtr)) == 0);
#endif
				RFLOAT *exec_in = inPtr;
				Complex *exec_out = outPtr;

				if (!in_aligned || !out_aligned)
				{
					scratch.ensure(n_real, n_cplx);
					if (!in_aligned)
					{
						std::memcpy(scratch.buf_r, inPtr, n_real * sizeof(RFLOAT));
						exec_in = scratch.buf_r;
					}
					if (!out_aligned)
					{
						exec_out = scratch.buf_c;
					}
				}

#ifdef RELION_SINGLE_PRECISION
				fftwf_execute_dft_r2c(plan, exec_in, reinterpret_cast<fftwf_complex *>(exec_out));
#else
				fftw_execute_dft_r2c(plan, exec_in, reinterpret_cast<fftw_complex *>(exec_out));
#endif

				const RFLOAT scale = static_cast<RFLOAT>(n_real);
				bool do_shift = false;
				RFLOAT xshift = 0.0, yshift = 0.0;

				if (centerParticle)
				{
					const int optGroup = obs->getOpticsGroup(mdt, i);
					const double angpix = obs->getPixelSize(optGroup);

					double xoff = 0.0, yoff = 0.0;
					mdt.getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, xoff, i);
					mdt.getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, yoff, i);

					xoff /= angpix;
					yoff /= angpix;

					xshift = static_cast<RFLOAT>((xoff - ny / 2) / static_cast<double>(-ny));
					yshift = static_cast<RFLOAT>((yoff - ny / 2) / static_cast<double>(-ny));
					do_shift = !(ABS(xshift) < XMIPP_EQUAL_ACCURACY && ABS(yshift) < XMIPP_EQUAL_ACCURACY);
				}

				if (do_shift)
				{
					if (static_cast<int>(cx.size()) < nh)
					{
						cx.resize(nh);
						sx.resize(nh);
					}
					const RFLOAT twopi_x = (RFLOAT)(2.0 * PI) * xshift;
					const RFLOAT twopi_y = (RFLOAT)(2.0 * PI) * yshift;
					for (int j = 0; j < nh; j++)
					{
#ifdef RELION_SINGLE_PRECISION
						SINCOSF(twopi_x * static_cast<RFLOAT>(j), &sx[j], &cx[j]);
#else
						SINCOS(twopi_x * static_cast<RFLOAT>(j), &sx[j], &cx[j]);
#endif
					}

					for (int y = 0; y < ny; y++)
					{
						const RFLOAT yy = (y < nh) ? static_cast<RFLOAT>(y) : static_cast<RFLOAT>(y - ny);
						RFLOAT sy, cy;
#ifdef RELION_SINGLE_PRECISION
						SINCOSF(twopi_y * yy, &sy, &cy);
#else
						SINCOS(twopi_y * yy, &sy, &cy);
#endif
						const Complex *src_row = exec_out + static_cast<size_t>(y) * static_cast<size_t>(nh);
						Complex *dst_row = outPtr + static_cast<size_t>(y) * static_cast<size_t>(nh);
						for (int j = 0; j < nh; j++)
						{
							const RFLOAT c = src_row[j].real / scale;
							const RFLOAT d = src_row[j].imag / scale;
							const RFLOAT a = cx[j] * cy - sx[j] * sy;
							const RFLOAT b = sx[j] * cy + cx[j] * sy;
							dst_row[j].real = a * c - b * d;
							dst_row[j].imag = a * d + b * c;
						}
					}
				}
				else
				{
					for (size_t k = 0; k < n_cplx; k++)
					{
						outPtr[k].real = exec_out[k].real / scale;
						outPtr[k].imag = exec_out[k].imag / scale;
					}
				}
			}
			catch (...)
			{
				failed.store(true, std::memory_order_relaxed);
				#pragma omp critical(StackHelper_transformLoadedStackFS_exc)
				{
					if (!first_exc)
						first_exc = std::current_exception();
				}
			}
		}
	}

	if (first_exc)
		std::rethrow_exception(first_exc);

	return out;
}

std::vector<Image<Complex> > StackHelper::loadStackFS(
		const MetaDataTable& mdt, std::string path,
		int threads, bool centerParticle, ObservationModel* obs)
{
	return loadStackFS(mdt, path, threads, centerParticle, obs, nullptr, false);
}

std::vector<Image<Complex> > StackHelper::loadStackFS(
		const MetaDataTable& mdt, std::string path,
		int threads, bool centerParticle, ObservationModel* obs,
		MrcsFastReader::MrcsFdCache *fd_cache, bool advise_dontneed)
{
	const long ic = mdt.numberOfObjects();
	if (ic == 0)
		return std::vector<Image<Complex> >();

	if (centerParticle && obs == 0)
	{
		REPORT_ERROR("StackHelper::loadStackFS: centering particles requires an observation model.");
	}

	if (threads < 1) threads = 1;

	struct StackGroup
	{
		FileName fn_stack;
		std::vector<MrcsFastReader::SliceRequest> reqs;
	};

	std::unordered_map<std::string, size_t> stack_to_idx;
	std::vector<StackGroup> stack_groups;
	std::vector<size_t> fallback_indices;
	std::vector<FileName> slice_names(ic);

	for (long i = 0; i < ic; i++)
	{
		std::string sliceName;
		mdt.getValue(EMDL_IMAGE_NAME, sliceName, i);
		slice_names[i] = sliceName;

		long int imgno = 0;
		FileName fn_stack;
		slice_names[i].decompose(imgno, fn_stack);

		if (MrcsFastReader::isFastMrcsEligible(fn_stack, imgno))
		{
			auto it = stack_to_idx.find(fn_stack);
			size_t gidx;
			if (it == stack_to_idx.end())
			{
				gidx = stack_groups.size();
				stack_to_idx[fn_stack] = gidx;
				stack_groups.push_back(StackGroup{fn_stack, {}});
			}
			else
			{
				gidx = it->second;
			}
			stack_groups[gidx].reqs.push_back(MrcsFastReader::SliceRequest{imgno - 1, static_cast<size_t>(i)});
		}
		else
		{
			fallback_indices.push_back(static_cast<size_t>(i));
		}
	}

	std::vector<MultidimArray<RFLOAT> > realImgs(ic);

	const size_t ng = stack_groups.size();
	if (ng == 1)
	{
		auto &reqs = stack_groups[0].reqs;
		if (reqs.size() > 1)
		{
			std::sort(reqs.begin(), reqs.end(),
				[](const MrcsFastReader::SliceRequest &a, const MrcsFastReader::SliceRequest &b) {
					return (a.slice_idx != b.slice_idx) ? (a.slice_idx < b.slice_idx) : (a.dst_index < b.dst_index);
				});
		}
		std::vector<uint8_t> raw_buf;
		bool ok = MrcsFastReader::readSortedStackRaw(
			stack_groups[0].fn_stack, reqs, raw_buf,
			[&](size_t dst_idx, const uint8_t *raw_slice, const MrcsFastReader::MrcsStackMeta &meta) -> bool
			{
				MultidimArray<RFLOAT> &dst = realImgs[dst_idx];
				dst.resizeNoCp(1, 1, meta.ny, meta.nx);
				const size_t npix = static_cast<size_t>(meta.nx) * static_cast<size_t>(meta.ny);
				MrcsFastReader::decodeSlice<RFLOAT>(raw_slice, npix, meta.mode, meta.swap, MULTIDIM_ARRAY(dst));
				return true;
			},
			advise_dontneed, (8ULL << 20), fd_cache);
		if (!ok)
		{
			for (size_t r = 0; r < reqs.size(); r++)
				fallback_indices.push_back(reqs[r].dst_index);
		}
	}
	else if (ng > 1)
	{
		const int io_threads = std::min<int>(threads, std::min<int>(static_cast<int>(ng), 4));
		std::vector<std::vector<size_t> > thr_fb(io_threads);
		std::atomic<bool> failed(false);
		std::exception_ptr first_exc = nullptr;

		#pragma omp parallel num_threads(io_threads)
		{
			const int tid = omp_get_thread_num();
			std::vector<uint8_t> raw_buf;
			#pragma omp for schedule(dynamic, 1)
			for (size_t g = 0; g < ng; g++)
			{
				if (failed.load(std::memory_order_relaxed))
					continue;
				try
				{
					auto &reqs = stack_groups[g].reqs;
					if (reqs.size() > 1)
					{
						std::sort(reqs.begin(), reqs.end(),
							[](const MrcsFastReader::SliceRequest &a, const MrcsFastReader::SliceRequest &b) {
								return (a.slice_idx != b.slice_idx) ? (a.slice_idx < b.slice_idx) : (a.dst_index < b.dst_index);
							});
					}
					bool ok = MrcsFastReader::readSortedStackRaw(
						stack_groups[g].fn_stack, reqs, raw_buf,
						[&](size_t dst_idx, const uint8_t *raw_slice, const MrcsFastReader::MrcsStackMeta &meta) -> bool
						{
							MultidimArray<RFLOAT> &dst = realImgs[dst_idx];
							dst.resizeNoCp(1, 1, meta.ny, meta.nx);
							const size_t npix = static_cast<size_t>(meta.nx) * static_cast<size_t>(meta.ny);
							MrcsFastReader::decodeSlice<RFLOAT>(raw_slice, npix, meta.mode, meta.swap, MULTIDIM_ARRAY(dst));
							return true;
						},
						advise_dontneed, (8ULL << 20), fd_cache);
					if (!ok)
					{
						for (size_t r = 0; r < reqs.size(); r++)
							thr_fb[tid].push_back(reqs[r].dst_index);
					}
				}
				catch (...)
				{
					failed.store(true, std::memory_order_relaxed);
					#pragma omp critical(StackHelper_loadStackFS_exc)
					{
						if (!first_exc)
							first_exc = std::current_exception();
					}
				}
			}
		}
		if (first_exc)
			std::rethrow_exception(first_exc);
		for (int t = 0; t < io_threads; t++)
			fallback_indices.insert(fallback_indices.end(), thr_fb[t].begin(), thr_fb[t].end());
	}

	if (!fallback_indices.empty())
	{
		std::atomic<bool> failed(false);
		std::exception_ptr first_exc = nullptr;

		#pragma omp parallel for num_threads(threads)
		for (size_t k = 0; k < fallback_indices.size(); k++)
		{
			if (failed.load(std::memory_order_relaxed))
				continue;
			try
			{
				const size_t idx = fallback_indices[k];
				Image<RFLOAT> in;
				in.read(slice_names[idx], true, -1, false, true);
				realImgs[idx] = std::move(in.data);
			}
			catch (...)
			{
				failed.store(true, std::memory_order_relaxed);
				#pragma omp critical(StackHelper_loadStackFS_fb_exc)
				{
					if (!first_exc)
						first_exc = std::current_exception();
				}
			}
		}
		if (first_exc)
			std::rethrow_exception(first_exc);
	}

	return transformLoadedStackFS(realImgs, mdt, threads, centerParticle, obs);
}

void StackHelper::saveStack(std::vector<Image<RFLOAT> > &stack, std::string fn)
{
	const int w = stack[0].data.xdim;
	const int h = stack[0].data.ydim;
	const int c = stack.size();

	Image<RFLOAT> img(w,h,1,c);

	for (int i = 0; i < c; i++)
	{
		SliceHelper::insertStackSlice(stack[i], img, i);
	}

	img.write(fn);
}

std::vector<std::vector<Image<RFLOAT> > > StackHelper::loadMovieStack(const MetaDataTable* mdt, std::string moviePath)
{
	std::vector<std::vector<Image<RFLOAT> > > out(mdt->numberOfObjects());
	const long pc = mdt->numberOfObjects();

	std::string name, fullName, movieName;
	mdt->getValue(EMDL_IMAGE_NAME, fullName, 0);
	mdt->getValue(EMDL_MICROGRAPH_NAME, movieName, 0);
	name = fullName.substr(fullName.find("@")+1);

	std::string finName;

	if (moviePath == "")
	{
		finName = name;
	}
	else
	{
		finName = moviePath + "/" + movieName.substr(movieName.find_last_of("/")+1);
	}

	std::cout << "loading real: " << finName << "\n";

	Image<RFLOAT> in;
	in.read(finName);

	std::cout << "size = " << in.data.xdim << "x" << in.data.ydim << "x" << in.data.zdim << "x" << in.data.ndim << "\n";
	std::cout << "pc = " << pc << "\n";

	const int fc = in.data.ndim / pc;

	const int w = in.data.xdim;
	const int h = in.data.ydim;

	for (long p = 0; p < pc; p++)
	{
		out[p] = std::vector<Image<RFLOAT> >(fc);

		for (long f = 0; f < fc; f++)
		{
			out[p][f] = Image<RFLOAT>(w,h);
			SliceHelper::extractStackSlice(in, out[p][f], f*pc + p);
		}
	}

	return out;
}

std::vector<Image<Complex> > StackHelper::FourierTransform(std::vector<Image<RFLOAT> >& stack)
{
	std::vector<Image<Complex> > out(stack.size());
	const long ic = stack.size();

	for (long i = 0; i < ic; i++)
	{
		FourierTransformer ft;
		ft.FourierTransform(stack[i].data, out[i].data);
	}

	return out;
}

std::vector<Image<RFLOAT> > StackHelper::inverseFourierTransform(std::vector<Image<Complex> >& stack)
{
	std::vector<Image<RFLOAT> > out(stack.size());
	const long ic = stack.size();

	const int h = stack[0].data.ydim;
	const int ww = stack[0].data.xdim;
	const int w = 2*(ww - 1);

	for (long i = 0; i < ic; i++)
	{
		out[i] = Image<RFLOAT>(w,h);

		FourierTransformer ft;
		ft.inverseFourierTransform(stack[i].data, out[i].data);
	}

	return out;
}

Image<RFLOAT> StackHelper::toSingleImage(const std::vector<Image<RFLOAT>> stack)
{
	const int s = stack.size();

	if (s < 1) return Image<RFLOAT>(0,0,0);

	const int w = stack[0].data.xdim;
	const int h = stack[0].data.ydim;

	Image<RFLOAT> out(w,h,1,s);

	for (int n = 0; n < s; n++)
	{
		for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			DIRECT_NZYX_ELEM(out(),n,0,y,x) = stack[n](y,x);
		}
	}

	return out;
}

void StackHelper::varianceNormalize(std::vector<Image<Complex>>& movie, bool circleCropped)
{
	const int fc = movie.size();
	const int w = movie[0].data.xdim;
	const int h = movie[0].data.ydim;
	const int wt = 2*(w-1);

	double var = 0.0;
	double cnt = 0.0;

	const double rr = (w-2)*(w-2);

	for (int f = 0; f < fc; f++)
	{
		for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			if (x == 0 && y == 0) continue;

			if (circleCropped)
			{
				const double yy = y < w? y : y - h;
				const double xx = x;

				if (xx*xx + yy*yy > rr) continue;
			}

			double scale = x > 0? 2.0 : 1.0;

			var += scale * movie[f](y,x).norm();
			cnt += scale;
		}
	}

	const double scale = sqrt( wt * h * var / (cnt * fc) );

	for (int f = 0; f < fc; f++)
	{
		for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			movie[f](y,x) /= scale;
		}
	}
}


RFLOAT StackHelper::computePower(const RawImage<Complex>& movie, bool circleCropped)
{
	const int w = movie.xdim;
	const int h = movie.ydim;
	const int fc = movie.zdim;

	double var = 0.0;
	double cnt = 0.0;

	const double rr = (w-2)*(w-2);

	for (int f = 0; f < fc; f++)
	{
		for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			if (x == 0 && y == 0) continue;

			if (circleCropped)
			{
				const double yy = y < w? y : y - h;
				const double xx = x;

				if (xx*xx + yy*yy > rr) continue;
			}

			double scale = x > 0? 2.0 : 1.0;

			var += scale * movie(x,y,f).norm();
			cnt += scale;
		}
	}

	return var / cnt;
}

RFLOAT StackHelper::computePower(std::vector<Image<Complex>>& movie, bool circleCropped)
{
	const int fc = movie.size();
	const int w = movie[0].data.xdim;
	const int h = movie[0].data.ydim;

	double var = 0.0;
	double cnt = 0.0;

	const double rr = (w-2)*(w-2);

	for (int f = 0; f < fc; f++)
	{
		for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			if (x == 0 && y == 0) continue;

			if (circleCropped)
			{
				const double yy = y < w? y : y - h;
				const double xx = x;

				if (xx*xx + yy*yy > rr) continue;
			}

			double scale = x > 0? 2.0 : 1.0;

			var += scale * movie[f](y,x).norm();
			cnt += scale;
		}
	}

	return var / cnt;
}

std::vector<double> StackHelper::powerSpectrum(const std::vector<std::vector<Image<Complex>>> &stack)
{
	int threads = 1;
#ifdef _OPENMP
	if (!omp_in_parallel())
		threads = omp_get_max_threads();
#endif
	return powerSpectrum(stack, threads);
}

std::vector<double> StackHelper::powerSpectrum(const std::vector<std::vector<Image<Complex>>> &stack, int threads)
{
	const int ic = stack.size();
	if (ic == 0 || stack[0].empty())
		return std::vector<double>();

	const int fc = stack[0].size();
	const int w = stack[0][0].data.xdim;
	const int h = stack[0][0].data.ydim;

	if (threads < 1) threads = 1;

	// Precompute (h x w) radial shell LUT once (exact truncating (int)sqrt(xx*xx+yy*yy))
	const size_t n2d = static_cast<size_t>(h) * static_cast<size_t>(w);
	std::vector<int> r_lut(n2d, -1);
	std::vector<double> wgh1(w, 0.0);

	for (int y = 0; y < h; y++)
	{
		const double yy = (y < w) ? static_cast<double>(y) : static_cast<double>(y - h);
		const double yy2 = yy * yy;
		int *lut_row = r_lut.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
		for (int x = 0; x < w; x++)
		{
			const double xx = static_cast<double>(x);
			const int r = static_cast<int>(std::sqrt(xx * xx + yy2));
			if (r < w)
			{
				lut_row[x] = r;
				wgh1[r] += 1.0;
			}
		}
	}

	// Deterministic per-particle accumulation -> exact thread-count-invariant reduction
	std::vector<double> part_out(static_cast<size_t>(ic) * static_cast<size_t>(w), 0.0);

	const bool use_omp = (threads > 1 && ic > 1)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;

	#pragma omp parallel for schedule(static) num_threads(threads) if(use_omp)
	for (int i = 0; i < ic; i++)
	{
		double *my_out = part_out.data() + static_cast<size_t>(i) * static_cast<size_t>(w);
		for (int f = 0; f < fc; f++)
		{
			const Complex *ptr = MULTIDIM_ARRAY(stack[i][f].data);
			for (size_t k = 0; k < n2d; k++)
			{
				const int r = r_lut[k];
				if (r >= 0)
				{
					my_out[r] += ptr[k].norm();
				}
			}
		}
	}

	std::vector<double> out(w, 0.0);
	for (int i = 0; i < ic; i++)
	{
		const double *my_out = part_out.data() + static_cast<size_t>(i) * static_cast<size_t>(w);
		for (int r = 0; r < w; r++)
		{
			out[r] += my_out[r];
		}
	}

	const double scale_cnt = static_cast<double>(ic) * static_cast<double>(fc);
	for (int r = 0; r < w; r++)
	{
		const double wgh = scale_cnt * wgh1[r];
		if (wgh > 0.0)
		{
			out[r] /= wgh;
		}
	}

	return out;
}

std::vector<double> StackHelper::varSpectrum(const std::vector<std::vector<Image<Complex>>> &stack)
{
	const int ic = stack.size();
	const int fc = stack[0].size();
	const int w = stack[0][0].data.xdim;
	const int h = stack[0][0].data.ydim;

	std::vector<double> out(w, 0.0), wgh(w, 0.0);
	std::vector<Complex> mean(w, 0.0);

	for (int i = 0; i < ic; i++)
	for (int f = 0; f < fc; f++)
	{
		for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			const Complex z = DIRECT_A2D_ELEM(stack[i][f].data, y, x);

			const double yy = y < w? y : y - h;
			const double xx = x;

			const int r = (int) sqrt(xx*xx + yy*yy);

			if (r >= w) continue;

			mean[r] += z;
			wgh[r] += 1.0;
		}
	}

	for (int x = 0; x < w; x++)
	{
		if (wgh[x] > 0.0)
		{
			mean[x] /= wgh[x];
		}
	}

	for (int i = 0; i < ic; i++)
	for (int f = 0; f < fc; f++)
	{
		for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			const Complex z = DIRECT_A2D_ELEM(stack[i][f].data, y, x);

			const double yy = y < w? y : y - h;
			const double xx = x;

			const int r = (int) sqrt(xx*xx + yy*yy);

			if (r >= w) continue;

			out[r] += (z - mean[r]).norm();
		}
	}

	for (int x = 0; x < w; x++)
	{
		if (wgh[x] > 1.0)
		{
			out[x] /= (wgh[x] - 1.0);
		}
	}

	return out;
}

std::vector<double> StackHelper::powerSpectrum(
		const std::vector<std::vector<Image<Complex>>>& obs,
		const std::vector<Image<Complex> >& signal)
{
	const int ic = obs.size();
	const int fc = obs[0].size();
	const int w = obs[0][0].data.xdim;
	const int h = obs[0][0].data.ydim;

	std::vector<double> out(w, 0.0), wgh(w, 0.0);

	for (int i = 0; i < ic; i++)
	for (int f = 0; f < fc; f++)
	{
		for (int y = 0; y < h; y++)
		for (int x = 0; x < w; x++)
		{
			const Complex z = DIRECT_A2D_ELEM(obs[i][f].data, y, x) - DIRECT_A2D_ELEM(signal[i].data, y, x);

			const double yy = y < w? y : y - h;
			const double xx = x;

			const int r = (int) sqrt(xx*xx + yy*yy);

			if (r >= w) continue;

			out[r] += z.norm();
			wgh[r] += 1.0;
		}
	}

	for (int x = 0; x < w; x++)
	{
		if (wgh[x] > 0.0)
		{
			out[x] /= wgh[x];
		}
	}

	return out;
}
