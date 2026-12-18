// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
#ifndef M11_OMP_ERROR_H
#define M11_OMP_ERROR_H

// POL-M11: carry an exception out of an OpenMP region. An exception must not
// escape a parallel region (std::terminate); capture the first one inside the
// loop body and rethrow it after the region has joined:
//
//   m11::OmpError err;
//   #pragma omp parallel for
//   for (...) { if (err.failed()) continue; try { ... } catch (...) { err.capture(); } }
//   err.rethrow();

#include <atomic>
#include <exception>

namespace m11
{
	class OmpError
	{
		public:

			OmpError() : flag(false) {}

			void capture()
			{
				bool expected = false;
				if (flag.compare_exchange_strong(expected, true))
				{
					error = std::current_exception();
				}
			}

			bool failed() const { return flag.load(std::memory_order_relaxed); }

			void rethrow()
			{
				if (flag.load() && error) std::rethrow_exception(error);
			}

		private:

			std::atomic<bool> flag;
			std::exception_ptr error;
	};
}

#endif
