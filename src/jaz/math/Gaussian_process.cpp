#include "Gaussian_process.h"

#include <cmath>
#include <src/Eigen/Dense>
#include <src/Eigen/Eigenvalues>

using namespace Eigen;


Matrix2D<double> GaussianProcess::computeCovariance(
		const std::vector<gravis::d3Vector> &points, 
		GpKernel *kernel)
{
	const int pc = points.size();
	
	Matrix2D<double> A(pc,pc);

    for (int i = 0; i < pc; i++)
    for (int j = i; j < pc; j++)
    {
		const double k = kernel->covariance(points[i], points[j]);
        A(i,j) = k;
        A(j,i) = k;
    }
	
	return A;
}

GaussianProcess::UnitEigenDecomp GaussianProcess::computeUnitEigenDecomp(
		const Matrix2D<double> &K_unit)
{
	const int N = K_unit.Xdim();

	UnitEigenDecomp out;
	out.N = N;
	if (N <= 0) return out;

	MatrixXd A0(N, N);
	for (int c = 0; c < N; c++)
	for (int r = 0; r < N; r++)
	{
		A0(r, c) = K_unit(r, c);
	}

	// SelfAdjointEigenSolver returns eigenvalues in ASCENDING order; reverse-iterate N-1..0
	SelfAdjointEigenSolver<MatrixXd> es(A0);
	const VectorXd& evals = es.eigenvalues();
	const MatrixXd& evecs = es.eigenvectors();

	out.eigenvalues.resize(N);
	out.eigenvectors.resize((size_t)N * (size_t)N);

	for (int d = 0; d < N; d++)
	{
		const int src = N - 1 - d;
		out.eigenvalues[d] = evals[src];
		for (int p = 0; p < N; p++)
		{
			out.eigenvectors[(size_t)p * (size_t)N + (size_t)d] = evecs(p, src);
		}
	}

	return out;
}

GaussianProcess::Basis GaussianProcess::scaleUnitEigenDecomp(
		const UnitEigenDecomp& decomp, double sv2, int maxDims, double eps)
{
	const int N = decomp.N;
	const int limit = (maxDims < 0 || maxDims > N) ? N : maxDims;

	int dc = 0;
	for (int d = 0; d < limit; d++)
	{
		if (sv2 * decomp.eigenvalues[d] < eps)
		{
			break;
		}
		dc++;
	}

	GaussianProcess::Basis out;
	out.eigenvalues.resize(dc);
	out.eigenvectors.resize((size_t)N * (size_t)dc);

	for (int d = 0; d < dc; d++)
	{
		const double ev = sv2 * decomp.eigenvalues[d];
		const double l = std::sqrt(ev);
		out.eigenvalues[d] = ev;

		for (int p = 0; p < N; p++)
		{
			out.eigenvectors[(size_t)dc * (size_t)p + (size_t)d] =
				l * decomp.eigenvectors[(size_t)p * (size_t)N + (size_t)d];
		}
	}

	return out;
}

GaussianProcess::Basis GaussianProcess::getBasis(
		const Matrix2D<double> &C, int maxDims, double eps)
{
	const int N = C.Xdim();
	if (N <= 0)
	{
		return GaussianProcess::Basis();
	}

	const int limit = (maxDims < 0 || maxDims > N)? N : maxDims;

	MatrixXd A0(N, N);
	for (int c = 0; c < N; c++)
	for (int r = 0; r < N; r++)
	{
		A0(r, c) = C(r, c);
	}

	// Symmetric PSD covariance: SelfAdjointEigenSolver is 5-15x faster than BDCSVD.
	// Reverse-iterate N-1..0 (descending eigenvalues) and stop before sqrt() if ev < eps.
	SelfAdjointEigenSolver<MatrixXd> es(A0);
	const VectorXd& evals = es.eigenvalues();
	const MatrixXd& evecs = es.eigenvectors();

	int dc = 0;
	for (int d = 0; d < limit; d++)
	{
		const int src = N - 1 - d;
		if (evals[src] < eps)
		{
			break;
		}
		dc++;
	}

	GaussianProcess::Basis out;
	out.eigenvalues.resize(dc);
	out.eigenvectors.resize((size_t)N * (size_t)dc);

	for (int d = 0; d < dc; d++)
	{
		const int src = N - 1 - d;
		const double ev = evals[src];
		const double l = std::sqrt(ev);
		out.eigenvalues[d] = ev;

		for (int p = 0; p < N; p++)
		{
			out.eigenvectors[(size_t)dc * (size_t)p + (size_t)d] = l * evecs(p, src);
		}
	}

	return out;
}

SquareExponentialKernel::SquareExponentialKernel(double sig_vel, double sig_div)
:	sig_vel(sig_vel),
	sig_div(sig_div)
{}

double SquareExponentialKernel::covariance(gravis::d3Vector a, gravis::d3Vector b)
{
	double d2 = (a - b).norm2() / (sig_div * sig_div);
	
	return sig_vel * sig_vel * exp(-d2);
}

ExponentialKernel::ExponentialKernel(double sig_vel, double sig_div)
:	sig_vel(sig_vel),
	sig_div(sig_div)
{}

double ExponentialKernel::covariance(gravis::d3Vector a, gravis::d3Vector b)
{
	double d = (a - b).length() / sig_div;
	
	return sig_vel * sig_vel * exp(-d);
}
