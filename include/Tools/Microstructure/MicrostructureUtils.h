/*
 *  This file is part of the OpenPhase (R) software library.
 *
 *  Copyright (c) 2009-2026 Ruhr-Universitaet Bochum,
 *                Universitaetsstrasse 150, D-44801 Bochum, Germany
 *            AND 2018-2026 OpenPhase Solutions GmbH,
 *                Universitaetsstrasse 136, D-44799 Bochum, Germany.
 *
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program.  If not, see <http://www.gnu.org/licenses/>.
 *
 *  File created :   2026
 *  Main contributors :   Hesham Salama
 *
 */

#ifndef MICROSTRUCTURE_UTILS_H
#define MICROSTRUCTURE_UTILS_H

#include "Tools/Microstructure/MicrostructureTypes.h"
#include "BoundaryConditions.h"

#include <string>
#include <vector>

namespace openphase
{

struct LinearFitResult
{
    double Slope     = 0.0;
    double Intercept = 0.0;
    double R2        = 0.0;
    bool   Valid     = false;
};

class OP_EXPORTS MicrostructureUtils
{
 public:
    // Periodic boundary helpers
    static bool IsPeriodicX(const BoundaryConditions* BC);
    static bool IsPeriodicY(const BoundaryConditions* BC);
    static bool IsPeriodicZ(const BoundaryConditions* BC);

    static double PeriodicDelta(double delta, double domainLength, bool periodic);
    static dVector3 PeriodicVector(const dVector3& a, const dVector3& b,
                                   const GridParameters& grid,
                                   const BoundaryConditions* BC);

    // Exact symmetric 3x3 eigendecomposition (sorted descending: vals[0] >= vals[1] >= vals[2])
    static void SymmetricEigen3x3(const dMatrix3x3& A,
                                  dVector3& eigenValues,
                                  dMatrix3x3& eigenVectors);

    // Equivalent radius / diameter for 1D, 2D, 3D
    static double VolumeToEquivRadius(double volume, int dim);
    static double EquivRadiusToVolume(double radius, int dim);
    static double ComputeSphericity(double volume, double surfaceArea, int dim);

    // Descriptive statistics & quantiles
    static DistributionStats ComputeStats(const std::vector<double>& values,
                                          const std::vector<double>& weights = {});

    // Histograms
    static Histogram1D BuildHistogram1D(const std::vector<double>& values,
                                        int numBins,
                                        double minVal = 0.0,
                                        double maxVal = 0.0,
                                        bool autoRange = true,
                                        const std::vector<double>& weights = {});

    static Histogram2D BuildHistogram2D(const std::vector<double>& xs,
                                        const std::vector<double>& ys,
                                        int nx, int ny,
                                        double xMin, double xMax,
                                        double yMin, double yMax,
                                        bool autoRange = true,
                                        const std::vector<double>& weights = {});

    // Distribution fitting & theoretical phase-field reference CDFs
    static DistributionFit FitGrainSizeDistributions(const std::vector<double>& radii,
                                                     const std::vector<double>& volumes,
                                                     int dim);
    static double NormalCDF(double x);
    static double HillertCDF(double u, int dim);
    static double LSWCDF(double u);

    // Ordinary least squares linear regression
    static LinearFitResult LinearRegression(const std::vector<double>& x,
                                            const std::vector<double>& y);

    // MPI helpers (safe no-ops when compiled without MPI_PARALLEL)
    static bool   IsRootRank();
    static int    MPIRank();
    static int    MPISize();
    static double MPIAllReduceSum(double val);
    static size_t MPIAllReduceSum(size_t val);
    static double MPIAllReduceMin(double val);
    static double MPIAllReduceMax(double val);
    static void   MPIAllReduceSumVector(std::vector<double>& vec);
    static void   MPIAllReduceSumVector(std::vector<size_t>& vec);
    static std::vector<std::vector<char>> MPIAllGatherBuffers(const std::vector<char>& localBuf);

    // Thread-safe cached 3D FFTW3 real-to-complex / complex-to-real execution
    // (expects SIMD-aligned buffers allocated with fftw_alloc_real / fftw_alloc_complex)
    static void ExecuteCachedFFT3D_R2C(int Nx, int Ny, int Nz, double* in, void* out);
    static void ExecuteCachedFFT3D_C2R(int Nx, int Ny, int Nz, void* in, double* out);
    static void ClearFFTWPlanCache();

    // Filesystem & formatting helpers
    static void EnsureDirectory(const std::string& path);
    static std::string EscapeJSON(const std::string& s);
};

} // namespace openphase

#endif // MICROSTRUCTURE_UTILS_H
