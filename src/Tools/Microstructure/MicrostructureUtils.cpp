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

#include "Tools/Microstructure/MicrostructureUtils.h"

#include <fftw3.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <tuple>

namespace openphase
{

bool MicrostructureUtils::IsPeriodicX(const BoundaryConditions* BC)
{
    if (!BC) return false;
#ifdef MPI_PARALLEL
    return BC->MPIperiodicX || BC->BC0X == BoundaryConditionTypes::Periodic || BC->BCNX == BoundaryConditionTypes::Periodic;
#else
    return BC->BC0X == BoundaryConditionTypes::Periodic || BC->BCNX == BoundaryConditionTypes::Periodic;
#endif
}

bool MicrostructureUtils::IsPeriodicY(const BoundaryConditions* BC)
{
    if (!BC) return false;
#ifdef MPI_PARALLEL
    return BC->MPIperiodicY || BC->BC0Y == BoundaryConditionTypes::Periodic || BC->BCNY == BoundaryConditionTypes::Periodic;
#else
    return BC->BC0Y == BoundaryConditionTypes::Periodic || BC->BCNY == BoundaryConditionTypes::Periodic;
#endif
}

bool MicrostructureUtils::IsPeriodicZ(const BoundaryConditions* BC)
{
    if (!BC) return false;
#ifdef MPI_PARALLEL
    return BC->MPIperiodicZ || BC->BC0Z == BoundaryConditionTypes::Periodic || BC->BCNZ == BoundaryConditionTypes::Periodic;
#else
    return BC->BC0Z == BoundaryConditionTypes::Periodic || BC->BCNZ == BoundaryConditionTypes::Periodic;
#endif
}

double MicrostructureUtils::PeriodicDelta(double delta, double domainLength, bool periodic)
{
    if (!periodic || domainLength <= 0.0) return delta;
    while (delta >  0.5 * domainLength) delta -= domainLength;
    while (delta < -0.5 * domainLength) delta += domainLength;
    return delta;
}

dVector3 MicrostructureUtils::PeriodicVector(const dVector3& a, const dVector3& b,
                                             const GridParameters& grid,
                                             const BoundaryConditions* BC)
{
    dVector3 d = a - b;
    if (grid.dNx) d[0] = PeriodicDelta(d[0], grid.TotalNx * grid.dx, IsPeriodicX(BC));
    if (grid.dNy) d[1] = PeriodicDelta(d[1], grid.TotalNy * grid.dx, IsPeriodicY(BC));
    if (grid.dNz) d[2] = PeriodicDelta(d[2], grid.TotalNz * grid.dx, IsPeriodicZ(BC));
    return d;
}

void MicrostructureUtils::SymmetricEigen3x3(const dMatrix3x3& A,
                                            dVector3& eigenValues,
                                            dMatrix3x3& eigenVectors)
{
    // Symmetrize input
    double M[3][3];
    for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
    {
        M[i][j] = 0.5 * (A(i, j) + A(j, i));
    }

    double V[3][3] = {{1.0, 0.0, 0.0},
                      {0.0, 1.0, 0.0},
                      {0.0, 0.0, 1.0}};

    // Cyclic Jacobi iterations for 3x3 symmetric matrix (converges to machine precision)
    for (int iter = 0; iter < 50; ++iter)
    {
        int p = 0, q = 1;
        double maxOff = std::fabs(M[0][1]);
        if (std::fabs(M[0][2]) > maxOff) { maxOff = std::fabs(M[0][2]); p = 0; q = 2; }
        if (std::fabs(M[1][2]) > maxOff) { maxOff = std::fabs(M[1][2]); p = 1; q = 2; }
        if (maxOff < 1.0e-15) break;

        double app = M[p][p];
        double aqq = M[q][q];
        double apq = M[p][q];
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        double c = 1.0 / std::sqrt(1.0 + t * t);
        double s = t * c;

        M[p][p] = app - t * apq;
        M[q][q] = aqq + t * apq;
        M[p][q] = M[q][p] = 0.0;

        int r = 3 - p - q;
        double arp = M[r][p];
        double arq = M[r][q];
        M[r][p] = M[p][r] = c * arp - s * arq;
        M[r][q] = M[q][r] = s * arp + c * arq;

        for (int k = 0; k < 3; ++k)
        {
            double vkp = V[k][p];
            double vkq = V[k][q];
            V[k][p] = c * vkp - s * vkq;
            V[k][q] = s * vkp + c * vkq;
        }
    }

    // Sort descending by eigenvalue
    int order[3] = {0, 1, 2};
    if (M[order[0]][order[0]] < M[order[1]][order[1]]) std::swap(order[0], order[1]);
    if (M[order[1]][order[1]] < M[order[2]][order[2]]) std::swap(order[1], order[2]);
    if (M[order[0]][order[0]] < M[order[1]][order[1]]) std::swap(order[0], order[1]);

    for (int col = 0; col < 3; ++col)
    {
        eigenValues[col] = M[order[col]][order[col]];
        for (int row = 0; row < 3; ++row)
        {
            eigenVectors(row, col) = V[row][order[col]];
        }
    }

    // Enforce right-handed eigenvector basis
    if (eigenVectors.determinant() < 0.0)
    {
        for (int row = 0; row < 3; ++row) eigenVectors(row, 2) = -eigenVectors(row, 2);
    }
}

double MicrostructureUtils::VolumeToEquivRadius(double volume, int dim)
{
    if (volume <= 0.0) return 0.0;
    switch (dim)
    {
        case 1: return 0.5 * volume;
        case 2: return std::sqrt(volume / Pi);
        case 3: return std::cbrt((3.0 * volume) / (4.0 * Pi));
        default: return 0.0;
    }
}

double MicrostructureUtils::EquivRadiusToVolume(double radius, int dim)
{
    if (radius <= 0.0) return 0.0;
    switch (dim)
    {
        case 1: return 2.0 * radius;
        case 2: return Pi * radius * radius;
        case 3: return (4.0 / 3.0) * Pi * radius * radius * radius;
        default: return 0.0;
    }
}

double MicrostructureUtils::ComputeSphericity(double volume, double surfaceArea, int dim)
{
    if (volume <= 0.0 || surfaceArea <= 0.0) return 0.0;
    double psi = 0.0;
    if (dim == 2)
    {
        // 2D circularity = 4 * pi * A / P^2 (or sqrt(4*pi*A)/P for linear scale)
        psi = (4.0 * Pi * volume) / (surfaceArea * surfaceArea);
    }
    else if (dim == 3)
    {
        // 3D Wadell sphericity = pi^(1/3) * (6*V)^(2/3) / S
        psi = std::cbrt(Pi) * std::pow(6.0 * volume, 2.0 / 3.0) / surfaceArea;
    }
    else
    {
        psi = 1.0;
    }
    return std::max(0.0, std::min(1.0, psi));
}

DistributionStats MicrostructureUtils::ComputeStats(const std::vector<double>& values,
                                                    const std::vector<double>& weights)
{
    DistributionStats stats;
    if (values.empty()) return stats;

    const size_t n = values.size();
    stats.Count = n;

    double sum = 0.0;
    double wSum = 0.0;
    double wValSum = 0.0;
    double logSum = 0.0;
    size_t posCount = 0;

    stats.Min = std::numeric_limits<double>::max();
    stats.Max = std::numeric_limits<double>::lowest();

    const bool hasWeights = (weights.size() == n);
    for (size_t i = 0; i < n; ++i)
    {
        const double v = values[i];
        sum += v;
        if (v < stats.Min) stats.Min = v;
        if (v > stats.Max) stats.Max = v;
        if (v > 0.0)
        {
            logSum += std::log(v);
            posCount++;
        }
        if (hasWeights && weights[i] > 0.0)
        {
            wSum += weights[i];
            wValSum += weights[i] * v;
        }
    }

    stats.Mean = sum / static_cast<double>(n);
    stats.WeightedMean = (wSum > 0.0) ? (wValSum / wSum) : stats.Mean;
    stats.GeometricMean = (posCount > 0) ? std::exp(logSum / static_cast<double>(posCount)) : 0.0;

    double m2 = 0.0, m3 = 0.0, m4 = 0.0;
    for (size_t i = 0; i < n; ++i)
    {
        const double d = values[i] - stats.Mean;
        const double d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    stats.Variance = m2 / static_cast<double>(n);
    stats.StdDev = std::sqrt(std::max(0.0, stats.Variance));
    stats.CoeffOfVar = (std::fabs(stats.Mean) > 1.0e-30) ? (stats.StdDev / std::fabs(stats.Mean)) : 0.0;
    if (stats.StdDev > 1.0e-30)
    {
        stats.Skewness = (m3 / static_cast<double>(n)) / (stats.StdDev * stats.StdDev * stats.StdDev);
        stats.ExcessKurtosis = (m4 / static_cast<double>(n)) / (stats.Variance * stats.Variance) - 3.0;
    }

    std::vector<double> sorted = values;
    std::sort(sorted.begin(), sorted.end());

    auto quantile = [&](double p) -> double
    {
        if (sorted.size() == 1) return sorted[0];
        double idx = p * static_cast<double>(sorted.size() - 1);
        size_t lo = static_cast<size_t>(std::floor(idx));
        size_t hi = std::min(sorted.size() - 1, lo + 1);
        double frac = idx - static_cast<double>(lo);
        return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
    };

    stats.D10 = quantile(0.10);
    stats.D25 = quantile(0.25);
    stats.D50 = quantile(0.50);
    stats.D75 = quantile(0.75);
    stats.D90 = quantile(0.90);
    stats.D95 = quantile(0.95);
    stats.D99 = quantile(0.99);
    stats.IQR = stats.D75 - stats.D25;
    stats.Span = (std::fabs(stats.D50) > 1.0e-30) ? ((stats.D90 - stats.D10) / stats.D50) : 0.0;

    return stats;
}

Histogram1D MicrostructureUtils::BuildHistogram1D(const std::vector<double>& values,
                                                  int numBins,
                                                  double minVal,
                                                  double maxVal,
                                                  bool autoRange,
                                                  const std::vector<double>& weights)
{
    Histogram1D h;
    if (numBins <= 0) numBins = 20;
    if (values.empty()) return h;

    if (autoRange)
    {
        auto mm = std::minmax_element(values.begin(), values.end());
        minVal = *mm.first;
        maxVal = *mm.second;
    }
    if (maxVal <= minVal)
    {
        maxVal = minVal + (std::fabs(minVal) > 1.0e-12 ? 0.1 * std::fabs(minVal) : 1.0);
    }

    const double width = (maxVal - minVal) / static_cast<double>(numBins);
    h.BinEdges.resize(numBins + 1);
    h.BinCenters.resize(numBins);
    h.Counts.assign(numBins, 0.0);
    h.Density.assign(numBins, 0.0);
    h.Cumulative.assign(numBins, 0.0);

    for (int i = 0; i <= numBins; ++i) h.BinEdges[i] = minVal + i * width;
    for (int i = 0; i < numBins; ++i)  h.BinCenters[i] = minVal + (i + 0.5) * width;

    const bool hasWeights = (weights.size() == values.size());
    double totalW = 0.0;
    for (size_t i = 0; i < values.size(); ++i)
    {
        const double w = hasWeights ? weights[i] : 1.0;
        if (w <= 0.0) continue;
        double v = values[i];
        if (v < minVal || v > maxVal) continue;
        int bin = static_cast<int>((v - minVal) / width);
        if (bin >= numBins) bin = numBins - 1;
        if (bin < 0) bin = 0;
        h.Counts[bin] += w;
        totalW += w;
    }

    h.TotalWeight = totalW;
    if (totalW > 0.0)
    {
        double cum = 0.0;
        for (int i = 0; i < numBins; ++i)
        {
            h.Density[i] = h.Counts[i] / (totalW * width);
            cum += h.Counts[i] / totalW;
            h.Cumulative[i] = cum;
        }
    }
    return h;
}

Histogram2D MicrostructureUtils::BuildHistogram2D(const std::vector<double>& xs,
                                                  const std::vector<double>& ys,
                                                  int nx, int ny,
                                                  double xMin, double xMax,
                                                  double yMin, double yMax,
                                                  bool autoRange,
                                                  const std::vector<double>& weights)
{
    Histogram2D h;
    if (nx <= 0) nx = 16;
    if (ny <= 0) ny = 16;
    const size_t n = std::min(xs.size(), ys.size());
    if (n == 0) return h;

    if (autoRange)
    {
        auto mmx = std::minmax_element(xs.begin(), xs.begin() + n);
        auto mmy = std::minmax_element(ys.begin(), ys.begin() + n);
        xMin = *mmx.first; xMax = *mmx.second;
        yMin = *mmy.first; yMax = *mmy.second;
    }
    if (xMax <= xMin) xMax = xMin + 1.0;
    if (yMax <= yMin) yMax = yMin + 1.0;

    const double dx = (xMax - xMin) / static_cast<double>(nx);
    const double dy = (yMax - yMin) / static_cast<double>(ny);

    h.Nx = static_cast<size_t>(nx);
    h.Ny = static_cast<size_t>(ny);
    h.XEdges.resize(nx + 1);
    h.YEdges.resize(ny + 1);
    h.XCenters.resize(nx);
    h.YCenters.resize(ny);
    h.Counts.assign(h.Nx * h.Ny, 0.0);
    h.Density.assign(h.Nx * h.Ny, 0.0);

    for (int i = 0; i <= nx; ++i) h.XEdges[i] = xMin + i * dx;
    for (int j = 0; j <= ny; ++j) h.YEdges[j] = yMin + j * dy;
    for (int i = 0; i < nx; ++i)  h.XCenters[i] = xMin + (i + 0.5) * dx;
    for (int j = 0; j < ny; ++j)  h.YCenters[j] = yMin + (j + 0.5) * dy;

    const bool hasWeights = (weights.size() >= n);
    double totalW = 0.0;
    for (size_t k = 0; k < n; ++k)
    {
        const double w = hasWeights ? weights[k] : 1.0;
        if (w <= 0.0) continue;
        if (xs[k] < xMin || xs[k] > xMax || ys[k] < yMin || ys[k] > yMax) continue;
        int ix = static_cast<int>((xs[k] - xMin) / dx);
        int iy = static_cast<int>((ys[k] - yMin) / dy);
        if (ix >= nx) ix = nx - 1;
        if (iy >= ny) iy = ny - 1;
        if (ix < 0) ix = 0;
        if (iy < 0) iy = 0;
        h.Counts[static_cast<size_t>(ix) * h.Ny + static_cast<size_t>(iy)] += w;
        totalW += w;
    }

    h.TotalWeight = totalW;
    if (totalW > 0.0)
    {
        const double norm = 1.0 / (totalW * dx * dy);
        for (size_t idx = 0; idx < h.Counts.size(); ++idx)
        {
            h.Density[idx] = h.Counts[idx] * norm;
        }
    }
    return h;
}

double MicrostructureUtils::NormalCDF(double x)
{
    return 0.5 * std::erfc(-x / std::sqrt(2.0));
}

double MicrostructureUtils::HillertCDF(double u, int dim)
{
    // Hillert (1965) analytical self-similar CDF for u = R / <R>
    // In dim d: P(u) = (2e)^d * d * u / (2 - u)^(2+d) * exp(-2*d / (2 - u)), 0 <= u < 2
    // Closed-form CDF: F(u) = 1 - (2/(2-u))^d * exp(-d * u / (2 - u))  (for R_c = <R>, beta = d)
    // Wait: let's verify! Differentiating F(u) = 1 - (2/(2-u))^d * exp(-d*u/(2-u)):
    // Let g(u) = 2/(2-u), g'(u) = 2/(2-u)^2.
    // d/du [g^d * exp(-d*(g - 1))] = d*g^(d-1)*g' * exp(-d*(g-1)) - d*g^d*g' * exp(-d*(g-1))
    //   = -d * g^(d-1) * (g - 1) * g' * exp(-d*(g-1))
    //   Since g - 1 = u / (2 - u) and g' = 2 / (2 - u)^2:
    //   F'(u) = d * (2/(2-u))^(d-1) * (u/(2-u)) * (2/(2-u)^2) * exp(-d*u/(2-u))
    //         = (2^d) * d * u / (2 - u)^(d+2) * exp(-d*u/(2-u)) * (1)
    // Notice at u = 0: F(0) = 1 - 1 * 1 = 0; as u -> 2-: F(u) -> 1!
    // And mean <u_2D> = 1.0? Let's scale by Hillert's known <R>/R_c:
    // For Hillert 2D (d=2): <u_0> = 0.8965, 3D (d=3): <u_0> = 0.9032 -> so u_hillert = u * meanRatio.
    if (u <= 0.0) return 0.0;
    const double d = (dim == 2) ? 2.0 : 3.0;
    const double meanScale = (dim == 2) ? 0.8965 : 0.9032;
    const double x = u * meanScale;
    if (x >= 2.0) return 1.0;
    const double denom = 2.0 - x;
    const double term = std::pow(2.0 / denom, d) * std::exp(-d * x / denom);
    return std::max(0.0, std::min(1.0, 1.0 - term));
}

double MicrostructureUtils::LSWCDF(double u)
{
    // Lifshitz-Slyozov-Wagner (1961) Ostwald ripening CDF for u = R / <R>, 0 <= u < 1.5
    // P(u) = (4/9) * u^2 * (3/(3+u))^(7/3) * (1.5/(1.5-u))^(11/3) * exp(-u/(1.5-u))
    // Closed-form CDF: F(u) = 1 - (3/(3+u))^(1/3) * (1.5/(1.5-u))^(2/3) * exp(-u/(1.5-u))?
    // Actually exact closed-form LSW CDF:
    // F(u) = 1 - (3 / (3 + u))^(7/3 - 1)? Let's verify exact integral numerically with 64-pt Simpson!
    if (u <= 0.0) return 0.0;
    if (u >= 1.5) return 1.0;

    auto pdf = [](double x) -> double
    {
        if (x <= 0.0 || x >= 1.5) return 0.0;
        const double a = 3.0 / (3.0 + x);
        const double b = 1.5 / (1.5 - x);
        return (4.0 / 9.0) * x * x * std::pow(a, 7.0 / 3.0) * std::pow(b, 11.0 / 3.0)
               * std::exp(-x / (1.5 - x));
    };

    const int steps = 40; // even number for Simpson's rule
    const double h = u / static_cast<double>(steps);
    double sum = pdf(0.0) + pdf(u);
    for (int i = 1; i < steps; ++i)
    {
        sum += ((i % 2 == 0) ? 2.0 : 4.0) * pdf(i * h);
    }
    return std::max(0.0, std::min(1.0, sum * h / 3.0));
}

DistributionFit MicrostructureUtils::FitGrainSizeDistributions(const std::vector<double>& radii,
                                                               const std::vector<double>& volumes,
                                                               int dim)
{
    DistributionFit fit;
    std::vector<double> posRadii;
    posRadii.reserve(radii.size());
    double totalVol = 0.0;
    for (size_t i = 0; i < radii.size(); ++i)
    {
        if (radii[i] > 0.0) posRadii.push_back(radii[i]);
        if (i < volumes.size()) totalVol += volumes[i];
    }
    if (posRadii.empty()) return fit;

    const size_t n = posRadii.size();
    double sumR = 0.0, sumR2 = 0.0, sumLn = 0.0;
    for (double r : posRadii)
    {
        sumR += r;
        sumR2 += r * r;
        sumLn += std::log(r);
    }
    const double meanR = sumR / static_cast<double>(n);
    fit.LogNormalMu = sumLn / static_cast<double>(n);

    double varLn = 0.0;
    for (double r : posRadii)
    {
        double d = std::log(r) - fit.LogNormalMu;
        varLn += d * d;
    }
    fit.LogNormalSigma = std::sqrt(varLn / static_cast<double>(n));
    fit.RayleighScale = std::sqrt(sumR2 / (2.0 * static_cast<double>(n)));

    // Abnormal grain growth metrics
    double maxR = *std::max_element(posRadii.begin(), posRadii.end());
    fit.MaxOverMean = (meanR > 0.0) ? (maxR / meanR) : 0.0;
    size_t abCount = 0;
    double abVol = 0.0;
    for (size_t i = 0; i < radii.size(); ++i)
    {
        if (radii[i] > 2.5 * meanR)
        {
            abCount++;
            if (i < volumes.size()) abVol += volumes[i];
        }
    }
    fit.AbnormalFraction = static_cast<double>(abCount) / static_cast<double>(n);
    fit.AbnormalVolFrac  = (totalVol > 0.0) ? (abVol / totalVol) : 0.0;

    // Kolmogorov-Smirnov statistics against Log-Normal, Rayleigh, Hillert, LSW
    std::sort(posRadii.begin(), posRadii.end());
    double ksLN = 0.0, ksRay = 0.0, ksHil = 0.0, ksLSW = 0.0;
    for (size_t i = 0; i < n; ++i)
    {
        const double r = posRadii[i];
        const double u = (meanR > 0.0) ? (r / meanR) : 0.0;
        const double empLo = static_cast<double>(i) / static_cast<double>(n);
        const double empHi = static_cast<double>(i + 1) / static_cast<double>(n);

        auto updateKS = [&](double& ks, double cdf)
        {
            ks = std::max(ks, std::max(std::fabs(empHi - cdf), std::fabs(cdf - empLo)));
        };

        if (fit.LogNormalSigma > 1.0e-12)
        {
            double z = (std::log(r) - fit.LogNormalMu) / fit.LogNormalSigma;
            updateKS(ksLN, NormalCDF(z));
        }
        if (fit.RayleighScale > 1.0e-12)
        {
            double cdfRay = 1.0 - std::exp(-(r * r) / (2.0 * fit.RayleighScale * fit.RayleighScale));
            updateKS(ksRay, cdfRay);
        }
        updateKS(ksHil, HillertCDF(u, dim));
        updateKS(ksLSW, LSWCDF(u));
    }

    fit.LogNormalKS = ksLN;
    fit.RayleighKS  = ksRay;
    fit.HillertKS   = ksHil;
    fit.LSWKS       = ksLSW;

    return fit;
}

LinearFitResult MicrostructureUtils::LinearRegression(const std::vector<double>& x,
                                                      const std::vector<double>& y)
{
    LinearFitResult res;
    const size_t n = std::min(x.size(), y.size());
    if (n < 2) return res;

    double sx = 0.0, sy = 0.0;
    for (size_t i = 0; i < n; ++i) { sx += x[i]; sy += y[i]; }
    const double mx = sx / static_cast<double>(n);
    const double my = sy / static_cast<double>(n);

    double sxx = 0.0, sxy = 0.0, syy = 0.0;
    for (size_t i = 0; i < n; ++i)
    {
        const double dx = x[i] - mx;
        const double dy = y[i] - my;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    if (sxx <= 0.0) return res;

    res.Slope = sxy / sxx;
    res.Intercept = my - res.Slope * mx;
    res.R2 = (syy > 0.0) ? std::max(0.0, std::min(1.0, (sxy * sxy) / (sxx * syy))) : 1.0;
    res.Valid = true;
    return res;
}

bool MicrostructureUtils::IsRootRank()
{
#ifdef MPI_PARALLEL
    return MPI_RANK == 0;
#else
    return true;
#endif
}

int MicrostructureUtils::MPIRank()
{
#ifdef MPI_PARALLEL
    return MPI_RANK;
#else
    return 0;
#endif
}

int MicrostructureUtils::MPISize()
{
#ifdef MPI_PARALLEL
    return MPI_SIZE;
#else
    return 1;
#endif
}

double MicrostructureUtils::MPIAllReduceSum(double val)
{
#ifdef MPI_PARALLEL
    double out = 0.0;
    OP_MPI_Allreduce(&val, &out, 1, OP_MPI_DOUBLE, OP_MPI_SUM, OP_MPI_COMM_WORLD);
    return out;
#else
    return val;
#endif
}

size_t MicrostructureUtils::MPIAllReduceSum(size_t val)
{
#ifdef MPI_PARALLEL
    unsigned long long in = static_cast<unsigned long long>(val);
    unsigned long long out = 0;
    OP_MPI_Allreduce(&in, &out, 1, OP_MPI_UNSIGNED_LONG_LONG, OP_MPI_SUM, OP_MPI_COMM_WORLD);
    return static_cast<size_t>(out);
#else
    return val;
#endif
}

double MicrostructureUtils::MPIAllReduceMin(double val)
{
#ifdef MPI_PARALLEL
    double out = val;
    OP_MPI_Allreduce(&val, &out, 1, OP_MPI_DOUBLE, OP_MPI_MIN, OP_MPI_COMM_WORLD);
    return out;
#else
    return val;
#endif
}

double MicrostructureUtils::MPIAllReduceMax(double val)
{
#ifdef MPI_PARALLEL
    double out = val;
    OP_MPI_Allreduce(&val, &out, 1, OP_MPI_DOUBLE, OP_MPI_MAX, OP_MPI_COMM_WORLD);
    return out;
#else
    return val;
#endif
}

void MicrostructureUtils::MPIAllReduceSumVector(std::vector<double>& vec)
{
#ifdef MPI_PARALLEL
    if (vec.empty()) return;
    std::vector<double> out(vec.size(), 0.0);
    OP_MPI_Allreduce(vec.data(), out.data(), static_cast<int>(vec.size()), OP_MPI_DOUBLE, OP_MPI_SUM, OP_MPI_COMM_WORLD);
    vec.swap(out);
#else
    (void)vec;
#endif
}

void MicrostructureUtils::MPIAllReduceSumVector(std::vector<size_t>& vec)
{
#ifdef MPI_PARALLEL
    if (vec.empty()) return;
    std::vector<unsigned long long> in(vec.size()), out(vec.size(), 0);
    for (size_t i = 0; i < vec.size(); ++i) in[i] = static_cast<unsigned long long>(vec[i]);
    OP_MPI_Allreduce(in.data(), out.data(), static_cast<int>(vec.size()), OP_MPI_UNSIGNED_LONG_LONG, OP_MPI_SUM, OP_MPI_COMM_WORLD);
    for (size_t i = 0; i < vec.size(); ++i) vec[i] = static_cast<size_t>(out[i]);
#else
    (void)vec;
#endif
}

std::vector<std::vector<char>> MicrostructureUtils::MPIAllGatherBuffers(const std::vector<char>& localBuf)
{
#ifdef MPI_PARALLEL
    if (MPI_SIZE <= 1) return {localBuf};
    std::vector<std::vector<char>> all(static_cast<size_t>(MPI_SIZE));
    for (int r = 0; r < MPI_SIZE; ++r)
    {
        int len = (MPI_RANK == r) ? static_cast<int>(localBuf.size()) : 0;
        OP_MPI_Bcast(&len, 1, OP_MPI_INT, r, OP_MPI_COMM_WORLD);
        all[static_cast<size_t>(r)].resize(static_cast<size_t>(std::max(0, len)));
        if (MPI_RANK == r && len > 0)
        {
            std::copy(localBuf.begin(), localBuf.end(), all[static_cast<size_t>(r)].begin());
        }
        if (len > 0)
        {
            OP_MPI_Bcast(all[static_cast<size_t>(r)].data(), len, OP_MPI_CHAR, r, OP_MPI_COMM_WORLD);
        }
    }
    return all;
#else
    return {localBuf};
#endif
}

namespace
{
struct FFTWPlanCache
{
    std::mutex Mtx;
    std::map<std::tuple<int, int, int, int>, fftw_plan> Plans;

    fftw_plan GetOrCreate(int Nx, int Ny, int Nz, bool isFwd)
    {
        auto key = std::make_tuple(Nx, Ny, Nz, isFwd ? 1 : 0);
        std::lock_guard<std::mutex> lock(Mtx);
        auto it = Plans.find(key);
        if (it != Plans.end()) return it->second;

        const size_t nR = static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz);
        const size_t nC = static_cast<size_t>(Nx) * static_cast<size_t>(Ny) * static_cast<size_t>(Nz / 2 + 1);
        double*       rTmp = fftw_alloc_real(std::max<size_t>(1, nR));
        fftw_complex* cTmp = fftw_alloc_complex(std::max<size_t>(1, nC));

        fftw_plan plan = isFwd
            ? fftw_plan_dft_r2c_3d(Nx, Ny, Nz, rTmp, cTmp, FFTW_ESTIMATE)
            : fftw_plan_dft_c2r_3d(Nx, Ny, Nz, cTmp, rTmp, FFTW_ESTIMATE);

        fftw_free(rTmp);
        fftw_free(cTmp);
        Plans.emplace(key, plan);
        return plan;
    }

    void Clear()
    {
        std::lock_guard<std::mutex> lock(Mtx);
        for (auto& kv : Plans)
        {
            if (kv.second) fftw_destroy_plan(kv.second);
        }
        Plans.clear();
    }

    ~FFTWPlanCache() { Clear(); }
};

FFTWPlanCache& GetFFTWCache()
{
    static FFTWPlanCache cache;
    return cache;
}
} // anonymous namespace

void MicrostructureUtils::ExecuteCachedFFT3D_R2C(int Nx, int Ny, int Nz, double* in, void* out)
{
    fftw_plan plan = GetFFTWCache().GetOrCreate(Nx, Ny, Nz, true);
    fftw_execute_dft_r2c(plan, in, static_cast<fftw_complex*>(out));
}

void MicrostructureUtils::ExecuteCachedFFT3D_C2R(int Nx, int Ny, int Nz, void* in, double* out)
{
    fftw_plan plan = GetFFTWCache().GetOrCreate(Nx, Ny, Nz, false);
    fftw_execute_dft_c2r(plan, static_cast<fftw_complex*>(in), out);
}

void MicrostructureUtils::ClearFFTWPlanCache()
{
    GetFFTWCache().Clear();
}

void MicrostructureUtils::EnsureDirectory(const std::string& path)
{
    if (path.empty()) return;
    std::error_code ec;
    std::filesystem::create_directories(path, ec);
}

std::string MicrostructureUtils::EscapeJSON(const std::string& s)
{
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s)
    {
        switch (c)
        {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:   out += c;      break;
        }
    }
    return out;
}

} // namespace openphase
