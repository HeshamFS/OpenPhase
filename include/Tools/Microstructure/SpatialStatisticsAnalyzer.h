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

#ifndef SPATIAL_STATISTICS_ANALYZER_H
#define SPATIAL_STATISTICS_ANALYZER_H

#include "Tools/Microstructure/MicrostructureTypes.h"
#include "PhaseField.h"
#include "BoundaryConditions.h"

namespace openphase
{

class OP_EXPORTS SpatialStatisticsAnalyzer
{
 public:
    /// Full spatial, spectral & morphological field analysis:
    /// - FFTW3-accelerated 2-point auto/cross correlations S2(r)
    /// - FFTW3 Structure Factor S(k), k_max, k_1, characteristic domain size, Porod's law, scaling collapse
    /// - Chord-Length Distribution p(z) & exact Lineal-Path Function L(r)
    /// - Exact linear-time Felzenszwalb-Huttenlocher Euclidean Distance Transform (EDT)
    ///   -> Local Feature Thickness, Spherical Contact Distribution H_s(r), NND, Clark-Evans index
    /// - Centroid Radial Distribution Function g(r)
    /// - Sub-window RVE homogeneity analysis
    static SpatialStatisticsSummary Analyze(const PhaseField& Phase,
                                            const BoundaryConditions* BC = nullptr,
                                            const MorphologySummary* morphology = nullptr,
                                            const MicrostructureConfig& cfg = MicrostructureConfig());

    /// FFTW3-accelerated 2-point spatial correlation S2(r) between phaseA and phaseB.
    static SpatialCorrelationData ComputeTwoPointCorrelation(const PhaseField& Phase,
                                                             size_t phaseA,
                                                             size_t phaseB);

    /// FFTW3-accelerated structure factor S(k) and characteristic domain length for a phase.
    static StructureFactorData ComputeStructureFactor(const PhaseField& Phase,
                                                      size_t phaseIdx);

    /// Chord-length distribution and exact Lineal-Path function L(r) for a phase.
    static ChordLengthData ComputeChordLengthAndLinealPath(const PhaseField& Phase,
                                                           size_t phaseIdx,
                                                           const BoundaryConditions* BC = nullptr,
                                                           double threshold = 0.5,
                                                           int numBins = 40);

    /// Exact linear-time O(N) Felzenszwalb-Huttenlocher Euclidean Distance Transform (physical units).
    /// Computes distance from every voxel where mask(i,j,k) != 0 to nearest voxel where mask == 0.
    static Storage3D<double, 0> ComputeExactEDT(const Storage3D<int, 0>& mask,
                                                const GridParameters& grid,
                                                const BoundaryConditions* BC = nullptr);

    /// Maximal inscribed sphere diameter (local feature thickness) at every foreground voxel.
    static Storage3D<double, 0> ComputeLocalThickness(const Storage3D<double, 0>& edtField,
                                                      const GridParameters& grid,
                                                      const BoundaryConditions* BC = nullptr);

    /// Distance transform, thickness, spherical contact, NND, Clark-Evans index for a phase.
    static DistanceTransformStats ComputeDistanceStats(const PhaseField& Phase,
                                                       size_t phaseIdx,
                                                       const BoundaryConditions* BC = nullptr,
                                                       const MorphologySummary* morphology = nullptr,
                                                       double threshold = 0.5,
                                                       int numBins = 40);

    /// Radial distribution function g(r) of grain centroids (periodic-aware).
    static RadialDistributionData ComputeCentroidRDF(const MorphologySummary& morphology,
                                                     const GridParameters& grid,
                                                     const BoundaryConditions* BC = nullptr,
                                                     int numBins = 40);

    /// Sub-window variance scaling RVE homogeneity test for a phase.
    static RVEHomogeneityData ComputeRVEHomogeneity(const PhaseField& Phase,
                                                    size_t phaseIdx);

    /// Distance-ordered 3D/2D homotopic thinning (Bertrand-Malandain simple-point criterion)
    /// extracting the 1-voxel medial axis skeleton, branch/endpoint nodes, edge tortuosity,
    /// pore-body vs pore-throat/neck radii, and Strahler branch orders.
    static MedialAxisSummary ComputeMedialAxis(const PhaseField& Phase,
                                               size_t phaseIdx,
                                               const BoundaryConditions* BC = nullptr,
                                               double threshold = 0.5);

    /// Extracts medial axis skeleton & pore/dendrite network directly from a binary mask + EDT field.
    static MedialAxisSummary ComputeMedialAxisFromMask(const Storage3D<int, 0>& mask,
                                                       const Storage3D<double, 0>& edtField,
                                                       const GridParameters& grid,
                                                       const BoundaryConditions* BC = nullptr,
                                                       size_t phaseIdx = 0);
};

} // namespace openphase

#endif // SPATIAL_STATISTICS_ANALYZER_H
