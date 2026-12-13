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

#ifndef INTERFACE_GEOMETRY_ANALYZER_H
#define INTERFACE_GEOMETRY_ANALYZER_H

#include "Tools/Microstructure/MicrostructureTypes.h"
#include "PhaseField.h"
#include "BoundaryConditions.h"

namespace openphase
{

class OP_EXPORTS InterfaceGeometryAnalyzer
{
 public:
    /// Full interface geometry analysis:
    /// - 4 Minkowski functionals (V, S, M = int H dS, chi = Euler characteristic & genus) per phase
    /// - Exact Goldman (2005) singularity-free principal curvatures (kappa1, kappa2), H, K
    /// - Area-weighted Interface Shape Distribution (ISD): P(kappa1, kappa2) & P(ShapeIndex, Curvedness)
    /// - 2nd-order Interface Fabric Tensor (eigenvalues, anisotropy, planarity, linearity)
    /// - Interface normal velocity v_n & v_n vs H mobility regression (when FieldsDot is populated)
    static InterfaceGeometrySummary Analyze(const PhaseField& Phase,
                                            const BoundaryConditions* BC = nullptr,
                                            const MicrostructureConfig& cfg = MicrostructureConfig());

    /// Computes exact Goldman (2005) mean curvature H, Gaussian curvature K, and principal
    /// curvatures (kappa1 >= kappa2) of a smooth scalar field phi(i,j,k) at voxel (i,j,k).
    /// Returns false if |grad phi| is below threshold.
    static bool ComputeImplicitCurvatures(const Storage3D<double, 0>& field,
                                          int i, int j, int k,
                                          const GridParameters& grid,
                                          const BoundaryConditions* BC,
                                          double& H, double& K,
                                          double& kappa1, double& kappa2,
                                          dVector3& unitNormal, double& gradMag);

    /// Computes exact voxel-based cubical-complex Euler characteristic chi = V - E + F - C
    /// for a binary indicator mask (periodic-aware).
    static double ComputeCubicalEulerCharacteristic(const Storage3D<int, 0>& mask,
                                                    const GridParameters& grid,
                                                    const BoundaryConditions* BC = nullptr);

    /// Welds coincident Marching-Tetrahedra vertices and applies volume-preserving
    /// Taubin (1995) lambda/mu smoothing to remove voxel staircasing artifacts.
    static void SmoothMeshTaubin(TriangleMesh& mesh,
                                 int iterations = 6,
                                 double lambda = 0.5,
                                 double mu = -0.53,
                                 double weldTol = 1.0e-9);

    /// Computes exact discrete differential-geometry curvature statistics on a TriangleMesh:
    /// area, signed volume, edge-dihedral int H dS, angle-defect int K dS, Euler char V-E+F,
    /// and vertex-wise cotangent H & Gaussian K distributions.
    static MeshCurvatureStats ComputeMeshCurvatures(const TriangleMesh& mesh);

    /// Computes exact 3D mean width L(D) = (1 / 2pi) int H dS = (1 / 4pi) sum_e l_e * beta_e
    /// from a closed surface mesh (sphere of radius R -> 2R; cube of side a -> 1.5a).
    static double ComputeMeshMeanWidth(const TriangleMesh& mesh);

    /// Evaluates the exact 3D MacPherson-Srolovitz (2007) grain growth law:
    ///   dV/dt = -2*pi*M*gamma * (L(D) - (1/6) * sum_i e_i(D))
    /// across all active grains, optionally correlating against tracked dV/dt trajectories.
    static MacPhersonSrolovitzStats ComputeMacPhersonSrolovitz(
        const PhaseField& Phase,
        const TopologySummary* topology = nullptr,
        const MorphologySummary* morphology = nullptr,
        const TrackingSummary* tracking = nullptr,
        const BoundaryConditions* BC = nullptr,
        const MicrostructureConfig& cfg = MicrostructureConfig());
};

} // namespace openphase

#endif // INTERFACE_GEOMETRY_ANALYZER_H
