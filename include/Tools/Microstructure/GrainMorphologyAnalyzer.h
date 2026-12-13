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

#ifndef GRAIN_MORPHOLOGY_ANALYZER_H
#define GRAIN_MORPHOLOGY_ANALYZER_H

#include "Tools/Microstructure/MicrostructureTypes.h"
#include "PhaseField.h"
#include "BoundaryConditions.h"

namespace openphase
{

class OP_EXPORTS GrainMorphologyAnalyzer
{
 public:
    /// Full morphological analysis: volumes, diffuse & DO surface areas, GSD & fits,
    /// periodic-safe centroids, gyration tensors, principal semi-axes, Zingg shapes,
    /// morphological orientation tensor / Herman's factors, and ASTM linear intercepts.
    static MorphologySummary Analyze(const PhaseField& Phase,
                                     const BoundaryConditions* BC = nullptr,
                                     const MicrostructureConfig& cfg = MicrostructureConfig());

    /// Computes diffuse gradient surface area (physical units) for every phase-field index.
    static std::vector<double> ComputeGrainSurfaceAreas(const PhaseField& Phase,
                                                        const BoundaryConditions* BC = nullptr);

    /// Computes ASTM E112 / ISO 643 mean linear intercepts along X, Y, Z.
    static LinearInterceptStats ComputeLinearIntercepts(const PhaseField& Phase,
                                                        const BoundaryConditions* BC = nullptr,
                                                        int numBins = 40);

    /// Periodic-aware connected-component labeling (Union-Find) on a target thermodynamic phase.
    /// connectivity: 6 (face), 18 (face+edge), or 26 (face+edge+corner) in 3D (4 or 8 in 2D).
    static ConnectedComponentResult LabelConnectedComponents(const PhaseField& Phase,
                                                             size_t targetPhase,
                                                             const BoundaryConditions* BC = nullptr,
                                                             double threshold = 0.5,
                                                             int connectivity = 6);

    /// Periodic-aware connected-component labeling on an arbitrary boolean mask Storage3D<int,0>.
    static ConnectedComponentResult LabelBinaryMask(const Storage3D<int, 0>& mask,
                                                    const GridParameters& grid,
                                                    const BoundaryConditions* BC = nullptr,
                                                    int connectivity = 6);
};

} // namespace openphase

#endif // GRAIN_MORPHOLOGY_ANALYZER_H
