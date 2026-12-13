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

#ifndef HOMOGENIZATION_ANALYZER_H
#define HOMOGENIZATION_ANALYZER_H

#include "Tools/Microstructure/MicrostructureTypes.h"
#include "PhaseField.h"

#include <vector>

namespace openphase
{

class OP_EXPORTS HomogenizationAnalyzer
{
 public:
    /// Runs configured FFT-based effective property homogenization (conductivity & elasticity).
    static HomogenizationSummary Analyze(const PhaseField& Phase,
                                         const MicrostructureConfig& cfg = MicrostructureConfig());

    /// Computes effective 3x3 thermal/electrical conductivity (or diffusivity) tensor K_eff
    /// using an exact Fourier-projected Conjugate Gradient (Zeman-Moulinec-Suquet) solver,
    /// along with Wiener and Hashin-Shtrikman analytical bounds verification.
    static EffectiveConductivityResult ComputeEffectiveConductivity(
        const PhaseField& Phase,
        const std::vector<double>& phaseConductivities,
        int maxIter = 200,
        double tol = 1.0e-5);

    /// Computes effective 6x6 Voigt elastic stiffness tensor C_eff, bulk/shear/Young's moduli,
    /// Poisson's ratio, Zener anisotropy, and Voigt/Reuss/Hashin-Shtrikman bounds using an
    /// exact Fourier-projected Conjugate Gradient Lippmann-Schwinger elasticity solver.
    static EffectiveElasticityResult ComputeEffectiveElasticity(
        const PhaseField& Phase,
        const std::vector<double>& phaseBulkModuli,
        const std::vector<double>& phaseShearModuli,
        int maxIter = 200,
        double tol = 1.0e-5);
};

} // namespace openphase

#endif // HOMOGENIZATION_ANALYZER_H
