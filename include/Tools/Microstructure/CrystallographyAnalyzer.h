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

#ifndef CRYSTALLOGRAPHY_ANALYZER_H
#define CRYSTALLOGRAPHY_ANALYZER_H

#include "Tools/Microstructure/MicrostructureTypes.h"
#include "PhaseField.h"
#include "Crystallography.h"
#include "SymmetryVariants.h"
#include "Orientations.h"
#include "BoundaryConditions.h"

namespace openphase
{

struct DisorientationResult
{
    double   AngleRad = 0.0;
    double   AngleDeg = 0.0;
    dVector3 AxisFZ   = {0.0, 0.0, 1.0}; ///< Axis folded into crystallographic Fundamental Zone
    dVector3 AxisLab  = {0.0, 0.0, 1.0}; ///< Axis in crystal A frame
    Quaternion DeltaQ;
};

class OP_EXPORTS CrystallographyAnalyzer
{
 public:
    /// Returns exact proper rotation group SO(3) symmetry quaternions for any of the 7 crystal systems.
    static std::vector<Quaternion> GetSymmetryQuaternions(LatticeSystems sym);

    /// Returns exact proper rotation matrices for any of the 7 crystal systems.
    static std::vector<dMatrix3x3> GetSymmetryMatrices(LatticeSystems sym);

    /// Effective orientation of grain idx (composing grain orientation and SymmetryVariants via
    /// proper quaternion multiplication).
    static Quaternion EffectiveGrainOrientation(const PhaseField& Phase,
                                                size_t grainIdx,
                                                const SymmetryVariants* SV = nullptr);

    /// Converts unit quaternion (active crystal->sample) to Bunge ZXZ Euler angles (phi1, Phi, phi2) in radians.
    static dVector3 QuaternionToBungeEuler(const Quaternion& q);

    /// Converts Bunge ZXZ Euler angles (phi1, Phi, phi2) in radians to active unit quaternion.
    static Quaternion BungeEulerToQuaternion(double phi1, double Phi, double phi2);

    /// Exact minimum-angle disorientation (angle + FZ axis) between two orientations under lattice symmetry.
    static DisorientationResult ComputeDisorientation(const Quaternion& qA,
                                                      const Quaternion& qB,
                                                      LatticeSystems sym = LatticeSystems::Cubic);

    /// Classifies a cubic grain boundary into CSL Sigma <= maxSigma using Brandon (15/sqrt(Sigma))
    /// or Palumbo-Aust (15/Sigma^(5/6)) criterion.
    static CSLMatch ClassifyCSLCubic(const Quaternion& qA,
                                     const Quaternion& qB,
                                     int maxSigma = 49,
                                     bool usePalumboAust = false);

    /// Unified symmetry-aware CSL and deformation-twin classifier supporting Cubic, Hexagonal (HCP,
    /// c/a-dependent {10-12}/{10-11}/{11-21}/{11-22} twins & basal CSLs), Tetragonal, and Orthorhombic.
    static CSLMatch ClassifyCSL(const Quaternion& qA,
                                const Quaternion& qB,
                                LatticeSystems sym = LatticeSystems::Cubic,
                                int maxSigma = 49,
                                bool usePalumboAust = false,
                                double cOverA = 1.63299316);

    /// Symmetry-exact Inverse Pole Figure RGB color in [0, 1]^3 for any of the 7 crystal systems
    /// and any sample reference direction.
    static dVector3 ComputeIPFColor(const Quaternion& q,
                                    const dVector3& sampleDir,
                                    LatticeSystems sym = LatticeSystems::Cubic);

    /// Computes Markley (2007) symmetry-aligned mean quaternion of a weighted set of orientations.
    static Quaternion AverageQuaternions(const std::vector<Quaternion>& quats,
                                         const std::vector<double>& weights,
                                         LatticeSystems sym = LatticeSystems::Cubic);

    /// Theoretical Mackenzie (1958) random cubic disorientation CDF at angleDeg in [0, 62.8].
    static double MackenzieCubicCDF(double angleDeg);

    /// Theoretical random-texture Mackenzie / Morawiec disorientation CDF for any crystal symmetry
    /// (Cubic, Hexagonal, Tetragonal, Trigonal, Orthorhombic, Monoclinic, Triclinic).
    static double MackenzieCDF(double angleDeg, LatticeSystems sym = LatticeSystems::Cubic);

    /// Computes maximum Schmid factor for a grain orientation, crystal symmetry, and uniaxial load direction.
    /// slipMode: "Auto", "FCC", "BCC", "HCP", "Tetragonal", or "Orthorhombic".
    static double ComputeSchmidFactor(const Quaternion& q,
                                      const dVector3& loadDir,
                                      LatticeSystems sym,
                                      int* activeSlipIdx = nullptr,
                                      const std::string& slipMode = "Auto",
                                      double cOverA = 1.63299316);

    /// Computes binned 5-parameter Grain Boundary Character Distribution (SO(3) x S^2) in MRD.
    static GBCD5DData Compute5DGBCD(const std::vector<BoundarySegment>& boundaries,
                                    const std::vector<Quaternion>& grainQuats,
                                    LatticeSystems sym = LatticeSystems::Cubic);

    /// Inverts relative grain boundary energies (gamma_class / gamma_ref) from triple-junction
    /// dihedral angles using log-linear least-squares solution of Herring's sine law.
    static HerringInversionResult InvertHerringEnergies(const TopologySummary& topology);

    /// Full crystallography, texture (ODF, Pole Figures, Texture Components), 5-parameter GBCD,
    /// CSL classification, Schmid factors, and (when Orientations is provided) KAM/GROD/GOS/GND.
    /// Also enriches BoundarySegments and TripleJunctions in topology if passed non-null.
    static CrystallographySummary Analyze(const PhaseField& Phase,
                                          const Crystallography* CR = nullptr,
                                          const SymmetryVariants* SV = nullptr,
                                          const Orientations* OR = nullptr,
                                          const BoundaryConditions* BC = nullptr,
                                          const MorphologySummary* morphology = nullptr,
                                          TopologySummary* topology = nullptr,
                                          const MicrostructureConfig& cfg = MicrostructureConfig());
};

} // namespace openphase

#endif // CRYSTALLOGRAPHY_ANALYZER_H
