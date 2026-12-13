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

#ifndef MICROSTRUCTURE_TRACKER_H
#define MICROSTRUCTURE_TRACKER_H

#include "Tools/Microstructure/MicrostructureTypes.h"
#include "PhaseField.h"
#include "BoundaryConditions.h"

#include <map>
#include <set>
#include <vector>

namespace openphase
{

class OP_EXPORTS MicrostructureTracker
{
 public:
    void Reset();

    /// Updates temporal tracking with a new snapshot: detects births/deaths/merges/splits,
    /// updates per-grain dR/dt & dV/dt trajectories, fits grain growth exponent n, JMAK/Avrami
    /// kinetics, LSW cubic coarsening, and dendrite tip/PDAS/SDAS kinetics.
    TrackingSummary Update(int tStep,
                           double time,
                           const PhaseField& Phase,
                           const MorphologySummary& morphology,
                           const TopologySummary* topology = nullptr,
                           const BoundaryConditions* BC = nullptr,
                           const MicrostructureConfig& cfg = MicrostructureConfig());

    /// Standalone dendrite / solidification front analyzer (tip position, parabolic tip radius,
    /// primary & secondary dendrite arm spacing via 1D FFT spectral analysis).
    static DendriteKinetics AnalyzeDendrite(const PhaseField& Phase,
                                            size_t solidPhase,
                                            int growthAxis = 2,
                                            double prevTipPos = -1.0,
                                            double dt = 0.0);

    const TrackingSummary& Summary() const { return State; }

    /// Persists full tracker state (histories, previous grain states, trajectories, events)
    /// so restarted OpenPhase simulations continue tracking seamlessly.
    bool WriteCheckpoint(const std::string& filePath) const;

    /// Restores tracker state from a checkpoint written by WriteCheckpoint().
    bool ReadCheckpoint(const std::string& filePath);

 private:
    struct PrevGrainState
    {
        size_t PhaseIndex  = 0;
        double Volume      = 0.0;
        double EquivRadius = 0.0;
        dVector3 Centroid  = dVector3::ZeroVector();
        std::vector<size_t> Neighbors;
    };

    bool   Initialized    = false;
    int    PrevTimeStep   = 0;
    double PrevTime       = 0.0;
    double PrevTipPos     = -1.0;

    std::map<size_t, PrevGrainState> PrevGrains;
    std::vector<double> TimeHistory;
    std::vector<double> MeanRadiusHistory;
    std::vector<double> NormRadiusStdHistory;
    std::vector<double> TransformFracHistory;

    TrackingSummary State;

    void FitKinetics(int targetTransformPhase);
};

} // namespace openphase

#endif // MICROSTRUCTURE_TRACKER_H
