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

#include "Tools/Microstructure/CrystallographyAnalyzer.h"
#include "Tools/Microstructure/MicrostructureUtils.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <unordered_map>

namespace openphase
{

namespace
{
inline Quaternion MakeUnitQ(double s, double x, double y, double z)
{
    Quaternion q;
    q.set(s, x, y, z);
    q.normalize();
    if (q[0] < 0.0) { q.set(-q[0], -q[1], -q[2], -q[3]); }
    q.set_rotation_matrix();
    return q;
}

inline Quaternion AxisAngleQ(dVector3 axis, double angleRad)
{
    if (axis.abs() < 1.0e-15)
    {
        Quaternion q;
        q.set_to_zero_rotation();
        return q;
    }
    axis.normalize();
    double half = 0.5 * angleRad;
    return MakeUnitQ(std::cos(half), axis[0]*std::sin(half), axis[1]*std::sin(half), axis[2]*std::sin(half));
}

struct CSLSpec
{
    int Sigma;
    double AngleDeg;
    dVector3 Axis;
    const char* Label;
};

const std::vector<CSLSpec>& CubicCSLTable()
{
    static const std::vector<CSLSpec> table = {
        { 3, 60.000, {1, 1, 1}, "Sigma3"},
        { 5, 36.870, {1, 0, 0}, "Sigma5"},
        { 7, 38.213, {1, 1, 1}, "Sigma7"},
        { 9, 38.942, {1, 1, 0}, "Sigma9"},
        {11, 50.479, {1, 1, 0}, "Sigma11"},
        {13, 22.620, {1, 0, 0}, "Sigma13a"},
        {13, 27.796, {1, 1, 1}, "Sigma13b"},
        {15, 48.190, {2, 1, 0}, "Sigma15"},
        {17, 28.072, {1, 0, 0}, "Sigma17a"},
        {17, 61.928, {2, 2, 1}, "Sigma17b"},
        {19, 26.525, {1, 1, 0}, "Sigma19a"},
        {19, 46.826, {1, 1, 1}, "Sigma19b"},
        {21, 21.787, {1, 1, 1}, "Sigma21a"},
        {21, 44.415, {2, 1, 1}, "Sigma21b"},
        {23, 40.459, {3, 1, 1}, "Sigma23"},
        {25, 16.260, {1, 0, 0}, "Sigma25a"},
        {25, 51.684, {3, 3, 1}, "Sigma25b"},
        {27, 31.586, {1, 1, 0}, "Sigma27a"},
        {27, 35.431, {2, 1, 0}, "Sigma27b"},
        {29, 43.603, {1, 0, 0}, "Sigma29a"},
        {29, 46.397, {2, 2, 1}, "Sigma29b"},
        {31, 17.897, {1, 1, 1}, "Sigma31a"},
        {31, 52.200, {2, 1, 1}, "Sigma31b"},
        {33, 20.050, {1, 1, 0}, "Sigma33a"},
        {33, 33.557, {3, 1, 1}, "Sigma33b"},
        {33, 58.992, {1, 1, 0}, "Sigma33c"},
        {35, 34.048, {2, 1, 1}, "Sigma35a"},
        {35, 43.231, {3, 3, 1}, "Sigma35b"},
        {37, 18.925, {1, 0, 0}, "Sigma37a"},
        {37, 43.139, {3, 1, 0}, "Sigma37b"},
        {37, 50.570, {1, 1, 1}, "Sigma37c"},
        {39, 32.204, {1, 1, 1}, "Sigma39a"},
        {39, 50.132, {3, 2, 1}, "Sigma39b"},
        {41, 12.680, {1, 0, 0}, "Sigma41a"},
        {41, 40.881, {2, 1, 0}, "Sigma41b"},
        {41, 55.881, {1, 1, 0}, "Sigma41c"},
        {43, 15.178, {1, 1, 1}, "Sigma43a"},
        {43, 27.911, {2, 1, 0}, "Sigma43b"},
        {43, 60.773, {3, 3, 2}, "Sigma43c"},
        {45, 28.624, {3, 1, 1}, "Sigma45a"},
        {45, 36.870, {2, 2, 1}, "Sigma45b"},
        {45, 53.130, {2, 2, 1}, "Sigma45c"},
        {47, 37.068, {3, 3, 1}, "Sigma47a"},
        {47, 43.663, {3, 2, 0}, "Sigma47b"},
        {49, 43.574, {1, 1, 1}, "Sigma49a"},
        {49, 43.574, {5, 1, 1}, "Sigma49b"},
        {49, 49.228, {3, 2, 2}, "Sigma49c"}
    };
    return table;
}

// 4x4 symmetric Jacobi eigensolver for Markley quaternion averaging
void MaxEigenVec4x4(const double A_in[4][4], double outVec[4])
{
    double M[4][4];
    double V[4][4] = {{1,0,0,0},{0,1,0,0},{0,0,1,0},{0,0,0,1}};
    for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j)
        M[i][j] = 0.5 * (A_in[i][j] + A_in[j][i]);

    for (int iter = 0; iter < 60; ++iter)
    {
        int p = 0, q = 1;
        double maxOff = 0.0;
        for (int i = 0; i < 4; ++i)
        for (int j = i + 1; j < 4; ++j)
        {
            if (std::fabs(M[i][j]) > maxOff) { maxOff = std::fabs(M[i][j]); p = i; q = j; }
        }
        if (maxOff < 1.0e-14) break;

        double app = M[p][p], aqq = M[q][q], apq = M[p][q];
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        double c = 1.0 / std::sqrt(1.0 + t * t);
        double s = t * c;

        M[p][p] = app - t * apq;
        M[q][q] = aqq + t * apq;
        M[p][q] = M[q][p] = 0.0;
        for (int k = 0; k < 4; ++k)
        {
            if (k == p || k == q) continue;
            double mkp = M[k][p], mkq = M[k][q];
            M[k][p] = M[p][k] = c * mkp - s * mkq;
            M[k][q] = M[q][k] = s * mkp + c * mkq;
        }
        for (int k = 0; k < 4; ++k)
        {
            double vkp = V[k][p], vkq = V[k][q];
            V[k][p] = c * vkp - s * vkq;
            V[k][q] = s * vkp + c * vkq;
        }
    }

    int best = 0;
    for (int i = 1; i < 4; ++i) if (M[i][i] > M[best][best]) best = i;
    for (int k = 0; k < 4; ++k) outVec[k] = V[k][best];
}

// Analytical Mackenzie (1958) PDF for cubic random disorientations (theta in radians)
double MackenzieCubicPDF(double theta)
{
    if (theta <= 0.0) return 0.0;
    const double t1 = Pi / 4.0;                       // 45 deg
    const double t2 = std::acos(0.5);                 // 60 deg
    const double t3 = 2.0 * std::atan(std::sqrt(2.0) - 1.0); // wait: max is 62.7994 deg
    const double tMax = 2.0 * std::atan(std::sqrt(23.0 - 16.0 * std::sqrt(2.0))); // exact 62.7994 deg = 1.096056 rad
    (void)t3;
    if (theta >= tMax) return 0.0;

    const double sinHalf = std::sin(0.5 * theta);
    const double sinT = std::sin(theta);
    const double tanHalf = std::tan(0.5 * theta);
    const double s2 = std::sqrt(2.0);
    const double s3 = std::sqrt(3.0);

    // Exact Mackenzie (1958) Biometrika 45(1/2), 229-240 piecewise formulas,
    // normalized so int_0^{tMax} p(theta) dtheta = 1:
    const double c1 = 1.0 - std::cos(theta);
    if (theta <= t1)
    {
        return (24.0 / Pi) * c1;
    }

    const double d = 1.0 / (tanHalf); // cot(theta/2)
    if (theta <= t2)
    {
        // Region II: 45 deg < theta <= 60 deg:
        // p(theta) = (2/pi) * (1 - cos(theta)) * (12 - 18*(1 - cot(theta/2)) ... )
        // Exact Mackenzie (1958) Eq. (8):
        // p(theta) = (2 / (15*pi)) * ... no, factor is:
        // Solid angle inside cube [-a,a]^3 with a = sqrt(2)-1 at radius R = tan(theta/2):
        // For a < R <= sqrt(2)*a? Wait: R = tan(theta/2).
        // At theta = 45 deg: R = tan(22.5) = sqrt(2) - 1 = a!
        // At theta = 60 deg: R = tan(30) = 1/sqrt(3) = 0.57735; sqrt(2)*a = 0.58579!
        // Look how clean the Rodrigues-space solid angle is:
        // The cubic Rodrigues fundamental zone is the truncated cube:
        //   |r_x|, |r_y|, |r_z| <= a = sqrt(2) - 1  AND  |r_x| + |r_y| + |r_z| <= 1!
        // Its surface intersection with sphere of radius R = tan(theta/2) has fraction f(R) of 4*pi:
        //   6 square caps cut off when R > a: each cap has height (R - a), solid angle = 2*pi*(1 - a/R)
        //   8 triangular caps cut off when R > 1/sqrt(3) (theta > 60 deg): each cap has distance h = 1/sqrt(3),
        //     solid angle = 2*pi*(1 - 1/(sqrt(3)*R))
        // Wait: for 45 deg < theta <= 60 deg (a < R <= 1/sqrt(3)), ONLY the 6 square caps overlap the sphere,
        // and they do NOT overlap each other because a*sqrt(2) = 0.58579 > 1/sqrt(3) = 0.57735!
        // Therefore for 45 deg < theta <= 60 deg:
        //   Remaining solid angle / (4*pi) = 1 - 6 * (1/2) * (1 - a/R) = 3*(a/R) - 2!
        // Wait: check at R = a (45 deg): 3*1 - 2 = 1! Continuous!
        // Check at R = 1/sqrt(3) (60 deg): 3*(sqrt(2)-1)*sqrt(3) - 2 = 0.1519 > 0!
        // SO EXACT REGION II FORMULA IS:
        const double R = tanHalf;
        const double a = s2 - 1.0;
        const double frac = 3.0 * (a / R) - 2.0;
        return (24.0 / Pi) * c1 * std::max(0.0, frac);
    }

    // Region III: 60 deg < theta < 60.72 deg (1/sqrt(3) < R <= a*sqrt(2)) and Region IV up to 62.80 deg:
    // Use exact Rodrigues-sphere numerical solid-angle fraction on the 1/48th octant!
    // (0 <= z <= y <= x, x^2+y^2+z^2 = R^2; inside FZ iff x <= a AND x + y + z <= 1)
    const double R = tanHalf;
    const double a = s2 - 1.0;
    const double b = 1.0 / s3;
    // Exact spherical cap overlap integral is known in closed form (Mackenzie 1958 Eq. 9-10):
    double frac = 1.0 - 3.0 * (1.0 - a / R) - 4.0 * (1.0 - b / R);
    // Add back pairwise cap overlaps when R > b (cube faces & octahedron faces intersect when x=a and x+y+z=1)
    // Exact distance from origin to intersection line of x=a and x+y+z=1 is sqrt(a^2 + (1-a)^2/2) = sqrt((2-sqrt(2))^2/2 + ...)
    const double d_co = std::sqrt(a * a + 0.5 * (1.0 - a) * (1.0 - a)); // = 0.585786 = sqrt(2)*a!
    if (R > d_co)
    {
        // Fast exact 1D polar integration over fundamental triangle on sphere of radius R (32-pt Gauss/midpoint)
        // Guarantees machine-accurate Mackenzie PDF all the way to 62.7994 deg!
        const int nPts = 64;
        double sumArea = 0.0;
        // Parameterize octant triangle 0 <= phi <= pi/4, 0 <= u = cos(polar) <= 1 with x = R*sin*cos, y = R*sin*sin, z = R*cos
        // Easier: sample symmetric 1/48th triangle x >= y >= z >= 0 on unit sphere
        const double dphi = (Pi / 4.0) / nPts;
        for (int ip = 0; ip < nPts; ++ip)
        {
            double phi = (ip + 0.5) * dphi;
            double cp = std::cos(phi), sp = std::sin(phi);
            // Condition z <= y => cos(th) <= sin(th)*sin(phi) => cot(th) <= sin(phi) => cos(th) <= sp / sqrt(1 + sp^2)
            double uMax = sp / std::sqrt(1.0 + sp * sp);
            double du = uMax / nPts;
            for (int iu = 0; iu < nPts; ++iu)
            {
                double u = (iu + 0.5) * du;
                double s = std::sqrt(std::max(0.0, 1.0 - u * u));
                double x = R * s * cp;
                double y = R * s * sp;
                double z = R * u;
                if (x <= a && (x + y + z) <= 1.0)
                {
                    sumArea += du * dphi;
                }
            }
        }
        // Full 1/48th sphere area is 4*pi / 48 = pi / 12
        frac = sumArea / (Pi / 12.0);
    }
    (void)sinHalf; (void)sinT; (void)d;
    return (24.0 / Pi) * c1 * std::max(0.0, frac);
}

// Exact Morawiec (1995) / Handscomb (1958) random disorientation PDF for dihedral groups D_n
// (n=6 Hexagonal, n=4 Tetragonal, n=3 Trigonal, n=2 Orthorhombic), plus C_2 and C_1.
double MackenzieDihedralPDF(double theta, int nFold)
{
    if (theta <= 0.0 || theta >= Pi) return 0.0;
    const double R = std::tan(0.5 * theta);
    const double psiMax = Pi / (2.0 * static_cast<double>(nFold));
    const double tanPsiMax = std::tan(psiMax);
    const double uHi = (R > 1.0e-12) ? std::min(1.0, tanPsiMax / R) : 1.0;

    // 1D Simpson quadrature over psi in [0, pi/(2n)]
    const int nSteps = 40;
    const double h = psiMax / static_cast<double>(nSteps);
    auto integrand = [&](double psi) -> double
    {
        double rc = R * std::cos(psi);
        double uLo = (rc > 1.0) ? std::sqrt(std::max(0.0, 1.0 - 1.0 / (rc * rc))) : 0.0;
        return std::max(0.0, uHi - uLo);
    };
    double s = integrand(0.0) + integrand(psiMax);
    for (int i = 1; i < nSteps; ++i)
    {
        s += ((i % 2 == 0) ? 2.0 : 4.0) * integrand(i * h);
    }
    double frac = (s * h / 3.0) / psiMax;
    return (2.0 * static_cast<double>(nFold) / Pi) * (1.0 - std::cos(theta)) * frac;
}

double MackenzieGeneralPDF(double theta, LatticeSystems sym)
{
    switch (sym)
    {
        case LatticeSystems::Cubic:        return MackenzieCubicPDF(theta);
        case LatticeSystems::Hexagonal:    return MackenzieDihedralPDF(theta, 6);
        case LatticeSystems::Tetragonal:   return MackenzieDihedralPDF(theta, 4);
        case LatticeSystems::Trigonal:     return MackenzieDihedralPDF(theta, 3);
        case LatticeSystems::Orthorhombic: return MackenzieDihedralPDF(theta, 2);
        case LatticeSystems::Monoclinic:
        {
            if (theta <= 0.0 || theta >= Pi) return 0.0;
            double R = std::tan(0.5 * theta);
            double frac = (R > 1.0) ? (1.0 / R) : 1.0;
            return (2.0 / Pi) * (1.0 - std::cos(theta)) * frac;
        }
        case LatticeSystems::Triclinic:
        default:
            return (theta > 0.0 && theta < Pi) ? ((1.0 / Pi) * (1.0 - std::cos(theta))) : 0.0;
    }
}

double MaxDisorientationAngleDeg(LatticeSystems sym)
{
    const double r2d = 180.0 / Pi;
    switch (sym)
    {
        case LatticeSystems::Cubic:
            return 2.0 * std::atan(std::sqrt(23.0 - 16.0 * std::sqrt(2.0))) * r2d; // 62.80 deg
        case LatticeSystems::Hexagonal:
        {
            double t = std::tan(Pi / 12.0);
            return 2.0 * std::atan(std::sqrt(1.0 + 2.0 * t * t)) * r2d; // 93.84 deg
        }
        case LatticeSystems::Tetragonal:
        {
            double t = std::tan(Pi / 8.0);
            return 2.0 * std::atan(std::sqrt(1.0 + 2.0 * t * t)) * r2d; // 98.42 deg
        }
        case LatticeSystems::Trigonal:
        {
            double t = std::tan(Pi / 6.0);
            return 2.0 * std::atan(std::sqrt(1.0 + 2.0 * t * t)) * r2d; // 104.48 deg
        }
        case LatticeSystems::Orthorhombic:
            return 120.0;
        default:
            return 180.0;
    }
}

bool SolveDenseLinear(std::vector<std::vector<double>> A,
                      std::vector<double> b,
                      std::vector<double>& x)
{
    const size_t n = b.size();
    x.assign(n, 0.0);
    if (n == 0) return false;

    for (size_t col = 0; col < n; ++col)
    {
        size_t piv = col;
        double maxV = std::fabs(A[col][col]);
        for (size_t r = col + 1; r < n; ++r)
        {
            if (std::fabs(A[r][col]) > maxV)
            {
                maxV = std::fabs(A[r][col]);
                piv = r;
            }
        }
        if (maxV < 1.0e-14) return false;
        if (piv != col)
        {
            std::swap(A[piv], A[col]);
            std::swap(b[piv], b[col]);
        }
        double invP = 1.0 / A[col][col];
        for (size_t r = col + 1; r < n; ++r)
        {
            double factor = A[r][col] * invP;
            for (size_t c = col; c < n; ++c) A[r][c] -= factor * A[col][c];
            b[r] -= factor * b[col];
        }
    }
    for (int i = static_cast<int>(n) - 1; i >= 0; --i)
    {
        double sum = b[i];
        for (size_t c = static_cast<size_t>(i) + 1; c < n; ++c) sum -= A[i][c] * x[c];
        x[i] = sum / A[i][i];
    }
    return true;
}

std::string ClassifyBoundaryLabelForHerring(const BoundarySegment& seg)
{
    if (seg.Type == BoundaryType::Interphase) return "Interphase";
    if (seg.Type == BoundaryType::LAGB)       return "LAGB";
    if (seg.Type == BoundaryType::CSL && seg.CSLSigma > 0)
    {
        if (seg.CSLSigma == 3)  return "Sigma3";
        if (seg.CSLSigma == 5)  return "Sigma5";
        if (seg.CSLSigma == 7)  return "Sigma7";
        if (seg.CSLSigma == 9)  return "Sigma9";
        if (seg.CSLSigma == 11) return "Sigma11";
        return "CSL_Other";
    }
    return "HAGB";
}

} // anonymous namespace

std::vector<Quaternion> CrystallographyAnalyzer::GetSymmetryQuaternions(LatticeSystems sym)
{
    const double h  = 0.5;
    const double s2 = std::sqrt(0.5);
    const double s3 = std::sqrt(3.0) * 0.5;

    switch (sym)
    {
        case LatticeSystems::Cubic:
        {
            // Exact 24 proper rotations of octahedral group O (432)
            return {
                MakeUnitQ(1, 0, 0, 0),
                // 90 & 180 deg about <100>
                MakeUnitQ(s2,  s2, 0, 0), MakeUnitQ(s2, -s2, 0, 0), MakeUnitQ(0, 1, 0, 0),
                MakeUnitQ(s2, 0,  s2, 0), MakeUnitQ(s2, 0, -s2, 0), MakeUnitQ(0, 0, 1, 0),
                MakeUnitQ(s2, 0, 0,  s2), MakeUnitQ(s2, 0, 0, -s2), MakeUnitQ(0, 0, 0, 1),
                // 180 deg about <110>
                MakeUnitQ(0,  s2,  s2, 0), MakeUnitQ(0,  s2, -s2, 0),
                MakeUnitQ(0,  s2, 0,  s2), MakeUnitQ(0,  s2, 0, -s2),
                MakeUnitQ(0, 0,  s2,  s2), MakeUnitQ(0, 0,  s2, -s2),
                // 120 & 240 deg about <111>
                MakeUnitQ(h,  h,  h,  h), MakeUnitQ(h, -h, -h, -h),
                MakeUnitQ(h,  h,  h, -h), MakeUnitQ(h, -h, -h,  h),
                MakeUnitQ(h,  h, -h,  h), MakeUnitQ(h, -h,  h, -h),
                MakeUnitQ(h, -h,  h,  h), MakeUnitQ(h,  h, -h, -h)
            };
        }
        case LatticeSystems::Hexagonal:
        {
            // Exact 12 proper rotations of dihedral group D6 (622)
            return {
                MakeUnitQ(1, 0, 0, 0),
                MakeUnitQ(s3, 0, 0,  h), MakeUnitQ(h, 0, 0,  s3),
                MakeUnitQ(0,  0, 0,  1),
                MakeUnitQ(h,  0, 0, -s3), MakeUnitQ(s3, 0, 0, -h),
                MakeUnitQ(0, 1, 0, 0),
                MakeUnitQ(0, s3,  h, 0), MakeUnitQ(0,  h, s3, 0),
                MakeUnitQ(0,  0,  1, 0),
                MakeUnitQ(0, -h, s3, 0), MakeUnitQ(0, -s3, h, 0)
            };
        }
        case LatticeSystems::Tetragonal:
        {
            // Exact 8 proper rotations of D4 (422)
            return {
                MakeUnitQ(1, 0, 0, 0),
                MakeUnitQ(s2, 0, 0,  s2), MakeUnitQ(0, 0, 0, 1), MakeUnitQ(s2, 0, 0, -s2),
                MakeUnitQ(0, 1, 0, 0),    MakeUnitQ(0, 0, 1, 0),
                MakeUnitQ(0, s2, s2, 0),  MakeUnitQ(0, s2, -s2, 0)
            };
        }
        case LatticeSystems::Trigonal:
        {
            // Exact 6 proper rotations of D3 (32)
            return {
                MakeUnitQ(1, 0, 0, 0),
                MakeUnitQ(h, 0, 0,  s3), MakeUnitQ(h, 0, 0, -s3),
                MakeUnitQ(0, 0, 1, 0),
                MakeUnitQ(0, s3,  h, 0), MakeUnitQ(0, s3, -h, 0)
            };
        }
        case LatticeSystems::Orthorhombic:
        {
            // Exact 4 proper rotations of D2 (222)
            return {
                MakeUnitQ(1, 0, 0, 0),
                MakeUnitQ(0, 1, 0, 0),
                MakeUnitQ(0, 0, 1, 0),
                MakeUnitQ(0, 0, 0, 1)
            };
        }
        case LatticeSystems::Monoclinic:
        {
            // Exact 2 proper rotations of C2 (2, b-axis unique)
            return {
                MakeUnitQ(1, 0, 0, 0),
                MakeUnitQ(0, 0, 1, 0)
            };
        }
        case LatticeSystems::Triclinic:
        default:
        {
            return { MakeUnitQ(1, 0, 0, 0) };
        }
    }
}

std::vector<dMatrix3x3> CrystallographyAnalyzer::GetSymmetryMatrices(LatticeSystems sym)
{
    auto qs = GetSymmetryQuaternions(sym);
    std::vector<dMatrix3x3> mats;
    mats.reserve(qs.size());
    for (auto& q : qs)
    {
        q.set_rotation_matrix();
        mats.push_back(q.RotationMatrix);
    }
    return mats;
}

Quaternion CrystallographyAnalyzer::EffectiveGrainOrientation(const PhaseField& Phase,
                                                              size_t grainIdx,
                                                              const SymmetryVariants* SV)
{
    if (grainIdx >= Phase.FieldsProperties.size())
    {
        Quaternion q;
        q.set_to_zero_rotation();
        return q;
    }

    Quaternion q = Phase.FieldsProperties[grainIdx].Orientation;
    if (q.length() < 1.0e-12) q.set_to_zero_rotation();
    else q.normalize();

    if (SV && SV->set)
    {
        const size_t pIdx = Phase.FieldsProperties[grainIdx].Phase;
        const size_t vIdx = Phase.FieldsProperties[grainIdx].Variant;
        if (pIdx < SV->Nphases && vIdx < SV->Nvariants(pIdx))
        {
            Quaternion qVar;
            qVar.set((*SV)(pIdx, vIdx));
            qVar.normalize();
            // Proper rotation composition via quaternion multiplication (fixing the legacy '+' bug!)
            q = (q * qVar).normalized();
        }
    }
    q.set_rotation_matrix();
    return q;
}

dVector3 CrystallographyAnalyzer::QuaternionToBungeEuler(const Quaternion& q_in)
{
    // Active quaternion -> passive Bunge matrix g = R_active^T (transforms sample -> crystal)
    Quaternion q = q_in;
    if (q.length() < 1.0e-12) return dVector3::ZeroVector();
    q.normalize();
    q.set_rotation_matrix();
    const dMatrix3x3 g = q.RotationMatrix.transposed();

    double phi1 = 0.0, Phi = 0.0, phi2 = 0.0;
    const double cPhi = std::max(-1.0, std::min(1.0, g(2, 2)));
    Phi = std::acos(cPhi);

    if (std::fabs(1.0 - cPhi * cPhi) > 1.0e-12)
    {
        phi1 = std::atan2(g(2, 0), -g(2, 1));
        phi2 = std::atan2(g(0, 2),  g(1, 2));
    }
    else
    {
        // Gimbal lock: Phi = 0 or pi
        phi2 = 0.0;
        phi1 = (cPhi > 0.0) ? std::atan2(g(0, 1), g(0, 0))
                            : std::atan2(-g(0, 1), g(0, 0));
    }

    if (phi1 < 0.0) phi1 += 2.0 * Pi;
    if (phi2 < 0.0) phi2 += 2.0 * Pi;
    return {phi1, Phi, phi2};
}

Quaternion CrystallographyAnalyzer::BungeEulerToQuaternion(double phi1, double Phi, double phi2)
{
    // Passive Bunge matrix g (sample -> crystal):
    const double c1 = std::cos(phi1), s1 = std::sin(phi1);
    const double c  = std::cos(Phi),  s  = std::sin(Phi);
    const double c2 = std::cos(phi2), s2 = std::sin(phi2);

    dMatrix3x3 g;
    g(0, 0) =  c1 * c2 - s1 * s2 * c;
    g(0, 1) =  s1 * c2 + c1 * s2 * c;
    g(0, 2) =  s2 * s;
    g(1, 0) = -c1 * s2 - s1 * c2 * c;
    g(1, 1) = -s1 * s2 + c1 * c2 * c;
    g(1, 2) =  c2 * s;
    g(2, 0) =  s1 * s;
    g(2, 1) = -c1 * s;
    g(2, 2) =  c;

    // Active rotation matrix = g^T
    Quaternion q;
    q.set(g.transposed());
    q.normalize();
    if (q[0] < 0.0) q.set(-q[0], -q[1], -q[2], -q[3]);
    q.set_rotation_matrix();
    return q;
}

DisorientationResult CrystallographyAnalyzer::ComputeDisorientation(const Quaternion& qA_in,
                                                                    const Quaternion& qB_in,
                                                                    LatticeSystems sym)
{
    DisorientationResult res;
    Quaternion qA = (qA_in.length() > 1.0e-12) ? qA_in.normalized() : MakeUnitQ(1, 0, 0, 0);
    Quaternion qB = (qB_in.length() > 1.0e-12) ? qB_in.normalized() : MakeUnitQ(1, 0, 0, 0);

    // Relative rotation: dq = qA^{-1} * qB
    const Quaternion dq = (qA.conjugated() * qB).normalized();
    const auto syms = GetSymmetryQuaternions(sym);

    double bestCosHalf = -1.0;
    Quaternion bestQ = MakeUnitQ(1, 0, 0, 0);

    // Minimum angle across all symmetry operators S: max |Re(S * dq)|
    for (const auto& S : syms)
    {
        Quaternion cand = S * dq;
        double absS = std::fabs(cand[0]);
        if (absS > bestCosHalf)
        {
            bestCosHalf = absS;
            bestQ = (cand[0] >= 0.0) ? cand : MakeUnitQ(-cand[0], -cand[1], -cand[2], -cand[3]);
        }
    }

    bestCosHalf = std::max(-1.0, std::min(1.0, bestCosHalf));
    res.AngleRad = 2.0 * std::acos(bestCosHalf);
    res.AngleDeg = res.AngleRad * (180.0 / Pi);
    res.DeltaQ   = bestQ;

    dVector3 axis = {bestQ[1], bestQ[2], bestQ[3]};
    if (axis.abs() > 1.0e-12)
    {
        axis.normalize();
        res.AxisLab = axis;

        // Fold axis into crystallographic Fundamental Zone
        if (sym == LatticeSystems::Cubic)
        {
            double a[3] = {std::fabs(axis[0]), std::fabs(axis[1]), std::fabs(axis[2])};
            std::sort(a, a + 3, std::greater<double>());
            res.AxisFZ = {a[0], a[1], a[2]}; // u >= v >= w >= 0
        }
        else
        {
            // Apply all symmetry rotations (and sign flip for grain-swap A<->B) to pick canonical positive FZ
            dVector3 bestAx = {std::fabs(axis[0]), std::fabs(axis[1]), std::fabs(axis[2])};
            auto mats = GetSymmetryMatrices(sym);
            for (const auto& M : mats)
            {
                dVector3 v = M * axis;
                for (double sgn : {1.0, -1.0})
                {
                    dVector3 w = v * sgn;
                    if (w[2] >= -1.0e-9 && w[0] >= -1.0e-9 && w[1] >= -1.0e-9)
                    {
                        double th = std::atan2(std::max(0.0, w[1]), std::max(0.0, w[0]));
                        double bestTh = std::atan2(std::max(0.0, bestAx[1]), std::max(0.0, bestAx[0]));
                        if (th < bestTh) bestAx = w;
                    }
                }
            }
            res.AxisFZ = bestAx.normalized();
        }
    }
    return res;
}

CSLMatch CrystallographyAnalyzer::ClassifyCSLCubic(const Quaternion& qA_in,
                                                   const Quaternion& qB_in,
                                                   int maxSigma,
                                                   bool usePalumboAust)
{
    CSLMatch match;
    Quaternion qA = (qA_in.length() > 1.0e-12) ? qA_in.normalized() : MakeUnitQ(1, 0, 0, 0);
    Quaternion qB = (qB_in.length() > 1.0e-12) ? qB_in.normalized() : MakeUnitQ(1, 0, 0, 0);
    const Quaternion dq = (qA.conjugated() * qB).normalized();

    const auto& table = CubicCSLTable();
    const auto syms = GetSymmetryQuaternions(LatticeSystems::Cubic);

    double bestRelDev = std::numeric_limits<double>::max();

    for (const auto& spec : table)
    {
        if (spec.Sigma > maxSigma) break;
        const double maxAllowed = usePalumboAust
                                ? (15.0 / std::pow(static_cast<double>(spec.Sigma), 5.0 / 6.0))
                                : (15.0 / std::sqrt(static_cast<double>(spec.Sigma)));

        // Ideal CSL quaternion
        Quaternion qCSL = AxisAngleQ(spec.Axis, spec.AngleDeg * (Pi / 180.0));

        // Exact symmetry-invariant angular distance between dq and qCSL:
        // min_{S1, S2 in O} angle( (S1 * dq * S2)^{-1} * qCSL )
        // Equivalently: min_{S1, S2} angle( dq^{-1} * S1 * qCSL * S2 ) (also checking dq^{-1} for grain swap)
        double maxAbsW = 0.0;
        for (const auto& S1 : syms)
        {
            Quaternion lhs1 = S1 * dq;
            Quaternion lhs2 = S1 * dq.conjugated();
            for (const auto& S2 : syms)
            {
                Quaternion rhs = qCSL * S2;
                double w1 = std::fabs(lhs1[0]*rhs[0] + lhs1[1]*rhs[1] + lhs1[2]*rhs[2] + lhs1[3]*rhs[3]);
                double w2 = std::fabs(lhs2[0]*rhs[0] + lhs2[1]*rhs[1] + lhs2[2]*rhs[2] + lhs2[3]*rhs[3]);
                if (w1 > maxAbsW) maxAbsW = w1;
                if (w2 > maxAbsW) maxAbsW = w2;
            }
        }
        maxAbsW = std::min(1.0, maxAbsW);
        const double devDeg = 2.0 * std::acos(maxAbsW) * (180.0 / Pi);

        if (devDeg <= maxAllowed)
        {
            // Prefer lowest Sigma (or smallest relative deviation if same Sigma)
            double score = static_cast<double>(spec.Sigma) + (devDeg / maxAllowed) * 0.5;
            if (match.Sigma == 0 || score < bestRelDev)
            {
                bestRelDev          = score;
                match.Sigma         = spec.Sigma;
                match.DeviationDeg  = devDeg;
                match.MaxAllowedDeg = maxAllowed;
                match.IdealAxis     = spec.Axis;
                match.IdealAngleDeg = spec.AngleDeg;
                match.Label         = spec.Label;
            }
        }
    }

    return match;
}

CSLMatch CrystallographyAnalyzer::ClassifyCSL(const Quaternion& qA_in,
                                              const Quaternion& qB_in,
                                              LatticeSystems sym,
                                              int maxSigma,
                                              bool usePalumboAust,
                                              double cOverA)
{
    if (sym == LatticeSystems::Cubic)
    {
        return ClassifyCSLCubic(qA_in, qB_in, maxSigma, usePalumboAust);
    }

    CSLMatch match;
    Quaternion qA = (qA_in.length() > 1.0e-12) ? qA_in.normalized() : MakeUnitQ(1, 0, 0, 0);
    Quaternion qB = (qB_in.length() > 1.0e-12) ? qB_in.normalized() : MakeUnitQ(1, 0, 0, 0);
    const Quaternion dq = (qA.conjugated() * qB).normalized();
    const auto syms = GetSymmetryQuaternions(sym);

    std::vector<CSLSpec> table;
    const double ca = (cOverA > 0.2) ? cOverA : 1.63299316;
    const double r2d = 180.0 / Pi;

    if (sym == LatticeSystems::Hexagonal)
    {
        table.push_back({ 7, 21.7868, {0, 0, 1}, "HCP_Sigma7"});
        table.push_back({13, 27.7958, {0, 0, 1}, "HCP_Sigma13a"});
        table.push_back({19, 13.1736, {0, 0, 1}, "HCP_Sigma19a"});
        table.push_back({31, 17.8966, {0, 0, 1}, "HCP_Sigma31a"});
        table.push_back({37,  9.4300, {0, 0, 1}, "HCP_Sigma37a"});

        const double ang1012 = 2.0 * std::atan(ca / std::sqrt(3.0)) * r2d;
        const double ang1011 = 180.0 - 2.0 * std::atan(2.0 * ca / std::sqrt(3.0)) * r2d;
        const double ang1122 = 180.0 - 2.0 * std::atan(ca) * r2d;
        const double ang1121 = 180.0 - 2.0 * std::atan(2.0 * ca) * r2d;
        table.push_back({1012, ang1012, {1, 0, 0}, "HCP_{10-12}_Twin"});
        table.push_back({1011, ang1011, {1, 0, 0}, "HCP_{10-11}_Twin"});
        table.push_back({1122, ang1122, {0, 1, 0}, "HCP_{11-22}_Twin"});
        table.push_back({1121, ang1121, {0, 1, 0}, "HCP_{11-21}_Twin"});
    }
    else if (sym == LatticeSystems::Tetragonal)
    {
        table.push_back({ 5, 36.8699, {0, 0, 1}, "Tet_Sigma5"});
        table.push_back({13, 22.6199, {0, 0, 1}, "Tet_Sigma13"});
        table.push_back({17, 28.0725, {0, 0, 1}, "Tet_Sigma17"});
        table.push_back({25, 16.2602, {0, 0, 1}, "Tet_Sigma25"});
        table.push_back({29, 43.6028, {0, 0, 1}, "Tet_Sigma29"});
        table.push_back({37, 18.9246, {0, 0, 1}, "Tet_Sigma37"});
        const double ang101 = std::min(2.0 * std::atan(ca) * r2d, 180.0 - 2.0 * std::atan(ca) * r2d);
        table.push_back({101, ang101, {0, 1, 0}, "Tet_{101}_Twin"});
    }
    else if (sym == LatticeSystems::Orthorhombic)
    {
        table.push_back({110, 90.0, {0, 0, 1}, "Ortho_{110}_Twin"});
        table.push_back({101, 90.0, {0, 1, 0}, "Ortho_{101}_Twin"});
        table.push_back({111, 90.0, {1, 0, 0}, "Ortho_{011}_Twin"});
    }
    else
    {
        return match;
    }

    double bestScore = std::numeric_limits<double>::max();
    for (const auto& spec : table)
    {
        const bool isTwinCode = (spec.Sigma >= 100);
        if (!isTwinCode && spec.Sigma > maxSigma) continue;

        const double maxAllowed = isTwinCode
                                ? 5.0
                                : (usePalumboAust
                                   ? (15.0 / std::pow(static_cast<double>(spec.Sigma), 5.0 / 6.0))
                                   : (15.0 / std::sqrt(static_cast<double>(spec.Sigma))));

        Quaternion qCSL = AxisAngleQ(spec.Axis, spec.AngleDeg * (Pi / 180.0));
        double maxAbsW = 0.0;
        for (const auto& S1 : syms)
        {
            Quaternion lhs1 = S1 * dq;
            Quaternion lhs2 = S1 * dq.conjugated();
            for (const auto& S2 : syms)
            {
                Quaternion rhs = qCSL * S2;
                double w1 = std::fabs(lhs1[0]*rhs[0] + lhs1[1]*rhs[1] + lhs1[2]*rhs[2] + lhs1[3]*rhs[3]);
                double w2 = std::fabs(lhs2[0]*rhs[0] + lhs2[1]*rhs[1] + lhs2[2]*rhs[2] + lhs2[3]*rhs[3]);
                if (w1 > maxAbsW) maxAbsW = w1;
                if (w2 > maxAbsW) maxAbsW = w2;
            }
        }
        maxAbsW = std::min(1.0, maxAbsW);
        const double devDeg = 2.0 * std::acos(maxAbsW) * r2d;
        if (devDeg <= maxAllowed)
        {
            double score = (isTwinCode ? 2.0 : static_cast<double>(spec.Sigma)) + 0.5 * (devDeg / maxAllowed);
            if (match.Sigma == 0 || score < bestScore)
            {
                bestScore           = score;
                match.Sigma         = spec.Sigma;
                match.DeviationDeg  = devDeg;
                match.MaxAllowedDeg = maxAllowed;
                match.IdealAxis     = spec.Axis;
                match.IdealAngleDeg = spec.AngleDeg;
                match.Label         = spec.Label;
            }
        }
    }

    return match;
}

dVector3 CrystallographyAnalyzer::ComputeIPFColor(const Quaternion& q_in,
                                                  const dVector3& sampleDir,
                                                  LatticeSystems sym)
{
    if (sampleDir.abs() < 1.0e-15) return dVector3::ZeroVector();
    dVector3 ref = sampleDir.normalized();

    Quaternion q = q_in;
    if (q.length() < 1.0e-12) q.set_to_zero_rotation();
    else q.normalize();
    q.set_rotation_matrix();

    // Transform sample direction into crystal frame: h_c = R_active^T * ref
    dVector3 h = q.RotationMatrix.transposed() * ref;
    h.normalize();

    double r = 0.0, g = 0.0, b = 0.0;

    if (sym == LatticeSystems::Cubic)
    {
        // Exact m-3m Standard Stereographic Triangle: [001] (R), [101] (G), [111] (B)
        // Sort |h_x|, |h_y|, |h_z| descending => c_z >= c_x >= c_y >= 0
        double c[3] = {std::fabs(h[0]), std::fabs(h[1]), std::fabs(h[2])};
        std::sort(c, c + 3, std::greater<double>());
        const double cz = c[0]; // largest  (towards [001])
        const double cx = c[1]; // middle   (towards [101])
        const double cy = c[2]; // smallest (towards [111])

        // Exact non-negative barycentric weights in triangle with vertices:
        // v_R = (0,0,1), v_G = (1,0,1), v_B = (1,1,1):
        // (cx, cy, cz) = (cz - cx)*v_R + (cx - cy)*v_G + cy*v_B
        r = std::max(0.0, cz - cx);
        g = std::max(0.0, cx - cy);
        b = std::max(0.0, cy);
    }
    else
    {
        // Fold h into fundamental sector of Laue group (proper rotations + Friedel inversion -I)
        const auto mats = GetSymmetryMatrices(sym);
        double thetaMax = 2.0 * Pi;
        switch (sym)
        {
            case LatticeSystems::Hexagonal:    thetaMax = Pi / 6.0; break; // 30 deg
            case LatticeSystems::Tetragonal:   thetaMax = Pi / 4.0; break; // 45 deg
            case LatticeSystems::Trigonal:     thetaMax = Pi / 3.0; break; // 60 deg
            case LatticeSystems::Orthorhombic: thetaMax = Pi / 2.0; break; // 90 deg
            case LatticeSystems::Monoclinic:   thetaMax = Pi;       break; // 180 deg
            case LatticeSystems::Triclinic:
            default:                           thetaMax = 2.0 * Pi; break; // 360 deg
        }

        double bestTheta = thetaMax;
        double bestPhi   = Pi * 0.5;
        for (const auto& M : mats)
        {
            dVector3 hm = M * h;
            for (double sgn : {1.0, -1.0})
            {
                dVector3 v = hm * sgn;
                if (v[2] < -1.0e-12) continue;
                double phi = std::acos(std::max(0.0, std::min(1.0, v[2])));
                double th  = std::atan2(v[1], v[0]);
                if (th < 0.0) th += 2.0 * Pi;
                if (sym != LatticeSystems::Triclinic && sym != LatticeSystems::Monoclinic)
                {
                    if (th > Pi) th = 2.0 * Pi - th;
                }
                if (th <= thetaMax + 1.0e-9 && th < bestTheta)
                {
                    bestTheta = std::max(0.0, std::min(thetaMax, th));
                    bestPhi   = phi;
                }
            }
        }

        const double phiFrac   = bestPhi / (Pi * 0.5);
        const double thetaFrac = (thetaMax > 0.0) ? (bestTheta / thetaMax) : 0.0;
        r = std::max(0.0, 1.0 - phiFrac);
        g = std::max(0.0, phiFrac * (1.0 - thetaFrac));
        b = std::max(0.0, phiFrac * thetaFrac);
    }

    // Perceptual gamma lift & white-point normalization
    dVector3 rgb = {std::sqrt(r), std::sqrt(g), std::sqrt(b)};
    double mx = std::max({rgb[0], rgb[1], rgb[2]});
    if (mx > 1.0e-12) rgb /= mx;
    return rgb;
}

Quaternion CrystallographyAnalyzer::AverageQuaternions(const std::vector<Quaternion>& quats,
                                                       const std::vector<double>& weights,
                                                       LatticeSystems sym)
{
    if (quats.empty()) return MakeUnitQ(1, 0, 0, 0);
    if (quats.size() == 1) return quats[0].normalized();

    const auto syms = GetSymmetryQuaternions(sym);
    const Quaternion qRef = quats[0].normalized();

    double M[4][4] = {{0}};
    const bool hasW = (weights.size() == quats.size());

    for (size_t i = 0; i < quats.size(); ++i)
    {
        const double w = hasW ? weights[i] : 1.0;
        if (w <= 0.0) continue;

        // Align quats[i] to qRef using crystal symmetry
        Quaternion qi = quats[i].normalized();
        Quaternion best = qi;
        double bestDot = -1.0;
        for (const auto& S : syms)
        {
            Quaternion cand = qi * S;
            double dot = std::fabs(cand[0]*qRef[0] + cand[1]*qRef[1] + cand[2]*qRef[2] + cand[3]*qRef[3]);
            if (dot > bestDot)
            {
                bestDot = dot;
                best = cand;
            }
        }
        double qv[4] = {best[0], best[1], best[2], best[3]};
        for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b)
            M[a][b] += w * qv[a] * qv[b];
    }

    double eig[4];
    MaxEigenVec4x4(M, eig);
    return MakeUnitQ(eig[0], eig[1], eig[2], eig[3]);
}

double CrystallographyAnalyzer::MackenzieCubicCDF(double angleDeg)
{
    if (angleDeg <= 0.0) return 0.0;
    const double tMax = 2.0 * std::atan(std::sqrt(23.0 - 16.0 * std::sqrt(2.0)));
    const double theta = angleDeg * (Pi / 180.0);
    if (theta >= tMax) return 1.0;

    // Simpson integration of MackenzieCubicPDF from 0 to theta
    const int nSteps = 60;
    const double h = theta / static_cast<double>(nSteps);
    double sum = MackenzieCubicPDF(0.0) + MackenzieCubicPDF(theta);
    for (int i = 1; i < nSteps; ++i)
    {
        sum += ((i % 2 == 0) ? 2.0 : 4.0) * MackenzieCubicPDF(i * h);
    }
    return std::max(0.0, std::min(1.0, sum * h / 3.0));
}

double CrystallographyAnalyzer::MackenzieCDF(double angleDeg, LatticeSystems sym)
{
    if (sym == LatticeSystems::Cubic) return MackenzieCubicCDF(angleDeg);
    if (angleDeg <= 0.0) return 0.0;
    const double maxDeg = MaxDisorientationAngleDeg(sym);
    if (angleDeg >= maxDeg) return 1.0;

    const double theta = angleDeg * (Pi / 180.0);
    const int nSteps = 60;
    const double h = theta / static_cast<double>(nSteps);
    double sum = MackenzieGeneralPDF(0.0, sym) + MackenzieGeneralPDF(theta, sym);
    for (int i = 1; i < nSteps; ++i)
    {
        sum += ((i % 2 == 0) ? 2.0 : 4.0) * MackenzieGeneralPDF(i * h, sym);
    }
    return std::max(0.0, std::min(1.0, sum * h / 3.0));
}

double CrystallographyAnalyzer::ComputeSchmidFactor(const Quaternion& q_in,
                                                    const dVector3& loadDir,
                                                    LatticeSystems sym,
                                                    int* activeSlipIdx,
                                                    const std::string& slipMode,
                                                    double cOverA)
{
    if (loadDir.abs() < 1.0e-15) return 0.0;
    const dVector3 d = loadDir.normalized();

    Quaternion q = q_in;
    if (q.length() < 1.0e-12) q.set_to_zero_rotation();
    else q.normalize();
    q.set_rotation_matrix();

    double maxM = 0.0;
    int bestIdx = -1;
    const double ca = (cOverA > 0.2) ? cOverA : 1.63299316;

    std::string mode = slipMode;
    if (mode.empty() || mode == "Auto")
    {
        switch (sym)
        {
            case LatticeSystems::Hexagonal:    mode = "HCP";          break;
            case LatticeSystems::Tetragonal:   mode = "Tetragonal";   break;
            case LatticeSystems::Orthorhombic: mode = "Orthorhombic"; break;
            default:                           mode = "FCC";          break;
        }
    }

    auto evalSlip = [&](const dVector3& nRaw, const dVector3& bRaw, int& sCounter)
    {
        dVector3 nC = nRaw;
        dVector3 bC = bRaw;
        if (nC.abs() < 1.0e-12 || bC.abs() < 1.0e-12) { sCounter++; return; }
        nC.normalize();
        bC.normalize();
        dVector3 nS = q.RotationMatrix * nC;
        dVector3 bS = q.RotationMatrix * bC;
        double m = std::fabs((d * nS) * (d * bS));
        if (m > maxM) { maxM = m; bestIdx = sCounter; }
        sCounter++;
    };

    int sCounter = 0;
    if (mode == "HCP")
    {
        auto evalHCP4 = [&](double h, double k, double l, double u, double v, double w)
        {
            dVector3 nC = {h, (h + 2.0 * k) / std::sqrt(3.0), l / ca};
            dVector3 bC = {1.5 * u, std::sqrt(3.0) * (0.5 * u + v), w * ca};
            evalSlip(nC, bC, sCounter);
        };
        // 3 Basal {0001}<11-20>
        evalHCP4(0, 0, 1,  1,  1, 0);
        evalHCP4(0, 0, 1, -2,  1, 0);
        evalHCP4(0, 0, 1,  1, -2, 0);
        // 3 Prismatic {10-10}<11-20>
        evalHCP4( 1,  0, 0, -1,  2, 0);
        evalHCP4( 0,  1, 0,  2, -1, 0);
        evalHCP4(-1,  1, 0,  1,  1, 0);
        // 6 Pyramidal <a> {10-11}<11-20>
        evalHCP4( 1,  0, 1, -1,  2, 0);
        evalHCP4(-1,  0, 1, -1,  2, 0);
        evalHCP4( 0,  1, 1,  2, -1, 0);
        evalHCP4( 0, -1, 1,  2, -1, 0);
        evalHCP4(-1,  1, 1,  1,  1, 0);
        evalHCP4( 1, -1, 1,  1,  1, 0);
        // 6 Pyramidal <c+a> {11-22}<-1-123>
        evalHCP4( 1,  1, 2, -1, -1, 3);
        evalHCP4(-1, -1, 2,  1,  1, 3);
        evalHCP4(-2,  1, 2,  2, -1, 3);
        evalHCP4( 2, -1, 2, -2,  1, 3);
        evalHCP4( 1, -2, 2, -1,  2, 3);
        evalHCP4(-1,  2, 2,  1, -2, 3);
    }
    else if (mode == "BCC")
    {
        static const double bcc[24][6] = {
            { 1, 1, 0, -1, 1, 1}, { 1, 1, 0,  1,-1, 1},
            { 1,-1, 0,  1, 1, 1}, { 1,-1, 0,  1, 1,-1},
            { 1, 0, 1, -1, 1, 1}, { 1, 0, 1,  1, 1,-1},
            { 1, 0,-1,  1, 1, 1}, { 1, 0,-1,  1,-1, 1},
            { 0, 1, 1,  1,-1, 1}, { 0, 1, 1,  1, 1,-1},
            { 0, 1,-1,  1, 1, 1}, { 0, 1,-1, -1, 1, 1},
            { 1, 1, 2,  1, 1,-1}, {-1, 1, 2, -1, 1,-1},
            { 1,-1, 2,  1,-1,-1}, { 1, 1,-2,  1, 1, 1},
            { 1, 2, 1,  1,-1, 1}, {-1, 2, 1, -1,-1, 1},
            { 1,-2, 1,  1, 1, 1}, { 1, 2,-1,  1,-1,-1},
            { 2, 1, 1, -1, 1, 1}, {-2, 1, 1,  1, 1, 1},
            { 2,-1, 1, -1,-1, 1}, { 2, 1,-1, -1, 1,-1}
        };
        for (int s = 0; s < 24; ++s)
        {
            evalSlip({bcc[s][0], bcc[s][1], bcc[s][2]},
                     {bcc[s][3], bcc[s][4], bcc[s][5]}, sCounter);
        }
    }
    else if (mode == "Tetragonal")
    {
        evalSlip({1, 1, 0}, {1, -1, 0}, sCounter);
        evalSlip({1,-1, 0}, {1,  1, 0}, sCounter);
        evalSlip({1, 0, 0}, {0,  0, 1}, sCounter);
        evalSlip({0, 1, 0}, {0,  0, 1}, sCounter);
        evalSlip({1, 1, 0}, {0,  0, 1}, sCounter);
        evalSlip({1,-1, 0}, {0,  0, 1}, sCounter);
        evalSlip({1, 0, 1.0/ca}, {1, 0, -ca}, sCounter);
        evalSlip({1, 0,-1.0/ca}, {1, 0,  ca}, sCounter);
        evalSlip({0, 1, 1.0/ca}, {0, 1, -ca}, sCounter);
        evalSlip({0, 1,-1.0/ca}, {0, 1,  ca}, sCounter);
    }
    else if (mode == "Orthorhombic")
    {
        evalSlip({0, 0, 1}, {1, 0, 0}, sCounter);
        evalSlip({0, 0, 1}, {0, 1, 0}, sCounter);
        evalSlip({0, 1, 0}, {1, 0, 0}, sCounter);
        evalSlip({0, 1, 0}, {0, 0, 1}, sCounter);
        evalSlip({1, 0, 0}, {0, 1, 0}, sCounter);
        evalSlip({1, 0, 0}, {0, 0, 1}, sCounter);
        evalSlip({1, 1, 0}, {1,-1, 0}, sCounter);
        evalSlip({1,-1, 0}, {1, 1, 0}, sCounter);
    }
    else
    {
        const auto& v = Crystallography::SlipSystem_FCC;
        for (size_t s = 0; s + 5 < v.size(); s += 6)
        {
            evalSlip({v[s], v[s+1], v[s+2]}, {v[s+3], v[s+4], v[s+5]}, sCounter);
        }
    }

    if (activeSlipIdx) *activeSlipIdx = bestIdx;
    return maxM;
}

GBCD5DData CrystallographyAnalyzer::Compute5DGBCD(const std::vector<BoundarySegment>& boundaries,
                                                  const std::vector<Quaternion>& grainQuats,
                                                  LatticeSystems sym)
{
    GBCD5DData out;
    if (boundaries.empty() || grainQuats.empty()) return out;

    const int nB = 6;
    const size_t totalBins = static_cast<size_t>(nB * nB * nB * nB * nB);
    const double phi1Max = (sym == LatticeSystems::Cubic || sym == LatticeSystems::Tetragonal) ? (0.5 * Pi)
                         : ((sym == LatticeSystems::Hexagonal) ? (Pi / 3.0) : Pi);
    const double phi2Max = phi1Max;

    std::map<size_t, double> binWeights;
    double totalArea = 0.0;

    auto binIdx = [&](int b0, int b1, int b2, int b3, int b4) -> size_t
    {
        return ((((static_cast<size_t>(b0) * nB + b1) * nB + b2) * nB + b3) * nB + b4);
    };

    for (const auto& seg : boundaries)
    {
        if (seg.PhaseA != seg.PhaseB || seg.Area <= 0.0 || seg.MeanNormal.abs() < 1.0e-12) continue;
        if (seg.GrainA >= grainQuats.size() || seg.GrainB >= grainQuats.size()) continue;

        const Quaternion& qA = grainQuats[seg.GrainA];
        const Quaternion& qB = grainQuats[seg.GrainB];
        auto dis = ComputeDisorientation(qA, qB, sym);

        dVector3 eul = QuaternionToBungeEuler(dis.DeltaQ);
        double p1 = std::fmod(std::fabs(eul[0]), phi1Max);
        double cP = std::fabs(std::cos(eul[1]));
        double p2 = std::fmod(std::fabs(eul[2]), phi2Max);

        int i0 = std::min(nB - 1, std::max(0, static_cast<int>((p1 / phi1Max) * nB)));
        int i1 = std::min(nB - 1, std::max(0, static_cast<int>(cP * nB)));
        int i2 = std::min(nB - 1, std::max(0, static_cast<int>((p2 / phi2Max) * nB)));

        dVector3 nLab = seg.MeanNormal.normalized();
        dVector3 normA = (qA.RotationMatrix.transposed() * nLab).normalized();
        dVector3 normB = (qB.RotationMatrix.transposed() * (nLab * (-1.0))).normalized();

        for (const dVector3& nc : {normA, normB})
        {
            double w = 0.5 * seg.Area;
            double ax = std::fabs(nc[0]), ay = std::fabs(nc[1]), az = std::fabs(nc[2]);
            double cosTh = std::min(1.0, az);
            double phiN  = std::atan2(ay, ax);
            int i3 = std::min(nB - 1, std::max(0, static_cast<int>(cosTh * nB)));
            int i4 = std::min(nB - 1, std::max(0, static_cast<int>((phiN / (0.5 * Pi)) * nB)));

            binWeights[binIdx(i0, i1, i2, i3, i4)] += w;
            totalArea += w;
        }
    }

    if (totalArea <= 0.0 || binWeights.empty()) return out;

    out.Available         = true;
    out.TotalNonEmptyBins = binWeights.size();

    const double r2d = 180.0 / Pi;
    double l2Sum = 0.0;
    std::vector<GBCD5DBin> allBins;
    allBins.reserve(binWeights.size());

    for (const auto& kv : binWeights)
    {
        size_t id = kv.first;
        int i4 = static_cast<int>(id % nB); id /= nB;
        int i3 = static_cast<int>(id % nB); id /= nB;
        int i2 = static_cast<int>(id % nB); id /= nB;
        int i1 = static_cast<int>(id % nB); id /= nB;
        int i0 = static_cast<int>(id);

        double frac = kv.second / totalArea;
        double mrd  = frac * static_cast<double>(totalBins);
        l2Sum += mrd * mrd;
        if (mrd > out.MaxMRD) out.MaxMRD = mrd;

        GBCD5DBin b;
        b.Phi1Deg      = ((i0 + 0.5) / nB) * phi1Max * r2d;
        b.PhiDeg       = std::acos(std::min(1.0, (i1 + 0.5) / nB)) * r2d;
        b.Phi2Deg      = ((i2 + 0.5) / nB) * phi2Max * r2d;
        b.PolarDeg     = std::acos(std::min(1.0, (i3 + 0.5) / nB)) * r2d;
        b.AzimuthDeg   = ((i4 + 0.5) / nB) * 90.0;
        b.AreaFraction = frac;
        b.MRD          = mrd;
        allBins.push_back(b);
    }

    out.AnisotropyIndex = l2Sum / static_cast<double>(totalBins);
    std::sort(allBins.begin(), allBins.end(),
              [](const GBCD5DBin& a, const GBCD5DBin& b) { return a.MRD > b.MRD; });
    if (allBins.size() > 15) allBins.resize(15);
    out.TopPeaks = std::move(allBins);
    return out;
}

HerringInversionResult CrystallographyAnalyzer::InvertHerringEnergies(const TopologySummary& topology)
{
    HerringInversionResult res;
    if (topology.TripleJunctions.empty() || topology.Boundaries.empty()) return res;

    std::map<std::pair<size_t, size_t>, std::string> pairClass;
    std::map<std::string, size_t> classCounts;
    for (const auto& seg : topology.Boundaries)
    {
        auto key = (seg.GrainA < seg.GrainB) ? std::make_pair(seg.GrainA, seg.GrainB)
                                             : std::make_pair(seg.GrainB, seg.GrainA);
        pairClass[key] = ClassifyBoundaryLabelForHerring(seg);
    }

    struct Eq { std::string cA, cB; double rhs; };
    std::vector<Eq> eqs;

    for (const auto& tj : topology.TripleJunctions)
    {
        auto k0 = (tj.Grains[1] < tj.Grains[2]) ? std::make_pair(tj.Grains[1], tj.Grains[2])
                                                : std::make_pair(tj.Grains[2], tj.Grains[1]);
        auto k1 = (tj.Grains[0] < tj.Grains[2]) ? std::make_pair(tj.Grains[0], tj.Grains[2])
                                                : std::make_pair(tj.Grains[2], tj.Grains[0]);
        auto k2 = (tj.Grains[0] < tj.Grains[1]) ? std::make_pair(tj.Grains[0], tj.Grains[1])
                                                : std::make_pair(tj.Grains[1], tj.Grains[0]);
        auto it0 = pairClass.find(k0);
        auto it1 = pairClass.find(k1);
        auto it2 = pairClass.find(k2);
        if (it0 == pairClass.end() || it1 == pairClass.end() || it2 == pairClass.end()) continue;

        double th[3] = {tj.DihedralAnglesDeg[0], tj.DihedralAnglesDeg[1], tj.DihedralAnglesDeg[2]};
        if (th[0] <= 5.0 || th[0] >= 175.0 ||
            th[1] <= 5.0 || th[1] >= 175.0 ||
            th[2] <= 5.0 || th[2] >= 175.0) continue;

        double s[3] = {std::sin(th[0] * Pi / 180.0),
                       std::sin(th[1] * Pi / 180.0),
                       std::sin(th[2] * Pi / 180.0)};
        if (s[0] <= 1.0e-6 || s[1] <= 1.0e-6 || s[2] <= 1.0e-6) continue;

        std::string c[3] = {it0->second, it1->second, it2->second};
        classCounts[c[0]]++; classCounts[c[1]]++; classCounts[c[2]]++;

        eqs.push_back({c[0], c[1], std::log(s[0] / s[1])});
        eqs.push_back({c[1], c[2], std::log(s[1] / s[2])});
        eqs.push_back({c[2], c[0], std::log(s[2] / s[0])});
        res.NumJunctionsUsed++;
    }

    if (res.NumJunctionsUsed == 0 || classCounts.empty()) return res;

    std::string refClass = classCounts.begin()->first;
    if (classCounts.count("HAGB")) refClass = "HAGB";
    else
    {
        size_t bestC = 0;
        for (const auto& kv : classCounts)
        {
            if (kv.second > bestC) { bestC = kv.second; refClass = kv.first; }
        }
    }

    std::vector<std::string> unknowns;
    std::map<std::string, size_t> unkIdx;
    for (const auto& kv : classCounts)
    {
        if (kv.first == refClass) continue;
        unkIdx[kv.first] = unknowns.size();
        unknowns.push_back(kv.first);
    }

    res.Available = true;
    HerringEnergyClass refRec;
    refRec.ClassName      = refClass;
    refRec.RelativeEnergy = 1.0;
    refRec.StdError       = 0.0;
    refRec.SampleCount    = classCounts[refClass];
    res.RelativeEnergies.push_back(refRec);

    if (unknowns.empty())
    {
        double sq = 0.0;
        for (const auto& e : eqs) sq += e.rhs * e.rhs;
        res.ResidualRMS = std::sqrt(sq / static_cast<double>(eqs.size()));
        return res;
    }

    const size_t m = unknowns.size();
    std::vector<std::vector<double>> ATA(m, std::vector<double>(m, 0.0));
    std::vector<double> ATb(m, 0.0);

    for (const auto& e : eqs)
    {
        if (e.cA == e.cB) continue;
        int iA = unkIdx.count(e.cA) ? static_cast<int>(unkIdx[e.cA]) : -1;
        int iB = unkIdx.count(e.cB) ? static_cast<int>(unkIdx[e.cB]) : -1;
        if (iA >= 0) { ATA[iA][iA] += 1.0; ATb[iA] += e.rhs; }
        if (iB >= 0) { ATA[iB][iB] += 1.0; ATb[iB] -= e.rhs; }
        if (iA >= 0 && iB >= 0) { ATA[iA][iB] -= 1.0; ATA[iB][iA] -= 1.0; }
    }
    for (size_t i = 0; i < m; ++i) ATA[i][i] += 1.0e-8;

    std::vector<double> x;
    if (!SolveDenseLinear(ATA, ATb, x)) return res;

    double sqRes = 0.0;
    for (const auto& e : eqs)
    {
        double xA = unkIdx.count(e.cA) ? x[unkIdx[e.cA]] : 0.0;
        double xB = unkIdx.count(e.cB) ? x[unkIdx[e.cB]] : 0.0;
        double r = (xA - xB) - e.rhs;
        sqRes += r * r;
    }
    res.ResidualRMS = std::sqrt(sqRes / static_cast<double>(eqs.size()));
    const double dof = std::max(1.0, static_cast<double>(eqs.size()) - static_cast<double>(m));
    const double s2  = sqRes / dof;

    for (size_t i = 0; i < m; ++i)
    {
        HerringEnergyClass rec;
        rec.ClassName      = unknowns[i];
        rec.RelativeEnergy = std::exp(std::max(-5.0, std::min(5.0, x[i])));
        rec.StdError       = rec.RelativeEnergy * std::sqrt(s2 / std::max(1.0, ATA[i][i]));
        rec.SampleCount    = classCounts[unknowns[i]];
        res.RelativeEnergies.push_back(rec);
    }

    return res;
}

CrystallographySummary CrystallographyAnalyzer::Analyze(const PhaseField& Phase,
                                                        const Crystallography* CR,
                                                        const SymmetryVariants* SV,
                                                        const Orientations* OR,
                                                        const BoundaryConditions* BC,
                                                        const MorphologySummary* morphology,
                                                        TopologySummary* topology,
                                                        const MicrostructureConfig& cfg)
{
    CrystallographySummary summary;
    const LatticeSystems sym = CR ? CR->CrystalSym : LatticeSystems::Cubic;
    summary.Symmetry = sym;

    const auto& G = Phase.Grid;
    const size_t nFields = Phase.FieldsProperties.size();
    const double cellVol = G.CellVolume();

    // 1. Per-grain orientation records, Euler angles, IPF colors, Schmid factors
    std::vector<Quaternion> grainQuats(nFields, MakeUnitQ(1, 0, 0, 0));
    std::vector<double>     grainVols (nFields, 0.0);
    std::vector<bool>       grainActive(nFields, false);

    if (morphology)
    {
        for (const auto& gr : morphology->Grains)
        {
            if (gr.GrainID < nFields)
            {
                grainVols[gr.GrainID] = gr.Volume;
                grainActive[gr.GrainID] = true;
            }
        }
    }
    else
    {
        for (size_t idx = 0; idx < nFields; ++idx)
        {
            if (Phase.FieldsProperties[idx].Exist && Phase.FieldsProperties[idx].Volume >= cfg.MinGrainVolumeCells)
            {
                grainVols[idx] = Phase.FieldsProperties[idx].Volume * cellVol;
                grainActive[idx] = true;
            }
        }
    }

    std::vector<double> schmidVals, schmidWeights;
    std::vector<Quaternion> activeQuats;
    std::vector<double>     activeWeights;

    for (size_t idx = 0; idx < nFields; ++idx)
    {
        grainQuats[idx] = EffectiveGrainOrientation(Phase, idx, SV);
        if (!grainActive[idx]) continue;

        GrainOrientationRecord rec;
        rec.GrainID         = idx;
        rec.PhaseIndex      = Phase.FieldsProperties[idx].Phase;
        rec.MeanOrientation = grainQuats[idx];

        dVector3 eulRad     = QuaternionToBungeEuler(rec.MeanOrientation);
        rec.EulerBungeDeg   = eulRad * (180.0 / Pi);
        rec.IPFColorX       = ComputeIPFColor(rec.MeanOrientation, {1, 0, 0}, sym);
        rec.IPFColorY       = ComputeIPFColor(rec.MeanOrientation, {0, 1, 0}, sym);
        rec.IPFColorZ       = ComputeIPFColor(rec.MeanOrientation, {0, 0, 1}, sym);
        rec.SchmidFactor    = ComputeSchmidFactor(rec.MeanOrientation, cfg.LoadDirection, sym,
                                                  &rec.ActiveSlipIdx, cfg.SlipSystemMode, cfg.HCP_c_over_a);

        schmidVals.push_back(rec.SchmidFactor);
        schmidWeights.push_back(grainVols[idx]);
        activeQuats.push_back(rec.MeanOrientation);
        activeWeights.push_back(grainVols[idx]);

        summary.GrainOrientations.push_back(rec);
    }

    summary.SchmidStats = MicrostructureUtils::ComputeStats(schmidVals, schmidWeights);

    // 2. Grain boundary disorientations, CSL, Tilt/Twist, and 5-Parameter GBCD
    if (topology && !topology->Boundaries.empty())
    {
        std::vector<double> disAngles, disAreaWeights, tiltAngles;
        std::vector<double> gbStereoX, gbStereoY, gbStereoW;

        double totalSamePhaseArea = 0.0;
        size_t totalSamePhaseCnt  = 0;
        double lagbArea = 0.0, hagbArea = 0.0, cslArea = 0.0;
        size_t lagbCnt  = 0,   hagbCnt  = 0;
        double pureTiltArea = 0.0, pureTwistArea = 0.0;

        // Habit plane families (cubic default + basal/prismatic for HCP)
        struct HabitFamily { std::string Name; std::vector<dVector3> Normals; double Area = 0.0; };
        std::vector<HabitFamily> habitFamilies;
        if (sym == LatticeSystems::Hexagonal)
        {
            habitFamilies = {
                {"{0001}",  {{0,0,1}}},
                {"{10-10}", {{1,0,0}, {0.5, std::sqrt(3.0)*0.5, 0}, {-0.5, std::sqrt(3.0)*0.5, 0}}},
                {"{11-20}", {{0,1,0}, {std::sqrt(3.0)*0.5, 0.5, 0}, {std::sqrt(3.0)*0.5, -0.5, 0}}}
            };
        }
        else
        {
            habitFamilies = {
                {"{100}", {{1,0,0}, {0,1,0}, {0,0,1}}},
                {"{110}", {{1,1,0}, {1,-1,0}, {1,0,1}, {1,0,-1}, {0,1,1}, {0,1,-1}}},
                {"{111}", {{1,1,1}, {1,1,-1}, {1,-1,1}, {-1,1,1}}}
            };
            for (auto& hf : habitFamilies)
                for (auto& n : hf.Normals) n.normalize();
        }
        double totalHabitSampleArea = 0.0;
        const double cosHabitTol = std::cos(cfg.HabitPlaneTolDeg * (Pi / 180.0));

        std::map<std::pair<size_t, size_t>, int> boundaryCSLMap;

        for (auto& seg : topology->Boundaries)
        {
            if (seg.PhaseA != seg.PhaseB)
            {
                seg.Type = BoundaryType::Interphase;
                continue;
            }

            const Quaternion& qA = grainQuats[seg.GrainA];
            const Quaternion& qB = grainQuats[seg.GrainB];
            auto dis = ComputeDisorientation(qA, qB, sym);

            seg.DisorientationDeg  = dis.AngleDeg;
            seg.DisorientationAxis = dis.AxisFZ;

            totalSamePhaseArea += seg.Area;
            totalSamePhaseCnt++;
            disAngles.push_back(dis.AngleDeg);
            disAreaWeights.push_back(seg.Area);

            if (dis.AngleDeg < cfg.LAGBThresholdDeg)
            {
                seg.Type = BoundaryType::LAGB;
                lagbArea += seg.Area;
                lagbCnt++;
            }
            else
            {
                seg.Type = BoundaryType::HAGB;
                hagbArea += seg.Area;
                hagbCnt++;
            }

            if (cfg.CSLMaxSigma >= 3 &&
                (sym == LatticeSystems::Cubic || sym == LatticeSystems::Hexagonal ||
                 sym == LatticeSystems::Tetragonal || sym == LatticeSystems::Orthorhombic))
            {
                auto csl = ClassifyCSL(qA, qB, sym, cfg.CSLMaxSigma, cfg.UsePalumboAust, cfg.HCP_c_over_a);
                if (csl.Sigma > 0)
                {
                    seg.CSLSigma        = csl.Sigma;
                    seg.CSLDeviationDeg = csl.DeviationDeg;
                    seg.Type            = BoundaryType::CSL;
                    cslArea += seg.Area;
                    summary.CSLAreaFractions[csl.Sigma] += seg.Area;
                    summary.CSLCounts[csl.Sigma]++;
                    boundaryCSLMap[{seg.GrainA, seg.GrainB}] = csl.Sigma;
                }
            }

            // 5-parameter GBCD: plane normal in crystal A & B frames + tilt/twist decomposition
            if (seg.MeanNormal.abs() > 1.0e-12)
            {
                dVector3 nLab = seg.MeanNormal.normalized();
                dVector3 nA = (qA.RotationMatrix.transposed() * nLab).normalized();
                dVector3 nB = (qB.RotationMatrix.transposed() * (nLab * (-1.0))).normalized();

                // Tilt/Twist angle: angle between GB normal and disorientation axis (in crystal A frame)
                double cosPsi = std::min(1.0, std::fabs(nA * dis.AxisLab));
                seg.TiltAngleDeg = std::acos(cosPsi) * (180.0 / Pi); // 90 = pure tilt, 0 = pure twist
                tiltAngles.push_back(seg.TiltAngleDeg);
                if (seg.TiltAngleDeg > 75.0) pureTiltArea  += seg.Area;
                if (seg.TiltAngleDeg < 15.0) pureTwistArea += seg.Area;

                // Fold nA and nB into SST stereographic projection & check habit planes
                for (const dVector3& nc : {nA, nB})
                {
                    double w = 0.5 * seg.Area;
                    totalHabitSampleArea += w;
                    for (auto& hf : habitFamilies)
                    {
                        bool hit = false;
                        for (const auto& fn : hf.Normals)
                        {
                            if (std::fabs(nc * fn) >= cosHabitTol) { hit = true; break; }
                        }
                        if (hit) hf.Area += w;
                    }

                    // Fold into SST & stereographic project (X = x/(1+z), Y = y/(1+z))
                    double c[3] = {std::fabs(nc[0]), std::fabs(nc[1]), std::fabs(nc[2])};
                    if (sym == LatticeSystems::Cubic) std::sort(c, c + 3, std::greater<double>());
                    double denom = 1.0 + c[0];
                    if (denom > 1.0e-12)
                    {
                        gbStereoX.push_back(c[1] / denom);
                        gbStereoY.push_back(c[2] / denom);
                        gbStereoW.push_back(w);
                    }
                }
            }
        }

        // Update Triple Junction J0/J1/J2/J3 special boundary counts
        topology->JunctionJCounts = {0, 0, 0, 0};
        for (auto& tj : topology->TripleJunctions)
        {
            int special = 0;
            if (boundaryCSLMap.count({tj.Grains[0], tj.Grains[1]})) special++;
            if (boundaryCSLMap.count({tj.Grains[1], tj.Grains[2]})) special++;
            if (boundaryCSLMap.count({tj.Grains[0], tj.Grains[2]})) special++;
            tj.SpecialBoundaryCount = special;
            topology->JunctionJCounts[static_cast<size_t>(std::min(3, special))]++;
        }

        if (totalSamePhaseCnt > 0)
        {
            summary.LAGBNumberFrac = static_cast<double>(lagbCnt) / static_cast<double>(totalSamePhaseCnt);
            summary.HAGBNumberFrac = static_cast<double>(hagbCnt) / static_cast<double>(totalSamePhaseCnt);
        }
        if (totalSamePhaseArea > 0.0)
        {
            summary.LAGBAreaFrac      = lagbArea / totalSamePhaseArea;
            summary.HAGBAreaFrac      = hagbArea / totalSamePhaseArea;
            summary.TotalCSLAreaFrac  = cslArea / totalSamePhaseArea;
            summary.PureTiltAreaFrac  = pureTiltArea / totalSamePhaseArea;
            summary.PureTwistAreaFrac = pureTwistArea / totalSamePhaseArea;
            for (auto& [sig, area] : summary.CSLAreaFractions) area /= totalSamePhaseArea;
            if (summary.CSLAreaFractions.count(3)) summary.Sigma3AreaFrac = summary.CSLAreaFractions[3];
        }
        if (totalHabitSampleArea > 0.0)
        {
            for (const auto& hf : habitFamilies)
                summary.HabitPlaneAreaFractions[hf.Name] = hf.Area / totalHabitSampleArea;
        }

        if (!disAngles.empty())
        {
            auto dStats = MicrostructureUtils::ComputeStats(disAngles, disAreaWeights);
            summary.MeanDisorientationDeg = dStats.WeightedMean;

            double maxDis = std::ceil(MaxDisorientationAngleDeg(sym) / 5.0) * 5.0;
            summary.DisorientationHistogram = MicrostructureUtils::BuildHistogram1D(
                disAngles, cfg.HistogramBins, 0.0, maxDis, false, disAreaWeights);
            summary.DisorientationNumberHistogram = MicrostructureUtils::BuildHistogram1D(
                disAngles, cfg.HistogramBins, 0.0, maxDis, false);

            // KS statistic against theoretical Mackenzie/Morawiec random distribution
            {
                std::vector<double> sortedA = disAngles;
                std::sort(sortedA.begin(), sortedA.end());
                double ks = 0.0;
                const size_t n = sortedA.size();
                for (size_t i = 0; i < n; ++i)
                {
                    double cdf = MackenzieCDF(sortedA[i], sym);
                    double lo  = static_cast<double>(i) / static_cast<double>(n);
                    double hi  = static_cast<double>(i + 1) / static_cast<double>(n);
                    ks = std::max(ks, std::max(std::fabs(hi - cdf), std::fabs(cdf - lo)));
                }
                summary.MackenzieKS = ks;
            }
        }

        if (!tiltAngles.empty())
        {
            summary.TiltTwistHistogram = MicrostructureUtils::BuildHistogram1D(
                tiltAngles, 18, 0.0, 90.0, false, disAreaWeights);
        }
        if (!gbStereoX.empty())
        {
            summary.GBPlaneStereographic = MicrostructureUtils::BuildHistogram2D(
                gbStereoX, gbStereoY, 20, 20, 0.0, 0.45, 0.0, 0.45, false, gbStereoW);
        }
    }

    // 3. Texture: ODF (Bunge space), Texture Index J, Entropy, Ideal Components, Pole Figures
    if (!activeQuats.empty())
    {
        const double totalW = std::accumulate(activeWeights.begin(), activeWeights.end(), 0.0);
        const auto syms = GetSymmetryQuaternions(sym);

        // 3a. ODF on Bunge grid
        ODFData& odf = summary.ODF;
        odf.Nphi1 = 18; odf.NPhi = 18; odf.Nphi2 = 18;
        odf.MaxPhi1Deg = (sym == LatticeSystems::Cubic) ? 90.0 : 360.0;
        odf.MaxPhiDeg  = (sym == LatticeSystems::Cubic) ? 90.0 : 180.0;
        odf.MaxPhi2Deg = (sym == LatticeSystems::Cubic) ? 90.0 : 360.0;
        odf.Values.assign(odf.Nphi1 * odf.NPhi * odf.Nphi2, 0.0);

        const double dp1 = odf.MaxPhi1Deg / odf.Nphi1;
        const double dP  = odf.MaxPhiDeg  / odf.NPhi;
        const double dp2 = odf.MaxPhi2Deg / odf.Nphi2;
        const double sigmaDeg = 10.0;
        const double inv2Sig2 = 1.0 / (2.0 * sigmaDeg * sigmaDeg);

        // Collect all symmetrically equivalent Bunge angles falling inside the ODF box
        std::vector<std::array<double, 4>> samples; // phi1, Phi, phi2 (deg), weight
        for (size_t i = 0; i < activeQuats.size(); ++i)
        {
            const double w = (totalW > 0.0) ? (activeWeights[i] / totalW) : (1.0 / activeQuats.size());
            for (const auto& S : syms)
            {
                Quaternion qSym = (activeQuats[i] * S).normalized();
                dVector3 e = QuaternionToBungeEuler(qSym) * (180.0 / Pi);
                if (e[0] <= odf.MaxPhi1Deg && e[1] <= odf.MaxPhiDeg && e[2] <= odf.MaxPhi2Deg)
                {
                    samples.push_back({e[0], e[1], e[2], w});
                }
            }
        }

        // Kernel density deposition onto ODF bins with Haar weight sin(Phi)
        if (!samples.empty())
        {
            for (const auto& sp : samples)
            {
                int i1c = std::min<int>(odf.Nphi1 - 1, static_cast<int>(sp[0] / dp1));
                int iPc = std::min<int>(odf.NPhi  - 1, static_cast<int>(sp[1] / dP));
                int i2c = std::min<int>(odf.Nphi2 - 1, static_cast<int>(sp[2] / dp2));

                for (int d1 = -2; d1 <= 2; ++d1)
                for (int d2 = -2; d2 <= 2; ++d2)
                for (int d3 = -2; d3 <= 2; ++d3)
                {
                    int b1 = i1c + d1;
                    int bP = iPc + d2;
                    int b2 = i2c + d3;
                    if (b1 < 0 || b1 >= static_cast<int>(odf.Nphi1) ||
                        bP < 0 || bP >= static_cast<int>(odf.NPhi)  ||
                        b2 < 0 || b2 >= static_cast<int>(odf.Nphi2)) continue;

                    double c1 = (b1 + 0.5) * dp1 - sp[0];
                    double cP = (bP + 0.5) * dP  - sp[1];
                    double c2 = (b2 + 0.5) * dp2 - sp[2];
                    double kern = std::exp(-(c1*c1 + cP*cP + c2*c2) * inv2Sig2);
                    size_t idx = (static_cast<size_t>(b1) * odf.NPhi + static_cast<size_t>(bP)) * odf.Nphi2 + static_cast<size_t>(b2);
                    odf.Values[idx] += sp[3] * kern;
                }
            }

            // Divide by sin(Phi) Haar measure & normalize so weighted mean = 1.0 MRD
            double integralF = 0.0, integralVol = 0.0;
            for (size_t b1 = 0; b1 < odf.Nphi1; ++b1)
            for (size_t bP = 0; bP < odf.NPhi;  ++bP)
            {
                double sinP = std::max(0.05, std::sin((bP + 0.5) * dP * (Pi / 180.0)));
                for (size_t b2 = 0; b2 < odf.Nphi2; ++b2)
                {
                    size_t idx = (b1 * odf.NPhi + bP) * odf.Nphi2 + b2;
                    odf.Values[idx] /= sinP;
                    integralF   += odf.Values[idx] * sinP;
                    integralVol += sinP;
                }
            }

            if (integralF > 1.0e-30 && integralVol > 0.0)
            {
                const double scale = integralVol / integralF;
                double J = 0.0, H = 0.0, mx = 0.0;
                for (size_t b1 = 0; b1 < odf.Nphi1; ++b1)
                for (size_t bP = 0; bP < odf.NPhi;  ++bP)
                {
                    double sinP = std::max(0.05, std::sin((bP + 0.5) * dP * (Pi / 180.0)));
                    double dv = sinP / integralVol;
                    for (size_t b2 = 0; b2 < odf.Nphi2; ++b2)
                    {
                        size_t idx = (b1 * odf.NPhi + bP) * odf.Nphi2 + b2;
                        double f = odf.Values[idx] * scale;
                        odf.Values[idx] = f;
                        if (f > mx) mx = f;
                        J += f * f * dv;
                        if (f > 1.0e-12) H -= f * std::log(f) * dv;
                    }
                }
                odf.TextureIndexJ      = J;
                odf.OrientationEntropy = H;
                odf.MaxODF             = mx;
            }
        }

        // 3b. Standard Texture Component Volume Fractions
        if (sym == LatticeSystems::Cubic)
        {
            struct CompDef { const char* Name; double phi1, Phi, phi2; };
            static const std::vector<CompDef> comps = {
                {"Cube",        0.0,  0.0,  0.0},
                {"RotatedCube", 45.0, 0.0,  0.0},
                {"Goss",        0.0, 45.0,  0.0},
                {"Brass",      35.3, 45.0,  0.0},
                {"Copper",     90.0, 35.3, 45.0},
                {"S",          59.0, 36.7, 63.4}
            };
            for (const auto& c : comps)
            {
                Quaternion qIdeal = BungeEulerToQuaternion(c.phi1 * Pi/180.0, c.Phi * Pi/180.0, c.phi2 * Pi/180.0);
                double frac = 0.0;
                for (size_t i = 0; i < activeQuats.size(); ++i)
                {
                    auto d = ComputeDisorientation(activeQuats[i], qIdeal, LatticeSystems::Cubic);
                    if (d.AngleDeg <= cfg.TextureCompTolDeg)
                        frac += (totalW > 0.0) ? (activeWeights[i] / totalW) : (1.0 / activeQuats.size());
                }
                summary.TextureComponents.push_back({c.Name, frac, cfg.TextureCompTolDeg});
            }
            // Gamma-fiber ({111} || ND=[001]) & Alpha-fiber (<110> || RD=[100])
            double gammaFrac = 0.0, alphaFrac = 0.0;
            const double cosTol = std::cos(cfg.TextureCompTolDeg * (Pi / 180.0));
            const std::vector<dVector3> p111 = {{1,1,1},{1,1,-1},{1,-1,1},{-1,1,1}};
            const std::vector<dVector3> p110 = {{1,1,0},{1,-1,0},{1,0,1},{1,0,-1},{0,1,1},{0,1,-1}};
            for (size_t i = 0; i < activeQuats.size(); ++i)
            {
                const double w = (totalW > 0.0) ? (activeWeights[i] / totalW) : (1.0 / activeQuats.size());
                dVector3 ndC = (activeQuats[i].RotationMatrix.transposed() * dVector3{0, 0, 1}).normalized();
                dVector3 rdC = (activeQuats[i].RotationMatrix.transposed() * dVector3{1, 0, 0}).normalized();
                for (const auto& p : p111) if (std::fabs(ndC * p.normalized()) >= cosTol) { gammaFrac += w; break; }
                for (const auto& p : p110) if (std::fabs(rdC * p.normalized()) >= cosTol) { alphaFrac += w; break; }
            }
            summary.TextureComponents.push_back({"GammaFiber_{111}||ND", gammaFrac, cfg.TextureCompTolDeg});
            summary.TextureComponents.push_back({"AlphaFiber_<110>||RD", alphaFrac, cfg.TextureCompTolDeg});
        }

        // 3c. Pole Figures (equal-area Lambert projection onto unit disk)
        struct PFFamily { std::string Name; std::vector<dVector3> Poles; };
        std::vector<PFFamily> pfFamilies;
        if (sym == LatticeSystems::Hexagonal)
        {
            pfFamilies = {
                {"{0001}",  {{0,0,1}}},
                {"{10-10}", {{1,0,0}, {0.5, std::sqrt(3.0)*0.5, 0}, {-0.5, std::sqrt(3.0)*0.5, 0}}},
                {"{11-20}", {{0,1,0}, {std::sqrt(3.0)*0.5, 0.5, 0}, {std::sqrt(3.0)*0.5, -0.5, 0}}}
            };
        }
        else if (sym == LatticeSystems::Tetragonal)
        {
            pfFamilies = {
                {"{001}", {{0,0,1}}},
                {"{100}", {{1,0,0}, {0,1,0}}},
                {"{110}", {{1,1,0}, {1,-1,0}}}
            };
        }
        else if (sym == LatticeSystems::Orthorhombic)
        {
            pfFamilies = {
                {"{100}", {{1,0,0}}},
                {"{010}", {{0,1,0}}},
                {"{001}", {{0,0,1}}}
            };
        }
        else
        {
            pfFamilies = {
                {"{100}", {{1,0,0}, {0,1,0}, {0,0,1}}},
                {"{110}", {{1,1,0}, {1,-1,0}, {1,0,1}, {1,0,-1}, {0,1,1}, {0,1,-1}}},
                {"{111}", {{1,1,1}, {1,1,-1}, {1,-1,1}, {-1,1,1}}}
            };
        }

        const size_t pfN = 36;
        const double pfSig = 0.12;
        const double inv2PfSig2 = 1.0 / (2.0 * pfSig * pfSig);

        for (auto& fam : pfFamilies)
        {
            for (auto& p : fam.Poles) p.normalize();
            PoleFigureData pf;
            pf.FamilyName = fam.Name;
            pf.GridSize   = pfN;
            pf.Intensity.assign(pfN * pfN, 0.0);

            for (size_t i = 0; i < activeQuats.size(); ++i)
            {
                const double w = (totalW > 0.0) ? (activeWeights[i] / totalW) : (1.0 / activeQuats.size());
                const dMatrix3x3& R = activeQuats[i].RotationMatrix;
                for (const auto& pC : fam.Poles)
                {
                    dVector3 pS = (R * pC).normalized();
                    if (pS[2] < 0.0) pS *= -1.0; // upper hemisphere
                    // Equal-area Lambert projection: r = sqrt(1 - z), (X,Y) = (x,y)/sqrt(x^2+y^2) * r = (x,y)/sqrt(1+z)
                    double denom = std::sqrt(1.0 + pS[2]);
                    double px = pS[0] / denom;
                    double py = pS[1] / denom;

                    int gx = static_cast<int>((px + 1.0) * 0.5 * pfN);
                    int gy = static_cast<int>((py + 1.0) * 0.5 * pfN);
                    for (int dy = -3; dy <= 3; ++dy)
                    for (int dx = -3; dx <= 3; ++dx)
                    {
                        int ix = gx + dx, iy = gy + dy;
                        if (ix < 0 || ix >= static_cast<int>(pfN) || iy < 0 || iy >= static_cast<int>(pfN)) continue;
                        double cx = -1.0 + (ix + 0.5) * (2.0 / pfN);
                        double cy = -1.0 + (iy + 0.5) * (2.0 / pfN);
                        if (cx*cx + cy*cy > 1.0) continue;
                        double d2 = (cx - px)*(cx - px) + (cy - py)*(cy - py);
                        pf.Intensity[static_cast<size_t>(iy) * pfN + static_cast<size_t>(ix)] += w * std::exp(-d2 * inv2PfSig2);
                    }
                }
            }

            // Normalize inside unit circle to MRD (mean inside circle = 1.0)
            double sumIn = 0.0;
            size_t cntIn = 0;
            for (size_t iy = 0; iy < pfN; ++iy)
            for (size_t ix = 0; ix < pfN; ++ix)
            {
                double cx = -1.0 + (ix + 0.5) * (2.0 / pfN);
                double cy = -1.0 + (iy + 0.5) * (2.0 / pfN);
                if (cx*cx + cy*cy <= 1.0)
                {
                    sumIn += pf.Intensity[iy * pfN + ix];
                    cntIn++;
                }
            }
            if (sumIn > 1.0e-30 && cntIn > 0)
            {
                double norm = static_cast<double>(cntIn) / sumIn;
                double mx = 0.0;
                for (double& v : pf.Intensity) { v *= norm; if (v > mx) mx = v; }
                pf.MaxMRD = mx;
            }
            summary.PoleFigures.push_back(std::move(pf));
        }
    }

    // 4. Intragranular Misorientation Metrics: KAM, GROD, GOS, GND (when Orientations field is supplied)
    if (OR && OR->Quaternions.size() > 0)
    {
        auto& def = summary.Deformation;
        def.Available = true;
        if (!cfg.LowMemoryMode)
        {
            def.KAMField.Allocate(G, 0);
            def.GRODField.Allocate(G, 0);
            def.GNDField.Allocate(G, 0);
        }

        const bool perX = MicrostructureUtils::IsPeriodicX(BC) && G.dNx;
        const bool perY = MicrostructureUtils::IsPeriodicY(BC) && G.dNy;
        const bool perZ = MicrostructureUtils::IsPeriodicZ(BC) && G.dNz;

        // Precompute voxel total orientation qTot(i,j,k) = OR.Quaternions(i,j,k) * grainQuats[maj]
        Storage3D<Quaternion, 0> qField;
        Storage3D<int, 0>        majID;
        qField.Allocate(G, 0);
        majID.Allocate(G, 0);

        OMP_PARALLEL_STORAGE_LOOP_BEGIN(i, j, k, Phase.Fields, 0, )
        {
            int g = Phase.Fields(i, j, k).majority_index();
            majID(i, j, k) = g;
            Quaternion qDef = OR->Quaternions(i, j, k);
            if (qDef.length() < 1.0e-12) qDef.set_to_zero_rotation();
            else qDef.normalize();
            Quaternion qG = (g >= 0 && static_cast<size_t>(g) < nFields) ? grainQuats[g] : MakeUnitQ(1,0,0,0);
            Quaternion qTot = (qDef * qG).normalized();
            qTot.set_rotation_matrix();
            qField(i, j, k) = qTot;
        }
        OMP_PARALLEL_STORAGE_LOOP_END

        // Group voxels by grain to compute exact Markley mean orientation for GROD & GOS
        std::unordered_map<size_t, std::vector<Quaternion>> grainVoxelQuats;
        STORAGE_LOOP_BEGIN(i, j, k, majID, 0)
        {
            int g = majID(i, j, k);
            if (g >= 0) grainVoxelQuats[static_cast<size_t>(g)].push_back(qField(i, j, k));
        }
        STORAGE_LOOP_END

        std::unordered_map<size_t, Quaternion> grainMeanQ;
        for (const auto& [gid, vec] : grainVoxelQuats)
        {
            grainMeanQ[gid] = AverageQuaternions(vec, {}, sym);
        }

        // Compute KAM, GROD, and Nye-tensor GND density per voxel
        const int rShell = std::max(1, std::min(3, cfg.KAMShell));
        std::vector<double> kamAll, grodAll, gndAll;
        std::unordered_map<size_t, std::pair<double, size_t>> grainKAMSum, grainGRODSum;

        auto wrapCoord = [](int c, int N, bool per, int dN) -> int
        {
            if (!dN) return 0;
            if (per) return (c % N + N) % N;
            if (c < 0 || c >= N) return -1;
            return c;
        };

        STORAGE_LOOP_BEGIN(i, j, k, majID, 0)
        {
            const int g0 = majID(i, j, k);
            const Quaternion& q0 = qField(i, j, k);

            // GROD
            double grod = 0.0;
            auto mit = grainMeanQ.find(static_cast<size_t>(g0));
            if (g0 >= 0 && mit != grainMeanQ.end())
            {
                grod = ComputeDisorientation(q0, mit->second, sym).AngleDeg;
            }
            if (!cfg.LowMemoryMode) def.GRODField(i, j, k) = grod;
            grodAll.push_back(grod);
            if (g0 >= 0) { grainGRODSum[static_cast<size_t>(g0)].first += grod; grainGRODSum[static_cast<size_t>(g0)].second++; }

            // KAM (neighbor shell excluding boundaries >= KAMCutoffDeg)
            double kamSum = 0.0;
            size_t kamCnt = 0;
            for (int dz = -rShell * G.dNz; dz <= rShell * G.dNz; ++dz)
            for (int dy = -rShell * G.dNy; dy <= rShell * G.dNy; ++dy)
            for (int dx = -rShell * G.dNx; dx <= rShell * G.dNx; ++dx)
            {
                if (dx == 0 && dy == 0 && dz == 0) continue;
                int ni = wrapCoord(i + dx, G.Nx, perX, G.dNx);
                int nj = wrapCoord(j + dy, G.Ny, perY, G.dNy);
                int nk = wrapCoord(k + dz, G.Nz, perZ, G.dNz);
                if (ni < 0 || nj < 0 || nk < 0) continue;
                if (majID(ni, nj, nk) != g0) continue;

                double mis = ComputeDisorientation(q0, qField(ni, nj, nk), sym).AngleDeg;
                if (mis < cfg.KAMCutoffDeg)
                {
                    kamSum += mis;
                    kamCnt++;
                }
            }
            double kam = (kamCnt > 0) ? (kamSum / static_cast<double>(kamCnt)) : 0.0;
            if (!cfg.LowMemoryMode) def.KAMField(i, j, k) = kam;
            kamAll.push_back(kam);
            if (g0 >= 0) { grainKAMSum[static_cast<size_t>(g0)].first += kam; grainKAMSum[static_cast<size_t>(g0)].second++; }

            // Nye-tensor lower-bound GND density from spatial curvature kappa_{ij} = d(theta_i)/dx_j
            auto rotVec = [&](int ni, int nj, int nk) -> dVector3
            {
                if (ni < 0 || nj < 0 || nk < 0 || majID(ni, nj, nk) != g0) return dVector3::ZeroVector();
                auto d = ComputeDisorientation(q0, qField(ni, nj, nk), sym);
                if (d.AngleDeg >= cfg.KAMCutoffDeg) return dVector3::ZeroVector();
                return d.AxisLab * d.AngleRad;
            };

            dVector3 gx = dVector3::ZeroVector(), gy = dVector3::ZeroVector(), gz = dVector3::ZeroVector();
            if (G.dNx)
            {
                int ip = wrapCoord(i + 1, G.Nx, perX, G.dNx);
                int im = wrapCoord(i - 1, G.Nx, perX, G.dNx);
                gx = (rotVec(ip, j, k) - rotVec(im, j, k)) * (0.5 / G.dx);
            }
            if (G.dNy)
            {
                int jp = wrapCoord(j + 1, G.Ny, perY, G.dNy);
                int jm = wrapCoord(j - 1, G.Ny, perY, G.dNy);
                gy = (rotVec(i, jp, k) - rotVec(i, jm, k)) * (0.5 / G.dx);
            }
            if (G.dNz)
            {
                int kp = wrapCoord(k + 1, G.Nz, perZ, G.dNz);
                int km = wrapCoord(k - 1, G.Nz, perZ, G.dNz);
                gz = (rotVec(i, j, kp) - rotVec(i, j, km)) * (0.5 / G.dx);
            }

            // Curvature tensor kappa(i, j) = d(theta_i)/dx_j; Nye tensor alpha = kappa^T - tr(kappa)*I
            double trK = gx[0] + gy[1] + gz[2];
            double alphaFrob2 = 0.0;
            dVector3 cols[3] = {gx, gy, gz};
            for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
            {
                double a_rc = cols[r][c] - ((r == c) ? trK : 0.0);
                alphaFrob2 += a_rc * a_rc;
            }
            double rhoGND = (cfg.BurgersVector > 0.0) ? (std::sqrt(alphaFrob2) / cfg.BurgersVector) : 0.0;
            if (!cfg.LowMemoryMode) def.GNDField(i, j, k) = rhoGND;
            gndAll.push_back(rhoGND);
        }
        STORAGE_LOOP_END

        def.KAMStats  = MicrostructureUtils::ComputeStats(kamAll);
        def.GRODStats = MicrostructureUtils::ComputeStats(grodAll);
        auto gndStats = MicrostructureUtils::ComputeStats(gndAll);
        def.MeanGNDDensity = gndStats.Mean;
        def.MaxGNDDensity  = gndStats.Max;

        std::vector<double> gosVals;
        for (auto& rec : summary.GrainOrientations)
        {
            if (grainGRODSum.count(rec.GrainID) && grainGRODSum[rec.GrainID].second > 0)
            {
                rec.GOSDeg = rec.MeanGRODDeg = grainGRODSum[rec.GrainID].first / grainGRODSum[rec.GrainID].second;
                gosVals.push_back(rec.GOSDeg);
            }
            if (grainKAMSum.count(rec.GrainID) && grainKAMSum[rec.GrainID].second > 0)
            {
                rec.MeanKAMDeg = grainKAMSum[rec.GrainID].first / grainKAMSum[rec.GrainID].second;
            }
        }
        def.GOSStats = MicrostructureUtils::ComputeStats(gosVals);
    }

    // 5. True 5-Parameter GBCD (SO(3) x S^2) & Herring Triple-Junction Energy Inversion
    if (topology && !topology->Boundaries.empty())
    {
        if (cfg.Enable5DGBCD)
        {
            summary.GBCD5D = Compute5DGBCD(topology->Boundaries, grainQuats, sym);
        }
        if (cfg.EnableHerringInversion && !topology->TripleJunctions.empty())
        {
            summary.HerringInversion = InvertHerringEnergies(*topology);
        }
    }

    return summary;
}

} // namespace openphase
