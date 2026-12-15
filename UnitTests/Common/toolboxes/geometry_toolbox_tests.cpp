/*!
 * \file geometry_toolbox_tests.cpp
 * \brief Unit tests for GeometryToolbox utilities.
 * \version 8.6.0 "Harrier"
 *
 * SU2 Project Website: https://su2code.github.io
 *
 * The SU2 Project is maintained by the SU2 Foundation
 * (http://su2foundation.org)
 *
 * Copyright 2012-2026, SU2 Contributors (cf. AUTHORS.md)
 *
 * SU2 is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * SU2 is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with SU2. If not, see <http://www.gnu.org/licenses/>.
 */

#include "catch.hpp"
#include <array>
#include <cmath>
#include "../../../Common/include/toolboxes/geometry_toolbox.hpp"

using namespace GeometryToolbox;

TEST_CASE("GeometryToolbox vector, distance, and reflection operations", "[GeometryToolbox]") {
  const double a[3] = {1.0, 2.0, 3.0};
  const double b[3] = {4.0, 6.0, 3.0};

  REQUIRE(SquaredDistance(3, a, b) == Approx(25.0));
  REQUIRE(Distance(3, a, b) == Approx(5.0));

  double diff[3] = {};
  Distance(3, b, a, diff);
  REQUIRE(diff[0] == Approx(3.0));
  REQUIRE(diff[1] == Approx(4.0));
  REQUIRE(diff[2] == Approx(0.0));

  double reflected[3] = {};
  PointPointReflect(3, a, b, reflected);
  REQUIRE(reflected[0] == Approx(7.0));
  REQUIRE(reflected[1] == Approx(10.0));
  REQUIRE(reflected[2] == Approx(3.0));

  REQUIRE(DotProduct(3, a, b) == Approx(25.0));
  REQUIRE(SquaredNorm(2, a) == Approx(5.0));
  REQUIRE(Norm(2, a) == Approx(std::sqrt(5.0)));

  double cross[3] = {};
  const double x[3] = {1.0, 0.0, 0.0};
  const double y[3] = {0.0, 1.0, 0.0};
  CrossProduct(x, y, cross);
  REQUIRE(cross[0] == Approx(0.0));
  REQUIRE(cross[1] == Approx(0.0));
  REQUIRE(cross[2] == Approx(1.0));
}

TEST_CASE("GeometryToolbox normals, projections, and intersections", "[GeometryToolbox]") {
  const double line[2][2] = {{0.0, 0.0}, {2.0, 0.0}};
  double ln[2] = {};
  LineNormal(line, ln);
  REQUIRE(ln[0] == Approx(0.0));
  REQUIRE(ln[1] == Approx(2.0));

  const double tri[3][3] = {{0.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {0.0, 3.0, 0.0}};
  double tn[3] = {};
  TriangleNormal(tri, tn);
  REQUIRE(tn[0] == Approx(0.0));
  REQUIRE(tn[1] == Approx(0.0));
  REQUIRE(tn[2] == Approx(3.0));

  const double quad[4][3] = {
      {0.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {2.0, 4.0, 0.0}, {0.0, 4.0, 0.0}};
  double qn[3] = {};
  QuadrilateralNormal(quad, qn);
  REQUIRE(qn[2] == Approx(8.0));

  const double pt[3] = {1.0, 1.0, -2.5};
  REQUIRE(PointToPlaneDistance(tri, pt) == Approx(-2.5));

  const double p0[3] = {0.0, 0.0, 1.0};
  const double n[3] = {0.0, 0.0, 1.0};
  const double l0[3] = {2.0, -1.0, 5.0};
  const double dir[3] = {0.0, 0.0, -2.0};
  double hit[3] = {};
  REQUIRE(LinePlaneIntersection<double, 3>(l0, dir, p0, n, hit) == Approx(4.0));
  REQUIRE(hit[0] == Approx(2.0));
  REQUIRE(hit[1] == Approx(-1.0));
  REQUIRE(hit[2] == Approx(1.0));

  double proj[3] = {};
  REQUIRE(PointPlaneProjection<double, 3>(l0, p0, n, proj) == Approx(4.0));
  REQUIRE(proj[2] == Approx(1.0));

  /* NormalDistance enforces 0.05 * ||a-b|| floor when normal is orthogonal to edge. */
  const double edgeA[3] = {0.0, 0.0, 0.0};
  const double edgeB[3] = {10.0, 0.0, 0.0};
  REQUIRE(NormalDistance(3, n, edgeA, edgeB) == Approx(0.5));
  REQUIRE(WallNormalEdgeLength(3, edgeA, l0, n) == Approx(5.0));
}

TEST_CASE("GeometryToolbox rotations, bounding box, and strain rate", "[GeometryToolbox]") {
  const double zeroAngles[3] = {0.0, 0.0, 0.0};
  const double nonZeroAngles[3] = {0.0, 0.1, 0.0};
  REQUIRE_FALSE(HasRotation(zeroAngles));
  REQUIRE(HasRotation(nonZeroAngles));

  const double halfPi = std::acos(-1.0) * 0.5;
  double R2[2][2] = {};
  RotationMatrix(halfPi, R2);
  const double origin2[2] = {0.0, 0.0};
  const double vec2[2] = {1.0, 0.0};
  double rot2[2] = {};
  Rotate<double, 2>(R2, origin2, vec2, rot2);
  REQUIRE(rot2[0] == Approx(0.0).margin(1e-12));
  REQUIRE(rot2[1] == Approx(1.0));

  double R3[3][3] = {};
  RotationMatrix(0.0, 0.0, halfPi, R3);
  double vMin[3] = {1.0, 0.0, -1.0};
  double vMax[3] = {2.0, 3.0, 1.0};
  RotateBox<double, 3>(R3, vMin, vMax);
  REQUIRE(vMin[0] == Approx(-3.0));
  REQUIRE(vMax[0] == Approx(0.0).margin(1e-12));
  REQUIRE(vMin[1] == Approx(1.0));
  REQUIRE(vMax[1] == Approx(2.0));

  std::array<std::array<double, 3>, 3> velgrad{{{1.0, 2.0, 0.0}, {4.0, 5.0, 0.0}, {0.0, 0.0, 0.0}}};
  std::array<std::array<double, 3>, 3> strain{};
  ComputeMeanRateOfStrainMatrix(2, strain, velgrad);
  REQUIRE(strain[0][0] == Approx(1.0));
  REQUIRE(strain[1][1] == Approx(5.0));
  REQUIRE(strain[0][1] == Approx(3.0));
  REQUIRE(strain[1][0] == Approx(3.0));
  REQUIRE(strain[2][2] == Approx(0.0));
}
