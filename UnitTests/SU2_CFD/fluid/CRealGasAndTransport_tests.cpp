/*!
 * \file CRealGasAndTransport_tests.cpp
 * \brief Unit tests for real-gas fluid models and transport models.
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
#include <memory>
#include "../../../SU2_CFD/include/fluid/CConstantPrandtl.hpp"
#include "../../../SU2_CFD/include/fluid/CPengRobinson.hpp"
#include "../../../SU2_CFD/include/fluid/CSutherland.hpp"
#include "../../../SU2_CFD/include/fluid/CVanDerWaalsGas.hpp"

namespace {

void CheckRealGasConsistency(CFluidModel& model, su2double P, su2double T, bool check_dTdrho_e) {
  model.SetTDState_PT(P, T);
  const su2double rho = model.GetDensity();
  const su2double e = model.GetStaticEnergy();
  const su2double c2 = model.GetSoundSpeed2();
  REQUIRE(rho > 0.0);
  REQUIRE(c2 > 0.0);

  model.SetTDState_rhoe(rho, e);
  CHECK(model.GetPressure() == Approx(P).epsilon(1e-5));
  CHECK(model.GetTemperature() == Approx(T).epsilon(1e-5));

  model.SetTDState_Prho(P, rho);
  CHECK(model.GetTemperature() == Approx(T).epsilon(1e-5));
  CHECK(model.GetStaticEnergy() == Approx(e).epsilon(1e-5));

  model.SetTDState_rhoe(rho, e);
  const su2double dTdrho_e = model.GetdTdrho_e();
  const su2double dPdrho_e = model.GetdPdrho_e();
  const su2double dTde_rho = model.GetdTde_rho();
  const su2double dPde_rho = model.GetdPde_rho();

  const su2double drho = 1e-3 * rho;
  model.SetTDState_rhoe(rho + drho, e);
  const su2double T_rp = model.GetTemperature();
  const su2double P_rp = model.GetPressure();
  model.SetTDState_rhoe(rho - drho, e);
  const su2double T_rm = model.GetTemperature();
  const su2double P_rm = model.GetPressure();
  if (check_dTdrho_e) {
    CHECK(dTdrho_e == Approx((T_rp - T_rm) / (2.0 * drho)).epsilon(1e-4));
  }
  CHECK(dPdrho_e == Approx((P_rp - P_rm) / (2.0 * drho)).epsilon(1e-4));

  const su2double de = 1e-3 * std::abs(e) + 1.0;
  model.SetTDState_rhoe(rho, e + de);
  const su2double T_ep = model.GetTemperature();
  const su2double P_ep = model.GetPressure();
  model.SetTDState_rhoe(rho, e - de);
  const su2double T_em = model.GetTemperature();
  const su2double P_em = model.GetPressure();
  CHECK(dTde_rho == Approx((T_ep - T_em) / (2.0 * de)).epsilon(1e-4));
  CHECK(dPde_rho == Approx((P_ep - P_em) / (2.0 * de)).epsilon(1e-4));
}

}  // namespace

TEST_CASE("Van der Waals real-gas thermodynamic consistency", "[FluidModels]") {
  /* CO2-like critical parameters: gamma=1.289, R=188.9, Pc=7.38e6, Tc=304.13 */
  CVanDerWaalsGas vdw(1.289, 188.9, 7.38e6, 304.13);
  CheckRealGasConsistency(vdw, 2.0e6, 350.0, true);
}

TEST_CASE("Peng-Robinson real-gas thermodynamic consistency", "[FluidModels]") {
  /* CO2-like parameters with acentric factor w=0.2239 */
  CPengRobinson pr(1.289, 188.9, 7.38e6, 304.13, 0.2239);
  CheckRealGasConsistency(pr, 2.0e6, 350.0, false);
}

TEST_CASE("Sutherland viscosity and constant Prandtl conductivity", "[FluidModels]") {
  const su2double mu_ref = 1.716e-5;
  const su2double t_ref = 273.15;
  const su2double s = 110.4;
  CSutherland suth(mu_ref, t_ref, s);

  suth.SetViscosity(t_ref, 1.2);
  CHECK(suth.GetViscosity() == Approx(mu_ref));
  CHECK(suth.Getdmudrho_T() == Approx(0.0));

  const su2double T = 350.0;
  const su2double dT = 1e-4;
  suth.SetViscosity(T + dT, 1.2);
  const su2double mu_p = suth.GetViscosity();
  suth.SetViscosity(T - dT, 1.2);
  const su2double mu_m = suth.GetViscosity();
  suth.SetViscosity(T, 1.2);
  CHECK(suth.GetdmudT_rho() == Approx((mu_p - mu_m) / (2.0 * dT)).epsilon(1e-6));

  CConstantPrandtl cond(0.72);
  cond.SetConductivity(T, 1.2, suth.GetViscosity(), 0.0, 1004.5, suth.Getdmudrho_T(), suth.GetdmudT_rho());
  CHECK(cond.GetConductivity() == Approx(suth.GetViscosity() * 1004.5 / 0.72));
  CHECK(cond.Getdktdrho_T() == Approx(0.0));
  CHECK(cond.GetdktdT_rho() == Approx(suth.GetdmudT_rho() * 1004.5 / 0.72));
}
