# fenicsx_ns/cases/annulus.py
from __future__ import annotations

import numpy as np

from fenicsx_ns.boundary_conditions import DirichletVelocity, DoNothing
from fenicsx_ns.cases.base import Case
from fenicsx_ns.cases.meshes import get_gmsh
from fenicsx_ns.parameters import FluidParameters

INLET, OUTLET, CORD, DURA = 2, 3, 4, 5 # Physical groups in annulus.geo (the fluid volume is 1)

class AnnulusCase(Case):
    Ri, Ro = 5e-3, 8e-3 # Must match Ri and Ro in annulus.geo (there in mm)

    def __init__(self, fluid_params=FluidParameters(nu=7e-7, rho=1000.0), outlet=DoNothing, U_max=0.03, period=0.8,
                 mesh_file="annulus.msh"):
        super().__init__(fluid_params)
        self.outlet, self.U_max, self.period, self.mesh_file = outlet, U_max, period, mesh_file

    def inflow_amplitude(self, t):
        return self.U_max * np.sin(2 * np.pi * t / self.period)

    def profile(self, r):
        # Steady (Poiseuille) flow in an annulus, zero at both walls and scaled so its maximum is 1
        Ri, Ro = self.Ri, self.Ro
        f = lambda r: Ro**2 - r**2 + (Ro**2 - Ri**2) * np.log(r / Ro) / np.log(Ro / Ri)
        r_max = np.sqrt((Ro**2 - Ri**2) / (2 * np.log(Ro / Ri)))
        return np.clip(f(r) / f(r_max), 0, None)

    def inflow(self, t):
        U = self.inflow_amplitude(t)
        return lambda x: np.vstack((np.zeros_like(x[0]), np.zeros_like(x[0]),
                                    U * self.profile(np.hypot(x[0], x[1]))))

    def create_mesh(self):
        return get_gmsh(self.mesh_file, dim=3)

    def boundary_conditions(self, V, Q, facet_tags):
        no_slip = lambda t: lambda x: np.zeros((3, x.shape[1]))
        return [DirichletVelocity(V, facet_tags, marker=INLET, u_of_t=self.inflow),
                DirichletVelocity(V, facet_tags, marker=CORD, u_of_t=no_slip),
                DirichletVelocity(V, facet_tags, marker=DURA, u_of_t=no_slip),
                self.outlet(OUTLET)]

    def initial_condition(self, t):
        return lambda x: np.zeros((3, x.shape[1]))
