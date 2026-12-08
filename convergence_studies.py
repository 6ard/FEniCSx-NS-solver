# convergence_studies.py
#
# Convergence in space (h) and time (dt) of the P2/P1 Taylor-Hood discretization against the exact solutions:
# Taylor-Green on triangles (2D) and Ethier-Steinman on tetrahedra (3D), the same elements as the DFG and annulus cases.
# Writes the figures (PNG and PDF) and the tables (.txt) to convergence/. The errors of each study are stored in
# convergence/<study>.json and reused, so changing a figure only redraws it; delete the .json file to run it again.
#
# Usage: python convergence_studies.py [study ...]
# studies: tg-h-bdf1 tg-h-bdf2 tg-dt-bdf1 tg-dt-bdf2 es-h-bdf2 es-dt-bdf2 (default: all; the 3D ones take longest)

import json
import os
import sys

import numpy as np

from fenicsx_ns import FluidParameters, TimeScheme, style
from fenicsx_ns import plotting as fp
from fenicsx_ns.cases.ethier_steinman import EthierSteinmanCase
from fenicsx_ns.cases.taylor_green import TaylorGreenCase
from fenicsx_ns.verification import ConvergenceResult, RunResult, spatial_study, temporal_study

OUTPUT = "convergence"
KEYS = ["u_L2", "u_H1", "p_L2"]
style.use()

make_tg = lambda N: TaylorGreenCase(N=N, fluid_params=FluidParameters(nu=0.1, rho=1.0), U0=1.0, wave_number=2 * np.pi)
make_es = lambda N: EthierSteinmanCase(N=N, fluid_params=FluidParameters(nu=1.0, rho=1.0), a=np.pi / 4, d=np.pi / 2)

# Spatial studies take a few tiny time steps, so the time error is negligible. Temporal studies need the space error
# to stay below the time error, or the error stops falling at small dt (it did at N = 64 for Taylor-Green): Taylor-Green
# uses N = 128, and Ethier-Steinman, where a finer 3D mesh is too costly, uses larger time steps.
# Expected rates: P2 velocity h^3 (L2) and h^2 (H1), P1 pressure h^2; BDF1 dt^1 and BDF2 dt^2.
STUDIES = {
    "tg-h-bdf1":  lambda: spatial_study(make_tg, Ns=[8, 16, 32, 64, 128], dt=1e-6, T=1e-5, scheme=TimeScheme.bdf1()),
    "tg-h-bdf2":  lambda: spatial_study(make_tg, Ns=[8, 16, 32, 64, 128], dt=1e-6, T=1e-5,
                                        scheme=TimeScheme.bdf2(startup=False)),
    "tg-dt-bdf1": lambda: temporal_study(make_tg, N=128, dts=[2.5e-2, 1.25e-2, 6.25e-3, 3.125e-3], T=1.0,
                                         scheme=TimeScheme.bdf1()),
    "tg-dt-bdf2": lambda: temporal_study(make_tg, N=128, dts=[2.5e-2, 1.25e-2, 6.25e-3, 3.125e-3], T=1.0,
                                         scheme=TimeScheme.bdf2(startup=False)),
    "es-h-bdf2":  lambda: spatial_study(make_es, Ns=[4, 6, 8, 12], dt=1e-6, T=1e-5,
                                        scheme=TimeScheme.bdf2(startup=False)),
    "es-dt-bdf2": lambda: temporal_study(make_es, N=12, dts=[0.4, 0.2, 0.1, 0.05], T=1.2,
                                         scheme=TimeScheme.bdf2(startup=False)),
}
EXPECTED = {"h": {"u_L2": 3, "u_H1": 2, "p_L2": 2}, "BDF1": {k: 1 for k in KEYS}, "BDF2": {k: 2 for k in KEYS}}

SCHEMES = {"BDF1": TimeScheme.bdf1(), "BDF2": TimeScheme.bdf2(startup=False)}
MAKE = {"tg": make_tg, "es": make_es}


def load_or_run(name):
    # The result of a study, from its .json file if it has been run before
    path = f"{OUTPUT}/{name}.json"
    if os.path.exists(path):
        data = json.load(open(path))
        runs = [RunResult(N=r["N"], h=r["h"], dt=r["dt"], errors=r["errors"], case=MAKE[name[:2]](r["N"]),
                          scheme=SCHEMES[data["scheme"]]) for r in data["runs"]]
        return ConvergenceResult(parameter=data["parameter"], values=np.array(data["values"]), runs=runs)

    result = STUDIES[name]()
    data = {"parameter": result.parameter, "values": result.values.tolist(), "scheme": result.runs[0].scheme.name,
            "runs": [{"N": r.N, "h": r.h, "dt": r.dt, "errors": {k: float(v) for k, v in r.errors.items()}}
                     for r in result.runs]}
    json.dump(data, open(path, "w"), indent=1)
    return result


if __name__ == "__main__":
    os.makedirs(OUTPUT, exist_ok=True)
    for name in sys.argv[1:] or STUDIES:
        if name not in STUDIES:
            raise SystemExit(f"Unknown study {name!r}, expected one of {', '.join(STUDIES)}")
        result = load_or_run(name)
        scheme = result.runs[0].scheme.name
        expected = EXPECTED["h"] if result.parameter == "h" else EXPECTED[scheme]
        fp.plot_convergence(result, KEYS, expected=expected, output_dir=OUTPUT)

        table = result.table(KEYS)
        case = result.runs[0].case
        header = f"{name}: {type(case).__name__}, {case.cell_type.name} cells, {scheme}"
        with open(f"{OUTPUT}/convergence_{result.parameter}_{type(case).__name__}_{scheme}.txt", "w") as f:
            f.write(header + "\n" + table + "\n")
        print("\n" + header + "\n" + table, flush=True)
