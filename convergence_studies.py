# convergence_studies.py

# Usage: python convergence_studies.py [study ...]
# studies: tg-h-bdf2 tg-dt-bdf1 tg-dt-bdf2 es-h-bdf2 es-dt-bdf2 (default: these five, which are in the report)
#          tg-h-bdf1 (shows that the time error of BDF1 dominates on the finer meshes)

import json
import os
import sys

import numpy as np

from fenicsx_ns import FluidParameters, TimeScheme, style
from fenicsx_ns import plotting as fp
from fenicsx_ns.cases.ethier_steinman import EthierSteinmanCase
from fenicsx_ns.cases.taylor_green import TaylorGreenCase
from fenicsx_ns.verification import ConvergenceResult, RunResult, spatial_study, temporal_study

OUTPUT = "output_convergence"
KEYS = ["u_L2", "u_H1", "p_L2"]
style.use()

make_tg = lambda N: TaylorGreenCase(N=N, fluid_params=FluidParameters(nu=0.1, rho=1.0), U0=1.0, wave_number=2 * np.pi)
make_es = lambda N: EthierSteinmanCase(N=N, fluid_params=FluidParameters(nu=1.0, rho=1.0), a=np.pi / 4, d=np.pi / 2)

BDF1, BDF2 = TimeScheme.bdf1(), TimeScheme.bdf2(startup=False) # The exact solution gives both starting values of BDF2

SPACE = {"dt": 2.5e-4, "T": 0.1}
TG_TIME = {"N": 128, "dts": [0.02, 0.01, 0.005], "T": 0.1}
STUDIES = {
    "tg-h-bdf2":  lambda: spatial_study(make_tg, Ns=[8, 16, 32, 64, 128], scheme=BDF2, **SPACE),
    "tg-dt-bdf1": lambda: temporal_study(make_tg, scheme=BDF1, **TG_TIME),
    "tg-dt-bdf2": lambda: temporal_study(make_tg, scheme=BDF2, **TG_TIME),
    "es-h-bdf2":  lambda: spatial_study(make_es, Ns=[4, 6, 8, 12], scheme=BDF2, **SPACE),
    "es-dt-bdf2": lambda: temporal_study(make_es, N=12, dts=[0.4, 0.2, 0.1, 0.05], T=1.2, scheme=BDF2),
    "tg-h-bdf1":  lambda: spatial_study(make_tg, Ns=[8, 16, 32, 64, 128], scheme=BDF1, **SPACE),
}
REPORT = [name for name in STUDIES if name != "tg-h-bdf1"]
EXPECTED = {"h": {"u_L2": 3, "u_H1": 2, "p_L2": 2}, "BDF1": {k: 1 for k in KEYS}, "BDF2": {k: 2 for k in KEYS}}

SCHEMES = {"BDF1": BDF1, "BDF2": BDF2}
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
    for name in sys.argv[1:] or REPORT:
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
