# DFG_comparison.py

# Usage: python DFG_comparison.py [run ...]
# runs: the names in RUNS below (default: the ones in REPORT)

import os
import sys

import numpy as np
import matplotlib.pyplot as plt

from fenicsx_ns import NavierStokesSolver, Progress, TimeParameters, TimeScheme, style
from fenicsx_ns.cases.dfg_cylinder import DFGCylinderCase, CYLINDER
from fenicsx_ns.observers import DragLift, PressureDifference

OUTPUT, REFERENCE = "output_cylinder", "reference"

# Cell sizes on the cylinder and far from it. The original mesh is the one in the mesh figure of the report.
ORIGINAL = {"h_cylinder": 0.005, "h_outer": 0.04}
FINE = {"h_cylinder": 0.0025, "h_outer": 0.02}
END = {"2D-1": 10.0, "2D-2": 12.0, "2D-3": 8.0}

# name: (variant, mesh, time step)
RUNS = {"2D-1": ("2D-1", ORIGINAL, 1 / 50),
        "2D-2": ("2D-2", ORIGINAL, 1 / 400),
        "2D-3": ("2D-3", ORIGINAL, 1 / 400),
        "2D-1-fine": ("2D-1", FINE, 1 / 50),
        "2D-2-fine": ("2D-2", FINE, 1 / 400),
        "2D-3-fine": ("2D-3", FINE, 1 / 400),
        "2D-3-fine-dt800": ("2D-3", FINE, 1 / 800),
        "2D-2-fine-dt800": ("2D-2", FINE, 1 / 800)}
REPORT = [name for name in RUNS if name != "2D-2-fine-dt800"]

LABELS = {"C_D": "Drag coefficient $C_D$", "C_L": "Lift coefficient $C_L$", "dp": "Pressure difference $\\Delta p$"}

style.use()


def run(name):
    # The drag, lift and pressure difference over time, from the .npz file if it has been run before
    path = f"{OUTPUT}/{name}.npz"
    if os.path.exists(path):
        return dict(np.load(path))

    variant, mesh, dt = RUNS[name]
    case = DFGCylinderCase(variant, **mesh)
    forces, pressure = DragLift(CYLINDER, case.U_mean, case.D), PressureDifference(*case.pressure_points)
    solver = NavierStokesSolver(case=case, time_params=TimeParameters(t0=0.0, dt=dt, T=END[variant]),
                                scheme=TimeScheme.bdf2(), observers=[Progress(), forces, pressure])
    solver.run()

    history = {key: np.asarray(values) for key, values in (forces.history | pressure.history).items()}
    np.savez(path, **history)
    return history

def load_reference(variant):
    data = np.loadtxt(f"{REFERENCE}/dfg_{variant}.csv", delimiter=",")
    return dict(zip(("t", "C_D", "C_L", "dp"), data.T))

def last_cycle(history):
    # One period of the vortex shedding, from a minimum of C_L to the next, with time starting at 0.
    # The period is averaged over the last (up to) five cycles.
    t, lift = history["t"], history["C_L"]
    minima = np.flatnonzero((lift[1:-1] < lift[:-2]) & (lift[1:-1] <= lift[2:])) + 1
    i, j = minima[-2], minima[-1]
    cycle = {key: values[i:j + 1] for key, values in history.items()}
    cycle["t"] = cycle["t"] - t[i]
    last = minima[-6:]
    return cycle, (t[last[-1]] - t[last[0]]) / (len(last) - 1)

def key_values(variant, history):
    # The quantities the benchmark is compared on, with the keys of DFGCylinderCase.REFERENCE
    if variant == "2D-1":
        return {key: history[key][-1] for key in ("C_D", "C_L", "dp")}
    if variant == "2D-2":
        case = DFGCylinderCase(variant)
        cycle, period = last_cycle(history)
        return {"C_D_max": cycle["C_D"].max(), "C_D_min": cycle["C_D"].min(),
                "C_L_max": cycle["C_L"].max(), "C_L_min": cycle["C_L"].min(), "St": case.D / (case.U_mean * period)}
    i, j = np.argmax(history["C_D"]), np.argmax(history["C_L"])
    return {"C_D_max": history["C_D"][i], "t_C_D_max": history["t"][i],
            "C_L_max": history["C_L"][j], "t_C_L_max": history["t"][j], "dp_end": history["dp"][-1]}

def table(name, history):
    variant, mesh, dt = RUNS[name]
    lines = [f"DFG {variant}, cell sizes {mesh['h_cylinder']} to {mesh['h_outer']}, dt = 1/{round(1 / dt)}",
             f"{'':>10}{'computed':>12}{'FeatFlow':>12}{'deviation [%]':>15}"]
    for key, value in key_values(variant, history).items():
        published = DFGCylinderCase.REFERENCE[variant][key]
        lines.append(f"{key:>10}{value:>12.6f}{published:>12.6f}{100 * (value - published) / abs(published):>+15.2f}")
    return "\n".join(lines) + "\n"

def plot(name, history):
    # C_D, C_L and dp over time against FeatFlow: the whole run for 2D-1 and 2D-3, one shedding period for 2D-2
    variant, published, xlabel = RUNS[name][0], DFGCylinderCase.REFERENCE["2D-1"], "Time $t$"
    if variant == "2D-1": # Steady: the published values are constants
        reference = {"t": history["t"][[0, -1]]} | {key: [value] * 2 for key, value in published.items()}
    else:
        reference = load_reference(variant)
    if variant == "2D-2":
        (history, _), (reference, _) = last_cycle(history), last_cycle(reference)
        xlabel = "Time since the minimum of $C_L$"

    fig, axes = plt.subplots(3, 1, figsize=(style.TEXT_WIDTH, 5.5), sharex=True, layout="constrained")
    for ax, key in zip(axes, LABELS):
        ax.plot(reference["t"], reference[key], color=style.PUBLISHED, label="FeatFlow")
        ax.plot(history["t"], history[key], color=style.SOLVER, linestyle=(0, (4, 2)), label="Our solver")
        ax.set_ylabel(LABELS[key])
        if variant == "2D-1": # Zoom in on the steady value, which cuts off the start-up
            ends = published[key], history[key][-1]
            ax.set_ylim(min(ends) - 0.1 * abs(ends[0]), max(ends) + 0.1 * abs(ends[0]))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper right", ncols=2)
    axes[-1].set_xlabel(xlabel)
    axes[-1].set_xlim(history["t"][0], history["t"][-1])
    fig.align_ylabels()
    style.save(fig, f"{OUTPUT}/cylinder_{name}")
    plt.close(fig)


if __name__ == "__main__":
    names = sys.argv[1:] or REPORT
    if unknown := [name for name in names if name not in RUNS]:
        raise SystemExit(f"Unknown run {', '.join(unknown)}, expected one of {', '.join(RUNS)}")
    os.makedirs(OUTPUT, exist_ok=True)

    for name in names:
        history = run(name)
        plot(name, history)
        text = table(name, history)
        with open(f"{OUTPUT}/cylinder_{name}.txt", "w") as f:
            f.write(text)
        print("\n" + text, flush=True)
