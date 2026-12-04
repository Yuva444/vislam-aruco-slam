"""Save the five handout experiments (E1-E5) as replayable dataset folders produced by the SIMULATOR.

  python scripts/generate_sim_suite.py [--repeats 2] [--root data]
  python experiments/run_real_experiments.py --prefix sim --label simulated --out results/sim_suite

Folders: data/sim_E1_simple_r1, sim_E2_markerloss_r1, sim_E3_loop_r1, sim_E4_reloc_r1, sim_E5_difficult_r1 (+ _r2 ...).
Same on-disk format as real recordings (see data/README.md), so the whole record -> replay -> evaluate chain is exercised.
Everything here is synthetic: noise levels are our assumptions (vislam/sim.py).  Never describe these as real experiments."""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vislam.sim import simulate, SimConfig

SUITE = {   # same scenarios as experiments/run_experiments.py
    "E1_simple": dict(path="L", laps=1),
    "E2_markerloss": dict(path="rect", laps=2, blackouts=((9.0, 21.0),)),
    "E3_loop": dict(path="rect", laps=2),
    "E4_reloc": dict(path="reloc", blackouts=((0.0, 3.0),)),
    "E5_difficult": dict(path="rect", laps=2, speed=1.2, sway_deg=70, imu_noise_scale=2.0, det_noise_scale=2.0,
                         p_miss=0.5, p_outlier=0.03, marker_ids=(0, 2, 4, 6)),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=2); ap.add_argument("--root", default="data")
    a = ap.parse_args()
    for exp, kw in SUITE.items():
        for r in range(1, a.repeats + 1):
            seed = (100 if exp.startswith("E4") else 0) + r      # distinct noise per repeat; E4 starts at a different spot
            name = f"sim_{exp}_r{r}"
            ds = simulate(SimConfig(seed=seed, name=name, **kw))
            ds.save(f"{a.root}/{name}")
            print("wrote", f"{a.root}/{name}")
