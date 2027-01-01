"""Records the scripted pick-and-place (tests/pick_place_script.py) as a bank of start states for a reward's task.

FetchWarpEnv starts a fraction of episodes (Reward.start_frac) from a random state in the bank, so the policy
experiences a real squeeze, lift and carry instead of having to discover them. Each row is one step of the script
from the descent around the cube until just before the cube is over the goal (later states made "put down at the goal"
a free win: v11 learned to open the jaws there and nothing else): qpos, qvel, ctrl, the jaw sites' positions
(the observation reads them before Warp's next step recomputes them) and the reward's latches at that step.

    python tools/make_start_states.py            # writes so_arm_warp/start_states/staged.npz
"""
import argparse
import os
import sys

import mujoco
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]
from so_arm_rl.envs.fetch.so_arm_fetch_env import SoFetchEnv  # noqa: E402
from so_arm_warp.rewards import REWARDS, SoFetchEnvView, apply_task  # noqa: E402
from pick_place_script import pick_place_plan  # noqa: E402

FIRST, LAST = 25, 99      # script steps: descent around the cube starts at 25; rows stop before "carried" latches


def record(reward="staged"):
    env = SoFetchEnv()
    apply_task(env, reward)
    env.reset(seed=0)
    m, d = env.model, env.data
    view = SoFetchEnvView(env)
    fn = REWARDS[reward](view)
    fn.reset(torch.ones(1, dtype=torch.bool))
    plan, _ = pick_place_plan(env)
    sites = [m.site(n).id for n in ("jaw_site", "jaw_top_site", "jaw_bottom_site")]
    pads = [m.geom(f"{s}_jaw_pad_{i}").id for s in ("fixed", "moving") for i in (3, 4)]
    latches = [k for k in fn.state if not k.startswith("seen")]
    rows = {k: [] for k in ("qpos", "qvel", "ctrl", "act", "sites", "pads", "stage", *("state_" + k for k in latches))}
    for t, ctrl in enumerate(plan[:LAST]):
        d.ctrl[:] = ctrl
        mujoco.mj_step(m, d, nstep=env.N_SUBSTEPS)
        _, met = fn()
        if t + 1 < FIRST or float(fn.state.get("carried", torch.zeros(1))[0]) > 0:
            continue
        rows["qpos"].append(d.qpos.copy()); rows["qvel"].append(d.qvel.copy()); rows["ctrl"].append(d.ctrl.copy())
        rows["act"].append(d.act.copy())
        rows["sites"].append(d.site_xpos[sites].copy()); rows["pads"].append(d.geom_xpos[pads].copy())
        rows["stage"].append(max([0] + [k for k in range(1, 11) if float(fn.state.get(f"seen{k}", torch.zeros(1))[0])]))
        for k in latches:
            rows["state_" + k].append(float(fn.state[k][0]))
    st = np.asarray(rows["stage"])
    rows["weight"] = np.where((st >= 3) & (st <= 5), 2.0, 1.0)   # squeeze on the floor, getting it up: sampled 2x
    assert rows["stage"][-1] >= 6, f"the script only reached stage {rows['stage'][-1]}"
    return {k: np.asarray(v, dtype=np.float32) for k, v in rows.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reward", default="staged")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    out = a.out or os.path.join(ROOT, "so_arm_warp", "start_states", f"{a.reward}.npz")
    bank = record(a.reward)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, **bank)
    stages, n = bank["stage"].astype(int), len(bank["stage"])
    print(f"Wrote {out}: {n} states; highest stage reached so far, per state:",
          {k: int((stages == k).sum()) for k in sorted(set(stages))})


if __name__ == "__main__":
    main()
