"""Where does a training step's time go on the GPU? Profiles MuJoCo Warp with a trained policy driving it.

v12's run fell from 24k to 9k steps/s once its policy started gripping, and stayed there after the contact buffers
were enlarged (v12r: no overflow, still ~8.7k). This measures, per physics variant and policy:
  physics   time inside the CUDA graph (n_substeps of mjw.step) per env step, and steps/s from physics alone
  policy    the PPO forward pass;  rest = reward, observation, auto-reset and the VecEnv's numpy / info dicts
  solver    contacts, constraint rows and solver iterations (worst world: the GPU solver loops until all converge)
  trace     MuJoCo Warp's own per-function timing (collision, constraint, solve, ...) for one env step
and, end to end, PPO training (rollout vs update) on all GPUs as train_sb3 runs it.

    python tools/profile_physics.py --model 'results/models/carl-staged-6/final.zip'   # needs a CUDA GPU
    python tools/profile_physics.py --model '/kaggle/input/**/carl-staged-6/final.zip' --out-dir results

The VecNormalize stats are found by swapping models/ -> vec_norm_stats/ and .zip -> .pkl. --model may be a glob.
"""
import argparse
import gc
import glob
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.vec_env import VecMonitor, VecNormalize  # noqa: E402

import so_arm_warp.sb3_vec_env as sv  # noqa: E402
from so_arm_warp.physics import NJMAX, PhysicsConfig  # noqa: E402
from so_arm_warp.sb3_bench import Timing  # noqa: E402

# name: (case, contacts per world (None: the case's), constraint rows per world)
VARIANTS = {
    "original": ("original", None, NJMAX),             # what v12 / v12r trained on
    "original_old_buffers": ("original", 24, 192),     # before 3c0278e (overflows with a gripping policy)
    "original_20it": ("original_20it", None, NJMAX),   # 20 solver iterations instead of 100
}


def make_venv(variant, num_envs, stats, devices, reward="staged", training=False):
    case, contacts, njmax = VARIANTS[variant]
    sv.PhysicsConfig = lambda case: PhysicsConfig(case=case, contacts_per_world=contacts, njmax=njmax)
    try:
        base = sv.SoFetchWarpVecEnv(num_envs, physics=case, reward=reward, devices=devices)
    finally:
        sv.PhysicsConfig = PhysicsConfig
    venv = VecNormalize.load(stats, VecMonitor(base))
    venv.training, venv.norm_reward = training, training
    return venv, base


def solver_stats(batch):
    """State after the last substep of the latest env step."""
    dw = batch.dw
    niter, nefc = dw.solver_niter.numpy(), dw.nefc.numpy()
    cap = batch.m.opt.iterations
    return dict(contacts_per_world=int(dw.nacon.numpy()[0]) / batch.nworld, rows_max=int(nefc.max()),
                rows_mean=float(nefc.mean()), iters_max=int(niter.max()), iters_mean=float(niter.mean()),
                worlds_at_cap=float((niter >= cap).mean()))


def trace_step(batch):
    """MuJoCo Warp's event trace of one env step (uncaptured), in ms for the whole batch, nested."""
    from mujoco_warp._src.warp_util import EventTracer
    wp = batch.wp
    with wp.ScopedDevice(batch.device):
        wp.synchronize()
        with EventTracer() as tracer:
            for _ in range(batch.cfg.n_substeps):
                batch.mjw.step(batch.mw, batch.dw)
            wp.synchronize()
            tr = tracer.trace()

    def flat(t, prefix=""):
        out = {}
        for k, (times, sub) in t.items():
            out[prefix + k] = round(float(sum(times)), 3)
            out.update(flat(sub, prefix + k + "."))
        return out
    return flat(tr)


def run_policy(variant, policy, model, stats, num_envs, device, warm, steps):
    venv, base = make_venv(variant, num_envs, stats, [device])
    env = base.envs[0]
    batch = env.batch
    rng = np.random.default_rng(0)
    nu = env.action_size
    act = (lambda o: model.predict(o, deterministic=True)[0]) if policy == "trained" else \
          (lambda o: rng.integers(0, sv.N_DISCRETE, (num_envs, nu)))
    obs = venv.reset()
    for _ in range(warm):                                  # let the policy reach its grip (episodes are 200 steps)
        obs, _, _, _ = venv.step(act(obs))
    phys = [0.0]
    step_env = batch.step_env

    def timed():
        batch.wp.synchronize_device(batch.device)
        t = time.perf_counter()
        step_env()
        batch.wp.synchronize_device(batch.device)
        phys[0] += time.perf_counter() - t
    batch.step_env = timed
    t_pol, rows = 0.0, []
    t0 = time.perf_counter()
    for _ in range(steps):
        t = time.perf_counter()
        a = act(obs)
        t_pol += time.perf_counter() - t
        obs, _, _, _ = venv.step(a)
        rows.append(solver_stats(batch))
    wall = time.perf_counter() - t0
    batch.step_env = step_env
    s = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    s.update(iters_max_max=max(r["iters_max"] for r in rows), rows_max_max=max(r["rows_max"] for r in rows))
    res = dict(variant=variant, policy=policy, num_envs=num_envs, n_substeps=batch.cfg.n_substeps,
               solver_iterations_cap=int(batch.m.opt.iterations),
               ms_per_step=dict(total=1e3 * wall / steps, physics=1e3 * phys[0] / steps, policy=1e3 * t_pol / steps,
                                rest=1e3 * (wall - phys[0] - t_pol) / steps),
               steps_per_s=dict(total=num_envs * steps / wall, physics_only=num_envs * steps / phys[0]),
               solver=s, trace_ms=trace_step(batch) if batch.device.is_cuda else {})
    del venv, base, env, batch
    gc.collect(); torch.cuda.empty_cache()
    return res


def run_training(variant, model_path, stats, num_envs, gpus, updates, device="cuda"):
    """PPO as train_sb3 runs it (n_steps 16, batch 8192, 10 epochs), resumed from the model, on all GPUs."""
    devices = [f"cuda:{i}" for i in range(gpus)] if device == "cuda" else [device]
    venv, base = make_venv(variant, num_envs, stats, devices if gpus > 1 else devices[:1], training=True)
    model = PPO.load(model_path, venv, device=devices[0], custom_objects={"n_steps": 16, "batch_size": min(8192, num_envs * 16), "n_epochs": 10})
    model.tensorboard_log = None                                # the saved path is the training machine's
    tm = Timing()
    per = num_envs * 16
    model.learn(per, callback=tm, reset_num_timesteps=False)   # first update: graph capture, warm-up
    tm2 = Timing()
    t = time.perf_counter()
    model.learn(per * updates, callback=tm2, reset_num_timesteps=False)
    wall = time.perf_counter() - t
    res = dict(variant=variant, gpus=gpus, num_envs=num_envs, steps_per_s=per * updates / wall,
               rollout_frac=tm2.rollout_s / wall, s_per_update=wall / updates,
               ppo_update_s=(wall - tm2.rollout_s) / updates, rollout_s=tm2.rollout_s / updates)
    del model, venv, base
    gc.collect(); torch.cuda.empty_cache()
    return res


def show(r):
    if "policy" in r:
        m, s, v = r["ms_per_step"], r["solver"], r["steps_per_s"]
        top = sorted(((k, x) for k, x in r["trace_ms"].items() if k.count(".") <= 3), key=lambda kv: -kv[1])[:12]
        print(f"> {r['variant']:22s} {r['policy']:8s} {r['num_envs']} envs: {v['total']:7.0f} steps/s "
              f"(physics alone {v['physics_only']:7.0f}) | ms/step physics {m['physics']:.1f} policy {m['policy']:.1f} "
              f"rest {m['rest']:.1f} | contacts/world {s['contacts_per_world']:.1f} rows max {s['rows_max_max']} "
              f"mean {s['rows_mean']:.0f} | solver iters worst world {s['iters_max']:.0f} (max {s['iters_max_max']}) "
              f"mean {s['iters_mean']:.1f}, at cap {100 * s['worlds_at_cap']:.2f}% of worlds", flush=True)
        print("    trace (ms per env step):", ", ".join(f"{k} {x:.1f}" for k, x in top), flush=True)
    else:
        print(f"> PPO {r['variant']:22s} {r['gpus']} GPU(s) {r['num_envs']} envs: {r['steps_per_s']:7.0f} steps/s, "
              f"{100 * r['rollout_frac']:.0f}% collecting; per update {r['s_per_update']:.1f} s = rollout "
              f"{r['rollout_s']:.1f} + PPO update {r['ppo_update_s']:.1f}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="SB3 .zip (a glob is fine)")
    p.add_argument("--stats", default=None)
    p.add_argument("--num-envs", type=int, default=4096, help="per GPU (focus training: 8192 over 2 T4s = 4096)")
    p.add_argument("--warm", type=int, default=150)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--variants", default=",".join(VARIANTS))
    p.add_argument("--sweep", default="2048,8192", help="more num_envs for the trained policy on 'original'")
    p.add_argument("--train-updates", type=int, default=5, help="PPO updates per end-to-end run (0: skip)")
    p.add_argument("--out-dir", default=".")
    p.add_argument("--device", default="cuda", help="cpu: a quick smoke test of the script (no trace)")
    a = p.parse_args()
    found = sorted(glob.glob(a.model, recursive=True))
    if not found:
        sys.exit(f"no model matches {a.model}")
    model_path = found[0]
    stats = a.stats or model_path.replace("/models/", "/vec_norm_stats/")[:-4] + ".pkl"
    cuda = a.device == "cuda"
    assert not cuda or torch.cuda.is_available(), "needs a CUDA GPU (or --device cpu for a smoke test)"
    gpus = torch.cuda.device_count() if cuda else 1
    dev0 = "cuda:0" if cuda else a.device
    print(f"model {model_path}\nstats {stats}\nGPUs: {[torch.cuda.get_device_name(i) for i in range(gpus)] if cuda else a.device}", flush=True)
    model = PPO.load(model_path, device=dev0)
    results, path = [], os.path.join(a.out_dir, "profile.json")
    os.makedirs(a.out_dir, exist_ok=True)

    def record(f, *args):
        t = time.time()
        try:
            r = f(*args)
        except Exception as e:                     # keep going: one variant failing shouldn't lose the rest
            r = dict(error=repr(e), args=[str(x) for x in args if not hasattr(x, "predict")])
            print("> FAILED", r, flush=True)
        else:
            show(r)
        r["seconds"] = round(time.time() - t, 1)
        results.append(r)
        json.dump(results, open(path, "w"), indent=1)

    variants = a.variants.split(",")
    for v in variants:
        for pol in ("random", "trained"):
            record(run_policy, v, pol, model, stats, a.num_envs, dev0, a.warm, a.steps)
    for n in [int(x) for x in a.sweep.split(",") if x]:
        record(run_policy, "original", "trained", model, stats, n, dev0, a.warm, a.steps)
    if a.train_updates:
        for v in variants:
            record(run_training, v, model_path, stats, a.num_envs * gpus, gpus, a.train_updates, a.device)
    print("Wrote", path)


if __name__ == "__main__":
    main()
