"""
Play an SB3 model (from train_sb3.py, train_parallel.py or Kaggle) in the real CPU SoFetchEnv: grasp / success
rate and return over N episodes, optionally an mp4. No GPU or Warp needed.

    python -m so_arm_warp.eval_sb3 warp_sb3_out/models/carl-default-1/final.zip --episodes 20
    python -m so_arm_warp.eval_sb3 <model.zip> --video out.mp4 --episodes 1

The VecNormalize statistics are found by swapping models/ -> vec_norm_stats/ and .zip -> .pkl (or pass --stats).
The reward is read from the run's logs/<run>/config.json (or pass --reward). A reward with its own task (e.g. "staged":
cube start, goal, episode length) gets that task in SoFetchEnv, and is scored with its own grasp / success / stage rules.
"""
import argparse
import json
import os
import sys

import gymnasium
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from so_arm_rl.envs.fetch.so_arm_fetch_env import SoFetchEnv  # noqa: E402
from so_arm_warp.rewards import REWARDS, SoFetchEnvView, apply_task  # noqa: E402


class ScoredBy(gymnasium.Wrapper):
    """SoFetchEnv on a reward's task, scored by that reward: the reward replaces SoFetchEnv's, and its grasp /
    success / stage metrics go into info (rew_grasp, rew_success, max_stage), computed before any auto-reset."""

    def __init__(self, env, reward):
        apply_task(env.unwrapped, reward)
        super().__init__(env)
        self.view = SoFetchEnvView(env.unwrapped)
        self.fn = REWARDS[reward](self.view)
        self.max_stage = 0
        self.n_stages = getattr(self.fn, "N_STAGES", 6)

    def reset(self, **kw):
        self.fn.reset(torch.ones(1, dtype=torch.bool))
        self.max_stage = 0
        return self.env.reset(**kw)

    def step(self, action):
        obs, _, term, trunc, info = self.env.step(action)
        r, m = self.fn()
        info = dict(info, rew_grasp=float(m.get("grasp", torch.zeros(1))[0]), rew_success=float(m.get("success", torch.zeros(1))[0]))
        self.max_stage = max([self.max_stage] + [k for k in range(1, 11) if float(m.get(f"stage{k}", torch.zeros(1))[0])])
        info["max_stage"], info["n_stages"] = self.max_stage, self.n_stages
        return obs, float(r[0]), term, trunc, info


def run_reward(model_path):
    run = os.path.basename(os.path.dirname(model_path))
    cfg = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(model_path))), "logs", run, "config.json")
    return json.load(open(cfg)).get("reward", "default") if os.path.exists(cfg) else "default"


def evaluate(model_path, stats=None, episodes=20, deterministic=True, video=None, reward=None):
    stats = stats or model_path.replace("/models/", "/vec_norm_stats/").replace(".zip", ".pkl")
    reward = reward or run_reward(model_path)
    make = SoFetchEnv if reward == "default" else (lambda: ScoredBy(SoFetchEnv(), reward))
    venv = VecNormalize.load(stats, DummyVecEnv([make]))
    venv.training, venv.norm_reward = False, False
    renderer = None
    if video:   # mujoco.Renderer directly (as so_arm_warp.play): needs offscreen GL, e.g. MUJOCO_GL=egl on Kaggle
        try:
            import mujoco
            env = venv.venv.envs[0].unwrapped
            renderer = mujoco.Renderer(env.model, 480, 640)
            cam = mujoco.MjvCamera(); cam.lookat[:] = [0.0, -0.2, 0.05]
            cam.distance, cam.azimuth, cam.elevation = 0.95, 120.0, -35.0
        except Exception as e:
            print("Offscreen rendering unavailable, evaluating without video:", type(e).__name__, e)
            renderer = None
    model = PPO.load(model_path, device="cpu")
    grasps = succ = 0
    rets, frames, stages = [], [], []
    for _ in range(episodes):
        obs, ret, g, s = venv.reset(), 0.0, False, False
        for _ in range(venv.get_attr("MAX_TIMESTEPS")[0]):
            a, _ = model.predict(obs, deterministic=deterministic)
            obs, _, done, info = venv.step(a)
            ret += float(venv.get_original_reward()[0])
            g |= info[0].get("rew_grasp", 0) > 0
            s |= info[0].get("rew_success", 0) > 0
            if renderer is not None:
                renderer.update_scene(env.data, camera=cam)
                frames.append(renderer.render())
            top, n_stages = info[0].get("max_stage"), info[0].get("n_stages", 6)
            if done[0]:
                break
        grasps += g; succ += s; rets.append(ret)
        if top is not None:
            stages.append(top)
    print(f"{os.path.basename(model_path)} on CPU SoFetchEnv, reward '{reward}' "
          f"({'deterministic' if deterministic else 'sampled'}): "
          f"grasp {grasps}/{episodes}, success {succ}/{episodes}, mean return {np.mean(rets):+.2f}")
    if stages:
        print("   episodes reaching stage " + ", ".join(f"{k}: {sum(x >= k for x in stages)}" for k in range(1, n_stages + 1)))
    if renderer is not None and frames:
        import imageio
        imageio.mimsave(video, frames, fps=25)   # 20 substeps x 2 ms = 40 ms per step
        print("Wrote", video)
    out = dict(grasp_rate=grasps / episodes, success_rate=succ / episodes, mean_return=float(np.mean(rets)))
    if stages:
        out["stage_rates"] = [sum(x >= k for x in stages) / episodes for k in range(1, n_stages + 1)]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--stats", default=None)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--sampled", action="store_true", help="sample actions instead of the most likely one")
    p.add_argument("--video", default=None)
    p.add_argument("--reward", default=None, choices=sorted(REWARDS), help="default: the run's config.json")
    a = p.parse_args()
    evaluate(a.model, a.stats, a.episodes, not a.sampled, a.video, a.reward)


if __name__ == "__main__":
    main()
