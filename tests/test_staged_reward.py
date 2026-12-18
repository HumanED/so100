"""The "staged" reward (so_arm_warp/rewards.py): a scripted pick-and-place climbs stages 1-7 in order, in SoFetchEnv
and in the Warp training physics; shortcuts (closing on nothing, pushing the cube to the goal, dropping it) don't pay.

    python tests/test_staged_reward.py        (or: pytest tests/)
"""
import os
import sys

import mujoco
import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
from so_arm_rl.envs.fetch.so_arm_fetch_env import SoFetchEnv  # noqa: E402
from so_arm_warp.rewards import REWARDS, SoFetchEnvView, apply_task  # noqa: E402
from pick_place_script import pick_place_plan  # noqa: E402


def cpu_env():
    env = SoFetchEnv()
    apply_task(env, "staged")
    env.reset(seed=0)
    fn = REWARDS["staged"](SoFetchEnvView(env))
    fn.reset(torch.ones(1, dtype=torch.bool))
    return env, fn


def run(env, fn, plan, edit=None):
    """Steps the plan; edit(t, env) may change the state first. Returns rewards and the step each stage was first reached."""
    rewards, first = [], {}
    for t, ctrl in enumerate(plan):
        if edit:
            edit(t, env)
        env.data.ctrl[:] = ctrl
        mujoco.mj_step(env.model, env.data, nstep=env.N_SUBSTEPS)
        r, m = fn()
        rewards.append(float(r[0]))
        first.update({k: t for k in range(1, 8) if m[f"stage{k}"][0] > 0})
    return np.array(rewards), first


def test_task_settings():
    env, _ = cpu_env()
    obj = env.model.joint("object:joint").qposadr[0]
    assert env.MAX_TIMESTEPS == 200
    np.testing.assert_allclose(env.data.qpos[obj:obj + 2], [0.18, -0.20], atol=1e-3)
    np.testing.assert_allclose(env.goal, [-0.2, -0.25, 0.02])


def test_scripted_pick_place_climbs_every_stage():
    env, fn = cpu_env()
    plan, _ = pick_place_plan(env)
    rewards, first = run(env, fn, plan)
    print("first reached at step:", first, "final reward", rewards[-1])
    assert sorted(first) == [1, 2, 3, 4, 5, 6, 7]
    assert all(first[k] <= first[k + 1] for k in range(1, 7))
    assert len(plan) <= REWARDS["staged"].episode_length
    assert rewards[-1] == pytest.approx(18.0)                      # put down, released, upright
    assert np.all(np.diff(rewards) > -0.3)                        # no big dips along a clean pick-and-place
    assert rewards.min() > -0.1 and rewards.max() <= 18                # barely nudges the cube before gripping


def test_closing_on_nothing_is_not_a_grasp():
    env, fn = cpu_env()
    plan, _ = pick_place_plan(env)
    obj = env.model.joint("object:joint").qposadr[0]
    def away(t, e):                                               # cube moved off before the jaws reach it
        if t == 0:
            e.data.qpos[obj:obj + 2] = [0.0, -0.35]
    _, first = run(env, fn, plan, away)
    assert 3 not in first and 7 not in first


def test_pushing_the_cube_onto_the_goal_is_not_success():
    env, fn = cpu_env()
    obj = env.model.joint("object:joint").qposadr[0]
    env.data.qpos[obj:obj + 3] = [-0.2, -0.25, 0.02]              # cube already on the goal, never carried
    mujoco.mj_forward(env.model, env.data)
    hold = [np.r_[env.data.qpos[[env.model.joint(n).qposadr[0] for n in
                                 ("robot_Rotation", "robot_Pitch", "robot_Elbow", "robot_Wrist_Pitch", "robot_Wrist_Roll")]], 0.8]] * 30
    _, first = run(env, fn, hold)
    assert 7 not in first


def test_dropping_the_cube_mid_carry_loses_the_stage():
    env, fn = cpu_env()
    plan, _ = pick_place_plan(env)
    plan = [c.copy() for c in plan]
    for c in plan[70:]:
        c[5] = 0.8                                                # jaws open half way through the carry
    rewards, first = run(env, fn, plan)
    assert 5 in first and 7 not in first
    assert rewards[-1] < 5


def test_warp_physics_pick_place():
    """Same script in FetchWarpEnv (original_20it, the training physics), on CPU: task settings applied, all stages."""
    pytest.importorskip("mujoco_warp")
    from so_arm_warp.env import FetchWarpEnv
    from so_arm_warp.physics import PhysicsConfig
    env = FetchWarpEnv(2, PhysicsConfig(case="original_20it"), reward="staged", device="cpu")
    assert env.episode_length == 200
    env.reset()
    np.testing.assert_allclose(env.cube_pos[:, :2].numpy(), [[0.18, -0.20]] * 2, atol=1e-5)
    np.testing.assert_allclose(env.goal.numpy(), [[-0.2, -0.25, 0.02]] * 2)
    cpu, _ = cpu_env()
    plan, _ = pick_place_plan(cpu)
    first, ret = {}, 0.0
    for t, ctrl in enumerate(plan):
        a = torch.as_tensor((ctrl - env._center.numpy()) / env._half.numpy(), dtype=torch.float32)
        _, r, done, _ = env.step(a.repeat(2, 1))
        assert not done.any()
        m = env.last_metrics
        first.update({k: t for k in range(1, 8) if m[f"stage{k}"][0] > 0})
        ret = float(r[0])
    print("Warp: first reached at step:", first, "final reward", ret)
    assert sorted(first) == [1, 2, 3, 4, 5, 6, 7]
    assert ret == pytest.approx(18.0, abs=1e-4)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print(name, "OK")
