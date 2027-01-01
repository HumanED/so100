"""The "staged" reward (so_arm_warp/rewards.py): a scripted pick-and-place climbs stages 1-8 in order, in SoFetchEnv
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
        first.update({k: t for k in range(1, 9) if m[f"stage{k}"][0] > 0})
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
    assert sorted(first) == [1, 2, 3, 4, 5, 6, 7, 8]
    assert all(first[k] <= first[k + 1] for k in range(1, 8))
    assert len(plan) <= REWARDS["staged"].episode_length
    assert rewards[-1] == pytest.approx(22.0)                      # put down, released, upright
    # no big dips on the way up to "over the goal" (the script's arm sags carrying 6-7 cm high and drifts back out of
    # the 3 cm goal circle before lowering the cube 2.8 cm from the goal, so stage 7 is lost there for a few steps)
    assert np.all(np.diff(rewards[:first[7] + 1]) > -0.3)
    assert rewards.min() > -0.1 and rewards.max() <= 22                # barely nudges the cube before gripping


def test_closing_on_nothing_is_not_a_grasp():
    env, fn = cpu_env()
    plan, _ = pick_place_plan(env)
    obj = env.model.joint("object:joint").qposadr[0]
    def away(t, e):                                               # cube moved off before the jaws reach it
        if t == 0:
            e.data.qpos[obj:obj + 2] = [0.0, -0.35]
    _, first = run(env, fn, plan, away)
    assert 3 not in first and 8 not in first


def test_pushing_the_cube_onto_the_goal_is_not_success():
    env, fn = cpu_env()
    obj = env.model.joint("object:joint").qposadr[0]
    env.data.qpos[obj:obj + 3] = [-0.2, -0.25, 0.02]              # cube already on the goal, never carried
    mujoco.mj_forward(env.model, env.data)
    hold = [np.r_[env.data.qpos[[env.model.joint(n).qposadr[0] for n in
                                 ("robot_Rotation", "robot_Pitch", "robot_Elbow", "robot_Wrist_Pitch", "robot_Wrist_Roll")]], 0.8]] * 30
    _, first = run(env, fn, hold)
    assert 8 not in first


def test_dropping_the_cube_mid_carry_loses_the_stage():
    env, fn = cpu_env()
    plan, _ = pick_place_plan(env)
    plan = [c.copy() for c in plan]
    for c in plan[70:]:
        c[5] = 0.8                                                # jaws open half way through the carry
    rewards, first = run(env, fn, plan)
    assert 5 in first and 8 not in first
    assert rewards[-1] < 5


def test_tipping_the_cube_on_an_edge_is_not_lifting():
    """The trained v7 policy "lifted" by gripping the cube tipped ~30 deg with one edge on the floor (centre 7.3 mm up)."""
    from types import SimpleNamespace
    tilt = np.radians(30)
    def stages(raise_by, tip_low=0.05):
        centre_z = 0.02 * (np.cos(tilt) + np.sin(tilt)) + raise_by        # edge on the floor when raise_by = 0
        cube = torch.tensor([[0.18, -0.20, centre_z]], dtype=torch.float64)
        quat = torch.tensor([[np.cos(tilt / 2), np.sin(tilt / 2), 0, 0]], dtype=torch.float64)   # about x
        t = lambda v: torch.tensor([v], dtype=torch.float64)
        env = SimpleNamespace(num_envs=1, device=torch.device("cpu"), cube_pos=cube, cube_quat=quat,
                              jaw_bottom=cube + t([-0.0195, 0, 0]), jaw_top=cube + t([0.0195, 0, 0]),   # squeezing along x
                              jaw_pos=cube + t([-0.0195, 0, 0.015]), goal=t([-0.2, -0.25, 0.02]),
                              arm_servo_error=torch.zeros(1, 5, dtype=torch.float64), tip_low=t(tip_low))
        fn = REWARDS["staged"](env)
        _, m = fn()
        assert m["stage3"][0] == 1                                         # it is a grip
        return bool(m["stage4"][0]), bool(m["stage5"][0])
    assert stages(0.0) == (False, False)      # tipped, edge down: centre 7.3 mm up, lowest corner on the floor
    assert stages(0.006) == (True, False)     # the whole cube 6 mm up
    assert stages(0.04) == (True, True)       # 4 cm up
    # v8 on exact physics: cube squeezed up between jaws whose tips stay pressed on the floor -> not lifted
    assert stages(0.04, tip_low=0.0) == (False, False)


def test_a_low_carry_is_not_carrying():
    """v12 touched 3 cm once, then dragged the cube at ~4 mm to the goal: halfway and over the goal need 4 cm now."""
    from types import SimpleNamespace
    t = lambda v: torch.tensor([v], dtype=torch.float64)
    def stage(xy, height, carried=0.0):
        cube = t([xy[0], xy[1], 0.02 + height])                             # upright, lowest face `height` up
        env = SimpleNamespace(num_envs=1, device=torch.device("cpu"), cube_pos=cube,
                              cube_quat=t([1.0, 0, 0, 0]), jaw_bottom=cube + t([-0.0195, 0, 0]),
                              jaw_top=cube + t([0.0195, 0, 0]), jaw_pos=cube + t([-0.0195, 0, 0.015]),
                              goal=t([-0.2, -0.25, 0.02]), arm_servo_error=torch.zeros(1, 5, dtype=torch.float64),
                              tip_low=t(height + 0.01))
        fn = REWARDS["staged"](env)
        fn.reset(torch.ones(1, dtype=torch.bool))
        fn.state["gripped"][:], fn.state["lifted"][:], fn.state["carried"][:] = 1.0, 1.0, carried
        r, m = fn()
        return max(k for k in range(1, 9) if fn.state[f"seen{k}"][0] > 0), float(r[0])
    past_half, at_goal = (-0.1, -0.24), (-0.2, -0.25)
    assert stage(past_half, 0.01)[0] == 4                 # lifted once, now dragged low: only "off floor"
    assert stage(past_half, 0.035)[0] == 5                # 3.5 cm: lifted, not yet carry height
    assert stage(past_half, 0.05)[0] == 6
    assert stage(at_goal, 0.01)[0] == 4                   # arriving over the goal low isn't the carry stage
    assert stage(at_goal, 0.05)[0] == 7
    assert stage(at_goal, 0.01, carried=1.0)[0] == 7      # but once there high, lowering it keeps stage 7
    assert stage(past_half, 0.032)[1] < stage(past_half, 0.038)[1] < stage(past_half, 0.045)[1]   # height pays


def test_warp_physics_pick_place():
    """Same script in FetchWarpEnv (original_20it, the training physics), on CPU: task settings applied, all stages."""
    pytest.importorskip("mujoco_warp")
    from so_arm_warp.env import FetchWarpEnv
    from so_arm_warp.physics import PhysicsConfig
    env = FetchWarpEnv(2, PhysicsConfig(case="original_20it"), reward="staged", device="cpu", start_frac=0.0)
    assert env.episode_length == 200
    env.reset()
    np.testing.assert_allclose(env.cube_pos[:, :2].numpy(), [[0.18, -0.20]] * 2, atol=1e-5)
    np.testing.assert_allclose(env.goal.numpy(), [[-0.2, -0.25, 0.02]] * 2)
    cpu, _ = cpu_env()
    plan, _ = pick_place_plan(cpu)
    first, ret = {}, 0.0
    for t, ctrl in enumerate(plan):
        a = torch.as_tensor((ctrl - env._center.numpy()) / env._half.numpy(), dtype=torch.float32)
        _, r, done, info = env.step(a.repeat(2, 1))
        m = env.last_metrics
        first.update({k: t for k in range(1, 9) if m[f"stage{k}"][0] > 0})
        ret = float(r[0])
        if done.any():                                                     # putting it down ends the episode
            break
    print("Warp: first reached at step:", first, "final reward", ret)
    assert sorted(first) == [1, 2, 3, 4, 5, 6, 7, 8] and done.all() and t == first[8]
    assert not info["timeout"].any()                                       # a success, not a time-out
    assert ret == pytest.approx(22.0 * (1 + 200 - (t + 1)), abs=1e-2)      # 22 now + 22 for each step left


def test_scripted_starts():
    """Reward.start_frac: episodes start from the scripted run's states (tools/make_start_states.py) with the reward's
    latches set; in Warp's exact physics a gripped, lifted state held still stays gripped and off the floor."""
    pytest.importorskip("mujoco_warp")
    from so_arm_warp.env import FetchWarpEnv
    from so_arm_warp.physics import PhysicsConfig
    n = 8
    env = FetchWarpEnv(n, PhysicsConfig(case="original"), reward="staged", device="cpu", start_frac=1.0)
    b = {k: v.numpy() for k, v in env._bank.items()}
    env.reset()
    assert env.scripted.all()
    row = [int(np.abs(b["qpos"] - q).sum(1).argmin()) for q in env.qpos.numpy()]
    np.testing.assert_allclose(env.qpos.numpy(), b["qpos"][row], atol=1e-6)
    np.testing.assert_allclose(env.obs[:, 19:22].numpy(), b["sites"][row, 0], atol=1e-6)   # observed jaw_site
    np.testing.assert_allclose(env.reward_fn.state["lifted"].numpy(), b["state_lifted"][row])
    assert (b["state_carried"] == 0).all()                                 # no free "put it down at the goal" states
    assert set(b["weight"][(b["stage"] >= 3) & (b["stage"] <= 5)]) == {2.0}
    lifted = np.flatnonzero(b["state_lifted"] > 0)
    idx = torch.as_tensor(lifted[np.linspace(0, len(lifted) - 1, n).astype(int)])  # spread over lift, carry, lower
    env.qpos[:], env.qvel[:], env.ctrl[:] = env._bank["qpos"][idx], env._bank["qvel"][idx], env._bank["ctrl"][idx]
    env._jaw_r[:] = env._bank["sites"][idx, 0]
    env.reward_fn.reset(torch.ones(n, dtype=torch.bool))
    for k in ("gripped", "lifted", "carried"):
        env.reward_fn.state[k][:] = env._bank["state_" + k][idx]
    a = (env._bank["ctrl"][idx] - env._center) / env._half                 # hold the recorded command
    for _ in range(10):
        _, r, done, _ = env.step(a)
    print("held scripted states, reward:", r.numpy().round(2), "cube z:", env.cube_pos[:, 2].numpy().round(3))
    assert not done.any()
    assert (r.numpy() >= 6).all()                                          # still gripped and off the floor (stage >= 4)
    plain = FetchWarpEnv(n, PhysicsConfig(case="original_20it"), reward="staged", device="cpu", start_frac=0.0)
    plain.reset()
    assert not plain.scripted.any() and plain._bank is None


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print(name, "OK")
