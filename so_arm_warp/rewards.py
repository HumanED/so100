"""
Reward functions for the Warp training env. Pick one with `--reward NAME` (or `reward=` in the Kaggle notebook).

To try your own: subclass Reward (or DefaultReward), decorate it with @register("your_name"), and fill in
__call__. Everything is a torch tensor with one entry per env, on the GPU. Useful inputs (all (N, 3) unless noted):

    env.cube_pos      cube centre             env.jaw_pos       jaw_site (same point SoFetchEnv uses)
    env.jaw_top       jaw_top_site (inner edge of the moving jaw)
    env.jaw_bottom    jaw_bottom_site (inner edge of the fixed jaw)
    env.pad_mid       midpoint between the two jaws' finger pads
    env.goal          target position
    env.obs           the 31-value observation (N, 31), same layout as SoFetchEnv._get_obs
    env.t             step within the episode (N,)
    env.qpos/qvel     raw MuJoCo state views (N, nq) / (N, nv)

    env.cube_quat     cube orientation (N, 4), w x y z
    env.arm_servo_error   arm joints' position command minus actual angle (N, 5), rad
    env.tip_low       lowest point of the two fingertip pads above the floor (N,)

Per-episode state (e.g. "bonus already paid") goes in `state_init`; it's reset automatically when an episode ends.
`metrics` returned by __call__ are summed per episode and logged; "grasp" and "success" become grasp/success rates,
and "stage1", "stage2", ... (if returned, 1 on the step a stage is first reached) become per-stage rates.

A reward can also change the task by setting `episode_length`, `cube_start` and `goal` (see Reward). The Warp env,
the SB3 adapter and eval_sb3.py all apply them, so a policy is trained and evaluated on the same task.
"""
from typing import Dict, Optional, Tuple

import torch

REWARDS: Dict[str, type] = {}


def register(name: str):
    def deco(cls):
        REWARDS[name] = cls
        return cls
    return deco


class Reward:
    state_init: Dict[str, float] = {}
    # Task settings; None keeps SoFetchEnv's standard task (100 steps of 40 ms, cube at (0.25, -0.25), goal (-0.2, -0.25, 0.1))
    episode_length: Optional[int] = None
    cube_start: Optional[Tuple[float, float]] = None     # cube centre x, y at reset (it rests on the floor)
    goal: Optional[Tuple[float, float, float]] = None    # fixed goal position
    # Scripted starts: FetchWarpEnv starts this fraction of episodes from a random state of so_arm_warp/start_states/
    # <start_states> (made by tools/make_start_states.py), with state_init's keys set to the bank's "state_<key>".
    start_states: Optional[str] = None
    start_frac: float = 0.0
    # > 0: FetchWarpEnv ends the episode at metrics["success"] and adds this x the steps left (what staying at success
    # for the rest of the episode would have paid), so success needn't be held still until the time limit.
    success_hold_value: float = 0.0

    def __init__(self, env):
        self.env = env
        self.state = {k: torch.full((env.num_envs,), float(v), device=env.device) for k, v in self.state_init.items()}

    def reset(self, mask: torch.Tensor) -> None:
        for k, v in self.state_init.items():
            self.state[k][mask] = v

    def __call__(self) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        raise NotImplementedError


@register("default")
class DefaultReward(Reward):
    """Same as SoFetchEnv._compute_reward (so_arm_rl): 0.5 x jaw-to-cube distance + 0.5 x cube-to-goal distance
    (both negative), plus how far the jaws are opened beyond the cube's width, plus a once-per-episode +20 when the
    jaw centre is within 3 cm of the cube with the jaws at least 4 cm open, and a once-per-episode +30 when the cube
    is within 2 cm of the goal. tests/test_warp_reward.py checks it matches SoFetchEnv step by step."""
    state_init = {"grasp_avail": 1.0, "target_avail": 1.0}
    grasp_bonus, target_bonus = 20.0, 30.0
    object_width = 0.02
    grasp_distance, grasp_min_open, target_distance = 0.03, 0.04, 0.02

    def __call__(self):
        e, st = self.env, self.state
        rew_jaw = -torch.linalg.norm(e.cube_pos - e.jaw_pos, dim=-1)
        rew_tgt = -torch.linalg.norm(e.cube_pos - e.goal, dim=-1)
        width = torch.linalg.norm(e.jaw_top - e.jaw_bottom, dim=-1)
        rew_open = torch.clamp(width - self.object_width, min=0)
        reward = 0.5 * rew_jaw + 0.5 * rew_tgt + rew_open
        grasped = (st["grasp_avail"] > 0) & (-rew_jaw < self.grasp_distance) & (width >= self.grasp_min_open)
        success = (st["target_avail"] > 0) & (-rew_tgt < self.target_distance)
        reward = reward + self.grasp_bonus * grasped + self.target_bonus * success
        st["grasp_avail"] = st["grasp_avail"] * (~grasped)
        st["target_avail"] = st["target_avail"] * (~success)
        return reward, {"grasp": grasped.float(), "success": success.float(), "rew_jaw_center_to_object": rew_jaw,
                        "rew_object_to_target": rew_tgt, "rew_jaw_open": rew_open}


@register("legacy")
class LegacyReward(Reward):
    """The pre-PPO7 SoFetchEnv reward, for comparison: two-stage shaping (0.75/0.25 before the grasp bonus is paid,
    0.25/0.75 after), +20 when the cube centre is within 4 mm of jaw_site, +30 within 2 mm of the goal. Bonuses are
    re-armed every episode. The 4 mm grasp can't be met without the cube penetrating the fixed jaw."""
    state_init = {"grasp_avail": 1.0, "target_avail": 1.0}

    def __call__(self):
        e, st = self.env, self.state
        rew_jaw = -torch.linalg.norm(e.cube_pos - e.jaw_pos, dim=-1)
        rew_tgt = -torch.linalg.norm(e.cube_pos - e.goal, dim=-1)
        pre = st["grasp_avail"] > 0
        grasped = pre & (-rew_jaw < 0.004)
        success = (st["target_avail"] > 0) & (-rew_tgt < 0.002)
        reward = torch.where(pre, 0.75 * rew_jaw + 0.25 * rew_tgt, 0.25 * rew_jaw + 0.75 * rew_tgt)
        reward = reward + 20.0 * grasped + 30.0 * success
        st["grasp_avail"] = st["grasp_avail"] * (~grasped)
        st["target_avail"] = st["target_avail"] * (~success)
        return reward, {"grasp": grasped.float(), "success": success.float(),
                        "rew_jaw_center_to_object": rew_jaw, "rew_object_to_target": rew_tgt}


def quat_to_axes(q: torch.Tensor) -> torch.Tensor:
    """(N, 4) w x y z quaternions -> (N, 3, 3) rotation matrices; column i is the body's i-th axis in world frame."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


@register("staged")
class StagedReward(Reward):
    """Pick and place in eight stages. Each step pays the value of the highest stage whose condition holds right now
    (STAGE_VALUES: 0, 1, 3, 4, 6, 9, 12, 16, 22) + progress towards the next stage (0..1). The gaps grow towards the end,
    so each later stage pays clearly more than staying put in the one before (holding the cube on the floor pays ~4-5,
    getting it 5 mm up 6). Stages are checked against the current state, so dropping the cube drops the reward.
    Until the first grip, pushing the cube away from its start costs up to 1. While gripping on the floor (stage 3),
    half the progress is for not pressing the arm joints against something (command past the actual angle), so
    letting off is rewarded but gripping never pays less than straddling the cube.
    Distances to the gripper are measured from jaw_site, on the fixed jaw, so opening the jaws doesn't move it.
    Lift height is the lower of the cube's lowest corner and the fingertips' lowest point, so neither tipping the cube
    on an edge nor squeezing it up between jaws pressed on the floor counts as lifting.

      0 -> 1  reach        the cube is within 4 cm of jaw_site               progress: closer (70%) + jaws open (30%)
      1 -> 2  line up      jaws parallel to a pair of cube faces (within ~25 deg), open wider than the cube, cube
                           centred between them (1.5 cm)                     progress: turn parallel + open + centre
      2 -> 3  grip         jaws squeezing the cube: gap 3.3-4.05 cm (the 4 cm cube stops them at ~3.85 when
                           squeezed), still parallel and centred             progress: centre + close
      3 -> 4  off floor    gripped, cube and fingertips 5 mm up    progress: height (per 5 mm) + not pressing
      4 -> 5  lift         gripped, cube and fingertips 3 cm up              progress: height (per 3 cm)
      5 -> 6  halfway      gripped and 4 cm up now (carry height; lower is fine once it was over the goal), cube
                           past half the start-to-goal distance
                                                   progress: height up to 6 cm (50%) + distance carried (50%, linear)
      6 -> 7  carry        gripped, cube within 3 cm of the goal (x, y), and 4 cm up when it first gets there (it may
                           then lower it)                                    progress: closer (linear)
      7 -> 8  put down     carried, then released (no longer squeezing), cube on the floor at the goal and upright
                           (a face flat on the floor)                        progress (in 7): lower it

    Task: the cube starts at (0.18, -0.20), 24 cm from the base axis, because at the standard start (32 cm) the jaws
    can't reach around it parallel to its faces. The goal is on the floor at (-0.2, -0.25), since the cube is put
    down. Episodes are 200 steps (8 s); a scripted pick-and-place takes ~115. tests/test_staged_reward.py runs that
    script and checks the stages are reached in order. Train with a small entropy bonus (train_sb3 --ent-coef 0.005).

    History (40-min focus runs on 2x T4; details in the PR):
      v1  stalled at line-up (~5%): stage 1 could be maxed hovering off-centre  -> centring in stage-1 progress, +1 for
          lining up, 25 deg parallel (v2)
      v2  parked with the jaws shut 3.8 cm away: "near" used the jaw midpoint, which swings out as the jaw opens
          -> distances from jaw_site, open jaws pay on approach, push penalty (v3)
      v3  "gripped" ~100% by straddling the cube at 4.1-4.4 cm without squeezing -> grip needs <= 4.05 cm (v4)
      v4  squeezed ~100% but pressed the shoulder 1.5 rad into the floor, so small moves did nothing -> pressing
          penalty (v5), which also charged ordinary fast moves and stopped it reaching; only while holding (v6)
      v6  pressing penalty only while holding: it then straddled the cube at 4.33 cm instead of squeezing (grip
          minus the penalty paid less than straddling) and still pressed the shoulder 3.7 rad; 50-70% grip, no lift
      v7  holding on the floor paid ~4/step against ~5 for a 3 cm lift: new "off floor" stage at 5 mm, growing stage
          values, and the pressing penalty replaced by "not pressing" progress inside stage 3
      v7 resumed from v4: ~99% "off floor" by tipping the cube ~30 deg in the jaws with one edge still on the floor
          (the centre rises 2 cm x (cos 30 + sin 30 - 1) = 7.3 mm) -> height is the lowest corner (v8)
      v8  passed off-floor in Warp's 20-iteration physics with a grip that leaves a corner down in exact physics; on
          `original` physics (resumed) ~99% "lifted" 3 cm, but by squeezing the cube up between jaws pressed on the
          floor (fixed jaw tip on the floor at 200-400 N, gripper never rising) -> lift height also counts the
          fingertips, and carrying gets a halfway stage with linear progress (v9). Train on `original` physics.
      v9  resumed from v8: fingertips came off the floor in up to 12% of episodes, then it fell back to holding the cube on
          the floor. Found then: in Warp a firm squeeze reads 3.28-3.33 cm, so the 3.3 cm "gripped" floor flickered and
          only a light squeeze (too light to lift without the floor) was reliably paid -> floor 2.9 cm, and a quarter of
          episodes start part-way through the scripted pick-and-place (start_frac) so a real lift is experienced (v10). v10 resumed from v9 for 40 min: still held the cube on the floor, and from a scripted lifted or
          carrying state it went straight back to its floor grip -> half the episodes start scripted, trained from scratch
          (v11).
      v11 from scratch: the bank's last states (cube over the goal, "carried" already latched) paid ~4400 for just
          opening the jaws, against ~800 for a real grip; it learned to open the jaws wide everywhere and never reach
          -> bank stops before the cube is over the goal, squeeze / lift states sampled 2x, and putting the cube down
          ends the episode with a lump sum instead of 22 per step for idling (v12).
      v12 from scratch, then resumed (~380M steps, 4096-8192 envs): grip ~99.7%, off floor up to 99.6%, but 3 cm lifts
          < 1%. From scripted in-air states it dropped the cube to ~4 mm at once and swung it to the goal in ~5 steps
          (~4300 per episode): once lifted, a low drag paid the full carry -> the halfway and carry stages need the cube
          4 cm up now, stage-5 progress pays height up to 6 cm, and the scripted run lifts 8 cm (carries at 6-7) (v13)."""
    episode_length = 200
    cube_start = (0.18, -0.20)
    goal = (-0.2, -0.25, 0.02)
    start_states = "staged.npz"   # the scripted pick-and-place, descent to lowering (tools/make_start_states.py)
    start_frac = 0.5              # of training episodes start part-way through it; left out of the stage rates
    success_hold_value = 22.0     # putting it down ends the episode with 22 x the steps left (= staying placed)
    N_STAGES = 8
    STAGE_VALUES = (0.0, 1.0, 3.0, 4.0, 6.0, 9.0, 12.0, 16.0, 22.0)
    state_init = {"gripped": 0.0, "lifted": 0.0, "carried": 0.0, **{f"seen{k}": 0.0 for k in range(1, 9)}}

    half = 0.02            # half the cube's 4 cm width
    near = 0.04            # cube centre to jaw_site (~2.5 cm when gripped)
    centred = 0.01         # cube centre off the jaws' midpoint along the closing direction
    parallel = 0.90        # |closing direction . a cube axis| (cos 25 deg); 1 = exactly parallel
    open_gap = 0.045       # jaws open wider than the cube
    gripped_gap = 0.029    # a firm squeeze reads ~3.8 cm in CPU MuJoCo but 3.28-3.33 cm in Warp (its mesh contacts let the
                           # pads sink ~2.5 mm into the cube); empty jaws close to 2.5 cm (command 0) or 1.8 cm (fully)
    squeeze_gap = 0.0405   # at most this gap counts as gripping; 4.1-4.4 cm just straddles the cube without force
    off_floor = 0.005      # first lift milestone: a gripped cube resting on the floor has its lowest corner within ~1 mm
    lift = 0.03
    carry_height = 0.04    # halfway / over the goal need the cube this high now (v12 dragged it at ~4 mm)
    carry_target = 0.06    # stage-5 progress: height from `lift` up to this
    over_goal = 0.03
    on_floor = 0.005
    upright = 0.97
    push_penalty = 5.0     # per metre the cube is pushed (x, y) from its start before the first grip; 6 cm -> -0.3
    press_free = 0.15      # rad of arm servo error allowed per joint (the scripted pick-and-place stays under ~0.3)
    press_scale = 3.0      # rad of servo error beyond that (summed over the arm joints) that cancels stage 3's
                           # "not pressing" progress; v4 / v6 pressed ~2-4 rad

    def __call__(self):
        e, st = self.env, self.state
        cube, top, bottom = e.cube_pos, e.jaw_top, e.jaw_bottom
        gap = top - bottom
        width = torch.linalg.norm(gap, dim=-1)
        closing = gap / width.clamp(min=1e-6)[:, None]
        rel = cube - 0.5 * (top + bottom)
        dist = torch.linalg.norm(cube - e.jaw_pos, dim=-1)   # jaw_site: fixed jaw, doesn't move as the jaws open
        off_centre = (rel * closing).sum(-1).abs()
        axes = quat_to_axes(e.cube_quat)
        align = (axes * closing[:, :, None]).sum(1).abs().amax(-1)
        flat = axes[:, 2, :].abs().amax(-1)              # 1 when a cube face is flat on the floor
        cube_low = cube[:, 2] - self.half * axes[:, 2, :].abs().sum(-1)   # lowest corner above the floor; 0 at rest
        height = torch.minimum(cube_low, e.tip_low)    # lift height: the cube and the fingertips both off the floor
        to_goal = torch.linalg.norm(cube[:, :2] - e.goal[:, :2], dim=-1)
        start = torch.tensor(self.cube_start, device=cube.device, dtype=cube.dtype)
        trip = torch.linalg.norm(start - e.goal[:, :2], dim=-1)     # start-to-goal distance (x, y), 38 cm by default

        near = dist < self.near
        lined_up = near & (align > self.parallel) & (off_centre < 1.5 * self.centred)
        ready = lined_up & (width > self.squeeze_gap)
        gripped = lined_up & (off_centre < self.centred) & (width > self.gripped_gap) & (width <= self.squeeze_gap)
        st["gripped"] = torch.maximum(st["gripped"], gripped.float())
        up = gripped & (height > self.off_floor)
        lifted = gripped & (height > self.lift)
        st["lifted"] = torch.maximum(st["lifted"], lifted.float())
        high = gripped & (height > self.carry_height)
        halfway = gripped & (high | (st["carried"] > 0)) & (st["lifted"] > 0) & (to_goal < 0.5 * trip)
        over = gripped & (st["lifted"] > 0) & (to_goal < self.over_goal) & (high | (st["carried"] > 0))  # then lower
        st["carried"] = torch.maximum(st["carried"], over.float())
        placed = ((st["carried"] > 0) & ~gripped & (width > self.squeeze_gap) & (to_goal < self.over_goal)
                  & (cube_low < self.on_floor) & (flat > self.upright))

        c = lambda x: x.clamp(0, 1)
        pressing = (e.arm_servo_error.abs() - self.press_free).clamp(min=0).sum(-1)
        opened = c((width - 0.02) / (self.open_gap + 0.005 - 0.02))
        progress = [
            0.7 * (1 - torch.tanh(dist / 0.2)) + 0.3 * opened,                                     # 0: reach
            (c((align - 0.7) / (self.parallel - 0.7)) + opened                                     # 1: line up
             + c((0.04 - off_centre) / (0.04 - 1.5 * self.centred))) / 3,
            0.5 * c((self.near - dist) / 0.015) + 0.5 * c((0.057 - width) / (0.057 - self.squeeze_gap)),  # 2: grip
            0.5 * c(height / self.off_floor) + 0.5 * (1 - c(pressing / self.press_scale)),          # 3: off floor
            c(height / self.lift),                                                                 # 4: lift
            0.5 * c((height - self.lift) / (self.carry_target - self.lift))                        # 5: up, to halfway
            + 0.5 * c((trip - to_goal) / (0.5 * trip)),
            c((0.5 * trip - to_goal) / (0.5 * trip - self.over_goal)),                             # 6: to the goal
            1 - c(cube_low / self.lift),                                                           # 7: lower
            torch.zeros_like(dist)]                                                                # 8: done
        stage = torch.zeros_like(dist, dtype=torch.long)
        for k, cond in enumerate((near, ready, gripped, up, lifted, halfway, over, placed), start=1):
            stage = torch.where(cond, torch.full_like(stage, k), stage)
        values = torch.tensor(self.STAGE_VALUES, device=cube.device, dtype=cube.dtype)
        reward = values[stage] + torch.stack(progress, 1).gather(1, stage[:, None])[:, 0]
        pushed = torch.linalg.norm(cube[:, :2] - start, dim=-1)
        reward = reward - (st["gripped"] == 0) * (self.push_penalty * pushed).clamp(max=1.0)

        metrics = {}
        for k in range(1, self.N_STAGES + 1):
            first = (stage >= k) & (st[f"seen{k}"] == 0)
            st[f"seen{k}"] = torch.maximum(st[f"seen{k}"], first.float())
            metrics[f"stage{k}"] = first.float()
        metrics["grasp"], metrics["success"] = metrics["stage3"], metrics[f"stage{self.N_STAGES}"]
        metrics["rew_jaw_center_to_object"], metrics["rew_object_to_target"] = -dist, -torch.linalg.norm(cube - e.goal, dim=-1)
        return reward, metrics


class SoFetchEnvView:
    """A CPU SoFetchEnv's state with the attributes a Reward reads (one env), so a reward can score SoFetchEnv
    episodes: eval_sb3.py uses it for rewards that have no SoFetchEnv version, and tests use it."""

    def __init__(self, env):
        self.e, self.num_envs, self.device = env, 1, torch.device("cpu")
        m = env.model
        adr = m.joint("object:joint").qposadr[0]
        self._obj = slice(adr, adr + 7)
        self._sites = {n: m.site(n).id for n in ("jaw_site", "jaw_top_site", "jaw_bottom_site")}
        self._pads = [m.geom(f"{s}_jaw_pad_{i}").id for s in ("fixed", "moving") for i in (3, 4)]
        self._tips = [m.geom(f"{s}_jaw_pad_1").id for s in ("fixed", "moving")]
        acts = [i for i in range(m.nu) if m.joint(int(m.actuator_trnid[i, 0])).name != "robot_Jaw"]
        self._arm_acts, self._arm_act_q = acts, [m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in acts]

    def _t(self, x):
        return torch.tensor(x[None], dtype=torch.float64)

    cube_pos = property(lambda s: s._t(s.e.data.qpos[s._obj][:3]))
    cube_quat = property(lambda s: s._t(s.e.data.qpos[s._obj][3:]))
    jaw_pos = property(lambda s: s._t(s.e.data.site_xpos[s._sites["jaw_site"]]))
    jaw_top = property(lambda s: s._t(s.e.data.site_xpos[s._sites["jaw_top_site"]]))
    jaw_bottom = property(lambda s: s._t(s.e.data.site_xpos[s._sites["jaw_bottom_site"]]))
    goal = property(lambda s: s._t(s.e.goal))
    @property
    def tip_low(self):
        d, m = self.e.data, self.e.model
        z = [d.geom_xpos[g][2] - (abs(d.geom_xmat[g].reshape(3, 3)[2]) * m.geom_size[g]).sum() for g in self._tips]
        return torch.tensor([min(z)], dtype=torch.float64)

    arm_servo_error = property(lambda s: s._t(s.e.data.ctrl[s._arm_acts] - s.e.data.qpos[s._arm_act_q]))

    @property
    def pad_mid(self):
        p = self.e.data.geom_xpos[self._pads]
        return self._t(0.5 * (p[:2].mean(0) + p[2:].mean(0)))


def apply_task(env, reward: str) -> None:
    """Sets a CPU SoFetchEnv up for the task a reward asks for (episode length, cube start, goal). Call before reset."""
    r = REWARDS[reward]
    if r.episode_length:
        env.MAX_TIMESTEPS = r.episode_length
    if r.cube_start:
        env.initial_cube_position = env.initial_cube_position.copy()
        env.initial_cube_position[:2] = r.cube_start
    if r.goal:
        env.FIXED_GOAL = list(r.goal)
