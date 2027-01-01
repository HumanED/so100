"""A scripted pick-and-place for the "staged" reward's task (cube at (0.18, -0.20), goal on the floor at (-0.2, -0.25)).

IK keeps the jaws' closing direction parallel to a pair of cube faces (world x or y; the cube starts square to the
axes) with the fingers roughly pointing down. Phases: reach + open, descend around the cube, close, lift 8 cm, carry
to above the goal, lower, open, back off. ~115 steps of 40 ms. Used by tests/test_staged_reward.py; not a policy.

    plan = pick_place_plan(env)       # env: a reset SoFetchEnv set up with rewards.apply_task(env, "staged")
    for ctrl in plan: env.data.ctrl[:] = ctrl; mujoco.mj_step(env.model, env.data, nstep=20)
"""
import mujoco
import numpy as np

ARM = ["robot_Rotation", "robot_Pitch", "robot_Elbow", "robot_Wrist_Pitch", "robot_Wrist_Roll"]
GRASP_OFFSET = np.array([-0.020, -0.085, 0.0])   # grasp point in the Fixed_Jaw frame (as ik_pick.py)
JAW_OPEN, JAW_CLOSED = 0.8, 0.0                  # rad; ~5.7 cm gap open, the cube stops the jaw when closing
HOVER = 0.08   # the cube hangs ~1.5 cm below this: carried at 6-7 cm (staged reward v13 wants >= 4 cm)


def min_jerk(s):
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


class _IK:
    def __init__(self, m):
        self.m, self.d = m, mujoco.MjData(m)
        self.q = np.array([m.joint(n).qposadr[0] for n in ARM])
        self.v = np.array([m.joint(n).dofadr[0] for n in ARM])
        self.lo, self.hi = m.jnt_range[[m.joint(n).id for n in ARM]].T
        self.body = m.body("Fixed_Jaw").id
        self.jp, self.jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))

    def solve(self, q, target, axis, iters=300):
        """Arm joints putting the grasp point at `target` with the closing direction (Fixed_Jaw x) along `axis`."""
        q = np.array(q, dtype=float)
        for _ in range(iters):
            self.d.qpos[self.q] = q
            mujoco.mj_kinematics(self.m, self.d); mujoco.mj_comPos(self.m, self.d)
            R = self.d.xmat[self.body].reshape(3, 3)
            p = self.d.xpos[self.body] + R @ GRASP_OFFSET
            e = np.concatenate([target - p, np.cross(R[:, 0], axis), 0.05 * np.cross(-R[:, 1], [0, 0, -1.0])])
            mujoco.mj_jac(self.m, self.d, self.jp, self.jr, p, self.body)
            Jr = self.jr[:, self.v]
            J = np.vstack([self.jp[:, self.v], Jr, 0.05 * Jr])
            q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(9), e), self.lo, self.hi)
        return q, float(np.linalg.norm(target - p))

    def best(self, seed_q, target, axis, rng, tries=30):
        seeds = [seed_q] + [np.concatenate([[seed_q[0]], rng.uniform(self.lo[1:], self.hi[1:])]) for _ in range(tries)]
        return min((self.solve(s, target, axis, 400) for s in seeds), key=lambda r: r[1])


def pick_place_plan(env, seed=0):
    """Controls (6 values per step) for a pick-and-place from the cube's current position to env.goal (x, y)."""
    m, d = env.model, env.data
    ik, rng = _IK(m), np.random.default_rng(seed)
    obj = m.joint("object:joint").qposadr[0]
    cube = d.qpos[obj:obj + 3].copy()
    goal = np.array([env.goal[0], env.goal[1], cube[2]])
    q0, jaw0 = d.qpos[ik.q].copy(), d.qpos[m.joint("robot_Jaw").qposadr[0]]
    base = d.body("Rotation_Pitch").xpos[:2]
    pan = lambda p: np.arctan2(p[0] - base[0], -(p[1] - base[1]))
    up = np.array([0, 0, HOVER])

    options = [(ik.best(np.array([pan(cube), -1.5, 1.5, 1.0, 0.0]), cube + up, a, rng), a)
               for a in (np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))]
    (q_hover, err), axis = min(options, key=lambda o: o[0][1])
    worst = [err]
    plan = []

    def hold(qa, qb, ja, jb, n):
        for k in range(1, n + 1):
            s = min_jerk(k / n)
            plan.append(np.concatenate([qa + (qb - qa) * s, [ja + (jb - ja) * s]]))

    def move(q, a, b, jaw, n):
        for k in range(1, n + 1):
            q, e = ik.solve(q, a + (b - a) * min_jerk(k / n), axis)
            worst.append(e)
            plan.append(np.concatenate([q, [jaw]]))
        return q

    hold(q0, q_hover, jaw0, JAW_OPEN, 25)                               # reach, turn parallel, open
    q = move(q_hover, cube + up, cube, JAW_OPEN, 12)                   # descend around the cube
    hold(q, q, JAW_OPEN, JAW_CLOSED, 8)                                # close on it
    q = move(q, cube, cube + up, JAW_CLOSED, 12)                       # lift
    q_goal, err = ik.best(np.concatenate([[pan(goal)], q[1:]]), goal + up, axis, rng)
    worst.append(err)
    hold(q, q_goal, JAW_CLOSED, JAW_CLOSED, 30)                        # carry
    low = goal + [0, 0, 0.003]
    q = move(q_goal, goal + up, low, JAW_CLOSED, 12)                   # lower
    hold(q, q, JAW_CLOSED, JAW_OPEN, 6)                                # let go
    move(q, low, goal + up, JAW_OPEN, 10)                              # back off
    return plan, max(worst)
