#!/usr/bin/env python3
"""
Franka Panda "MoveIt-style" planning in pure MuJoCo (no ROS).

Pipeline:  target pose -> damped-least-squares IK -> RRT-Connect (collision-checked
with MuJoCo) -> shortcut smoothing -> time-scaled trajectory -> executed in the sim.

Run (macOS, with viewer):   mjpython franka_plan.py --menagerie ~/mujoco_menagerie
Run (headless / testing):   python franka_plan.py --menagerie ~/mujoco_menagerie --no-viewer
"""
import argparse
import pathlib
import time

import mujoco
import numpy as np

HOME_Q = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853])
TCP_OFFSET = 0.1034  # flange -> fingertip centre along hand z (m)


# --------------------------------------------------------------------------- model
def build_model(menagerie_dir, obstacles, target_xyz):
    scene = pathlib.Path(menagerie_dir).expanduser() / "franka_emika_panda" / "scene.xml"
    spec = mujoco.MjSpec.from_file(str(scene))

    # gravity compensation so the position actuators track cleanly
    for body in spec.bodies:
        body.gravcomp = 1.0

    # tool-centre-point site on the hand
    hand = spec.body("hand")
    hand.add_site(name="tcp", pos=[0, 0, TCP_OFFSET], size=[0.01, 0, 0],
                  rgba=[0, 1, 0, 1])

    # obstacles (collidable boxes)
    for i, (pos, half) in enumerate(obstacles):
        b = spec.worldbody.add_body(name=f"obstacle{i}", pos=pos)
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=half,
                   rgba=[0.85, 0.2, 0.2, 0.9], contype=1, conaffinity=1)

    # target marker (visual only)
    t = spec.worldbody.add_body(name="target", pos=list(target_xyz))
    t.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.025, 0, 0],
               rgba=[0.1, 0.9, 0.2, 0.6], contype=0, conaffinity=0)
    return spec.compile()


# --------------------------------------------------------------------------- IK
def look_down_rotation(yaw=0.0):
    """Tool z-axis pointing straight down, rotated by yaw about world z."""
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    R0 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=float)
    return Rz @ R0


class IK:
    def __init__(self, model):
        self.m = model
        self.d = mujoco.MjData(model)
        self.site = model.site("tcp").id
        self.lo = model.jnt_range[:7, 0].copy()
        self.hi = model.jnt_range[:7, 1].copy()

    def solve(self, pos, R, q0, iters=300, damping=0.05, pos_tol=1e-3, rot_tol=1e-2):
        m, d = self.m, self.d
        q = q0.copy()
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        for _ in range(iters):
            d.qpos[:7] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            cur_p = d.site_xpos[self.site]
            cur_R = d.site_xmat[self.site].reshape(3, 3)
            e_p = pos - cur_p
            e_r = 0.5 * (np.cross(cur_R[:, 0], R[:, 0]) + np.cross(cur_R[:, 1], R[:, 1])
                         + np.cross(cur_R[:, 2], R[:, 2]))
            if np.linalg.norm(e_p) < pos_tol and np.linalg.norm(e_r) < rot_tol:
                return q, True
            mujoco.mj_jacSite(m, d, jacp, jacr, self.site)
            J = np.vstack([jacp[:, :7], jacr[:, :7]])
            e = np.concatenate([e_p, e_r])
            dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), e)
            n = np.linalg.norm(dq)
            if n > 0.2:
                dq *= 0.2 / n
            q = np.clip(q + dq, self.lo, self.hi)
        return q, False


# --------------------------------------------------------------------------- collision
class Checker:
    def __init__(self, model):
        self.m = model
        self.d = mujoco.MjData(model)
        self.d.qpos[:] = model.key_qpos[0]  # keeps finger joints open
        self.checks = 0

    def valid(self, q):
        self.checks += 1
        self.d.qpos[:7] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_collision(self.m, self.d)
        return self.d.ncon == 0

    def edge_free(self, q1, q2, res=0.05):
        n = max(int(np.ceil(np.linalg.norm(q2 - q1) / res)), 1)
        for t in np.linspace(0, 1, n + 1)[1:]:
            if not self.valid(q1 + t * (q2 - q1)):
                return False
        return True


# --------------------------------------------------------------------------- RRT-Connect
class Tree:
    def __init__(self, q):
        self.nodes = [q]
        self.parent = [-1]

    def nearest(self, q):
        return int(np.argmin(np.linalg.norm(np.asarray(self.nodes) - q, axis=1)))

    def add(self, q, p):
        self.nodes.append(q)
        self.parent.append(p)
        return len(self.nodes) - 1

    def path_to_root(self, i):
        out = []
        while i != -1:
            out.append(self.nodes[i])
            i = self.parent[i]
        return out[::-1]


def _extend(tree, q, chk, step):
    i = tree.nearest(q)
    near = tree.nodes[i]
    diff = q - near
    dist = np.linalg.norm(diff)
    q_new = q if dist <= step else near + diff * (step / dist)
    if not chk.edge_free(near, q_new):
        return "trapped", i
    j = tree.add(q_new, i)
    return ("reached" if dist <= step else "advanced"), j


def rrt_connect(chk, q_start, q_goal, lo, hi, step=0.3, max_iter=5000, seed=0):
    rng = np.random.default_rng(seed)
    ta, tb = Tree(q_start), Tree(q_goal)
    swapped = False  # ta is the goal tree when swapped
    for _ in range(max_iter):
        q_rand = rng.uniform(lo, hi)
        status, ia = _extend(ta, q_rand, chk, step)
        if status != "trapped":
            target = ta.nodes[ia]
            while True:
                s2, ib = _extend(tb, target, chk, step)
                if s2 != "advanced":
                    break
            if s2 == "reached":
                pa, pb = ta.path_to_root(ia), tb.path_to_root(ib)
                path = (pb + pa[::-1]) if swapped else (pa + pb[::-1])
                return [np.asarray(p) for p in path]
        ta, tb = tb, ta
        swapped = not swapped
    return None


def shorten(path, chk, iters=300, seed=1):
    rng = np.random.default_rng(seed)
    path = list(path)
    for _ in range(iters):
        if len(path) <= 2:
            break
        i, j = sorted(rng.choice(len(path), 2, replace=False))
        if j - i > 1 and chk.edge_free(path[i], path[j]):
            path = path[: i + 1] + path[j:]
    return path


# --------------------------------------------------------------------------- trajectory
class Trajectory:
    """Joint-space path -> time-scaled trajectory (smoothstep, zero start/end velocity)."""

    def __init__(self, path, vmax=1.0):
        self.path = np.asarray(path)
        seg = np.linalg.norm(np.diff(self.path, axis=0), axis=1)
        self.s = np.concatenate([[0], np.cumsum(seg)])
        self.L = self.s[-1]
        self.T = max(1.5, 1.5 * self.L / vmax)

    def q(self, t):
        u = np.clip(t / self.T, 0, 1)
        u = 3 * u ** 2 - 2 * u ** 3
        s = u * self.L
        return np.array([np.interp(s, self.s, self.path[:, k]) for k in range(7)])


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--menagerie", default="~/mujoco_menagerie")
    ap.add_argument("--target", type=float, nargs=3, default=[0.5, -0.45, 0.25],
                    metavar=("X", "Y", "Z"), help="TCP target position (m)")
    ap.add_argument("--yaw", type=float, default=0.0, help="tool yaw about world z (rad)")
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--no-obstacle", action="store_true")
    args = ap.parse_args()

    # (position, half-extents) of boxes
    obstacles = [] if args.no_obstacle else [
        ([0.5, -0.2, 0.2], [0.2, 0.03, 0.2]),   # wall between home and target
    ]

    model = build_model(args.menagerie, obstacles, args.target)
    ik, chk = IK(model), Checker(model)

    # 1) goal configuration: IK with random restarts, must be collision free
    R = look_down_rotation(args.yaw)
    rng = np.random.default_rng(42)
    q_goal = None
    for attempt in range(50):
        q0 = HOME_Q if attempt == 0 else rng.uniform(ik.lo, ik.hi)
        q, ok = ik.solve(np.array(args.target), R, q0)
        if ok and chk.valid(q):
            q_goal = q
            break
    if q_goal is None:
        raise SystemExit("IK failed: target unreachable or in collision.")
    print(f"IK ok (attempt {attempt + 1}): q_goal = {np.round(q_goal, 3)}")

    # 2) plan
    t0 = time.time()
    path = rrt_connect(chk, HOME_Q, q_goal, ik.lo, ik.hi)
    if path is None:
        raise SystemExit("Planner failed to find a path.")
    n_raw = len(path)
    path = shorten(path, chk)
    print(f"Plan found in {time.time() - t0:.2f}s: {n_raw} -> {len(path)} waypoints, "
          f"{chk.checks} collision checks")

    # 3) trajectory + execute
    traj = Trajectory(path)
    d = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, d, 0)
    d.ctrl[:7] = HOME_Q
    mujoco.mj_forward(model, d)
    tcp = model.site("tcp").id

    def run(viewer=None):
        # settle at home, then follow trajectory, then hold
        t_total = traj.T + 1.0
        t_start = d.time
        wall0 = time.time()
        while d.time - t_start < t_total:
            d.ctrl[:7] = traj.q(d.time - t_start)
            mujoco.mj_step(model, d)
            if viewer is not None:
                if not viewer.is_running():
                    return
                viewer.sync()
                lag = (d.time - t_start) - (time.time() - wall0)
                if lag > 0:
                    time.sleep(lag)

    if args.no_viewer:
        run()
    else:
        from mujoco import viewer as mjviewer
        with mjviewer.launch_passive(model, d) as v:
            time.sleep(1.0)
            run(v)
            while v.is_running():   # keep window open at the end
                time.sleep(0.05)

    err = np.linalg.norm(d.site_xpos[tcp] - np.array(args.target))
    print(f"Final TCP error: {err * 1000:.1f} mm")


if __name__ == "__main__":
    main()
