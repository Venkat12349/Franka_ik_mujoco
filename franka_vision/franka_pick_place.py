#!/usr/bin/env python3
"""
Franka Panda pick-and-place in pure MuJoCo (MoveIt-style, no ROS).

Needs franka_plan.py in the same folder (IK, RRT-Connect, trajectory classes).

Sequence:
  home --RRT--> pre-grasp --Cartesian down--> grasp --close--> Cartesian lift
       --RRT (cube carried, collision checked)--> pre-place --Cartesian down--> place
       --open--> Cartesian retreat --RRT--> home

Run (macOS, viewer):  mjpython franka_pick_place.py --menagerie ./mujoco_menagerie
Headless test:        python   franka_pick_place.py --menagerie ./mujoco_menagerie --no-viewer
"""
import argparse
import pathlib
import time

import mujoco
import numpy as np

from franka_plan import (HOME_Q, TCP_OFFSET, IK, Checker, Trajectory,
                         look_down_rotation, rrt_connect, shorten)

TABLE_TOP = 0.15
CUBE_HALF = 0.02
GRIP_OPEN, GRIP_CLOSED = 255.0, 0.0


# --------------------------------------------------------------------------- scene
def build_scene(menagerie_dir, cube_xy, place_xy, wall=True):
    scene = pathlib.Path(menagerie_dir).expanduser() / "franka_emika_panda" / "scene.xml"
    spec = mujoco.MjSpec.from_file(str(scene))

    for body in spec.bodies:          # gravity compensation -> clean position tracking
        body.gravcomp = 1.0

    spec.body("hand").add_site(name="tcp", pos=[0, 0, TCP_OFFSET], size=[0.01, 0, 0],
                               rgba=[0, 1, 0, 1])

    # table
    t = spec.worldbody.add_body(name="table", pos=[0.5, 0, TABLE_TOP / 2])
    t.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.3, 0.45, TABLE_TOP / 2],
               rgba=[0.6, 0.5, 0.4, 1], contype=1, conaffinity=1)

    # optional low wall between pick and place areas (forces a real detour)
    if wall:
        hz = 0.065
        w = spec.worldbody.add_body(name="wall", pos=[0.5, 0.0, TABLE_TOP + hz])
        w.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.22, 0.015, hz],
                   rgba=[0.85, 0.2, 0.2, 0.9], contype=1, conaffinity=1)

    # place marker (visual only)
    mk = spec.worldbody.add_body(name="place_marker",
                                 pos=[place_xy[0], place_xy[1], TABLE_TOP + 0.001])
    mk.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.03, 0.03, 0.0005],
                rgba=[0.1, 0.9, 0.2, 0.7], contype=0, conaffinity=0)

    # cube with free joint
    cube_pos = [cube_xy[0], cube_xy[1], TABLE_TOP + CUBE_HALF]
    c = spec.worldbody.add_body(name="cube", pos=cube_pos)
    c.add_freejoint()
    c.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[CUBE_HALF] * 3, mass=0.05,
               rgba=[0.15, 0.35, 0.95, 1], friction=[2.0, 0.02, 0.002],
               contype=1, conaffinity=1)

    # overhead camera looking straight down (MuJoCo cameras look along their -z axis)
    spec.worldbody.add_camera(name="overhead", pos=[0.55, 0.0, 1.4], fovy=50)

    # extend the 'home' keyframe to the new state size (arm 9 + cube 7)
    key = spec.key("home")
    key.qpos = [0, 0, 0, -1.57079, 0, 1.57079, -0.7853, 0.04, 0.04] + cube_pos + [1, 0, 0, 0]
    return spec.compile()


# --------------------------------------------------------------------------- collision
class PickChecker(Checker):
    """Collision checker that understands the cube (resting or carried)."""

    def __init__(self, model):
        super().__init__(model)
        self.tcp = model.site("tcp").id
        self.cube_body = model.body("cube").id
        self.table_body = model.body("table").id
        self.hand_bodies = {model.body(n).id for n in ("hand", "left_finger", "right_finger")}
        self.cube_qadr = model.jnt_qposadr[model.body_jntadr[self.cube_body]]
        self.rest = model.key_qpos[0][self.cube_qadr:self.cube_qadr + 7].copy()
        self.carry = False
        self.ignore_table = False

    def mode(self, carry=False, ignore_table=False):
        self.carry, self.ignore_table = carry, ignore_table

    def valid(self, q):
        self.checks += 1
        m, d, a = self.m, self.d, self.cube_qadr
        d.qpos[:7] = q
        d.qpos[a:a + 7] = self.rest
        if self.carry:                       # cube rigidly attached to the TCP
            mujoco.mj_kinematics(m, d)
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, d.site_xmat[self.tcp])
            d.qpos[a:a + 3] = d.site_xpos[self.tcp]
            d.qpos[a + 3:a + 7] = quat
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if self.cube_body in (b1, b2):
                if not self.carry:
                    continue                 # cube is just a passive object
                other = b2 if b1 == self.cube_body else b1
                if other in self.hand_bodies:
                    continue                 # holding it is fine
                if other == self.table_body and self.ignore_table:
                    continue
            return False
        return True


# --------------------------------------------------------------------------- helpers
def fk(ik, q):
    ik.d.qpos[:7] = q
    mujoco.mj_kinematics(ik.m, ik.d)
    return ik.d.site_xpos[ik.site].copy()


def ik_with_restarts(ik, chk, pos, R, seeds, tries=40, seed=0):
    rng = np.random.default_rng(seed)
    cands = list(seeds) + [rng.uniform(ik.lo, ik.hi) for _ in range(tries)]
    for q0 in cands:
        q, ok = ik.solve(pos, R, q0)
        if ok and chk.valid(q):
            return q
    return None


def cartesian_path(ik, chk, q_start, p_end, R, step=0.005, max_jump=0.15):
    """Straight-line TCP motion with fixed orientation (like MoveIt's compute_cartesian_path)."""
    p0 = fk(ik, q_start)
    n = max(int(np.ceil(np.linalg.norm(p_end - p0) / step)), 1)
    qs, q = [q_start], q_start
    for k in range(1, n + 1):
        p = p0 + (p_end - p0) * k / n
        q_new, ok = ik.solve(p, R, q, iters=100, pos_tol=5e-4)
        if not ok or np.max(np.abs(q_new - q)) > max_jump or not chk.valid(q_new):
            return None
        qs.append(q_new)
        q = q_new
    return qs


def plan_joint(chk, q0, q1, ik, label):
    path = rrt_connect(chk, q0, q1, ik.lo, ik.hi)
    if path is None:
        raise SystemExit(f"[{label}] RRT-Connect failed")
    n = len(path)
    path = shorten(path, chk)
    print(f"  {label:<14} RRT-Connect  {n:>3} -> {len(path)} waypoints")
    return path


def plan_cart(ik, chk, q0, p_end, R, label):
    path = cartesian_path(ik, chk, q0, p_end, R)
    if path is None:
        raise SystemExit(f"[{label}] Cartesian path failed (unreachable or collision)")
    print(f"  {label:<14} Cartesian    {len(path)} points, "
          f"{np.linalg.norm(p_end - fk(ik, q0)) * 100:.1f} cm")
    return path


# --------------------------------------------------------------------------- planning
def plan_pick_place(model, cube_xy, place_xy, lift=0.18, approach=0.12):
    ik, chk = IK(model), PickChecker(model)
    R = look_down_rotation(0.0)
    grasp_z = TABLE_TOP + CUBE_HALF
    place_z = grasp_z + 0.003
    steps = []   # ("move", path, vmax) | ("grip", value)

    pick = np.array([cube_xy[0], cube_xy[1], grasp_z])
    place = np.array([place_xy[0], place_xy[1], place_z])

    print("Planning:")
    # 1) home -> pre-grasp
    chk.mode(carry=False)
    q_pre = ik_with_restarts(ik, chk, pick + [0, 0, approach], R, [HOME_Q])
    if q_pre is None:
        raise SystemExit("No IK solution for pre-grasp")
    steps.append(("move", plan_joint(chk, HOME_Q, q_pre, ik, "home->pregrasp"), 1.0))

    # 2) Cartesian down to grasp
    p = plan_cart(ik, chk, q_pre, pick, R, "approach")
    steps.append(("move", p, 0.4))
    q_grasp = p[-1]
    steps.append(("grip", GRIP_CLOSED))

    # 3) Cartesian lift (cube carried)
    chk.mode(carry=True, ignore_table=True)
    p = plan_cart(ik, chk, q_grasp, pick + [0, 0, lift], R, "lift")
    steps.append(("move", p, 0.4))
    q_lift = p[-1]

    # 4) transit to pre-place, cube carried and checked against everything
    chk.mode(carry=True, ignore_table=False)
    q_pp = ik_with_restarts(ik, chk, place + [0, 0, lift], R, [q_lift])
    if q_pp is None:
        raise SystemExit("No IK solution for pre-place")
    steps.append(("move", plan_joint(chk, q_lift, q_pp, ik, "transit"), 1.0))

    # 5) Cartesian down to place
    chk.mode(carry=True, ignore_table=True)
    p = plan_cart(ik, chk, q_pp, place, R, "place")
    steps.append(("move", p, 0.4))
    q_place = p[-1]
    steps.append(("grip", GRIP_OPEN))

    # 6) retreat up, then home
    chk.mode(carry=False)
    p = plan_cart(ik, chk, q_place, place + [0, 0, approach], R, "retreat")
    steps.append(("move", p, 0.4))
    steps.append(("move", plan_joint(chk, p[-1], HOME_Q, ik, "retreat->home"), 1.0))
    print(f"  total collision checks: {chk.checks}")
    return steps


# --------------------------------------------------------------------------- execution
def execute(model, d, steps, viewer=None):
    wall0 = time.time()
    sim0 = d.time

    def advance(duration, qfun):
        t0 = d.time
        while d.time - t0 < duration:
            if qfun is not None:
                d.ctrl[:7] = qfun(d.time - t0)
            mujoco.mj_step(model, d)
            if viewer is not None:
                if not viewer.is_running():
                    return False
                viewer.sync()
                lag = (d.time - sim0) - (time.time() - wall0)
                if lag > 0:
                    time.sleep(lag)
        return True

    d.ctrl[:7] = HOME_Q
    d.ctrl[7] = GRIP_OPEN
    if not advance(0.5, None):
        return
    q_last = HOME_Q
    for kind, *rest in steps:
        if kind == "move":
            path, vmax = rest
            traj = Trajectory(path, vmax)
            if not advance(traj.T, traj.q):
                return
            q_last = path[-1]
        else:                                  # gripper
            d.ctrl[7] = rest[0]
            hold = q_last
            if not advance(1.0, lambda t: hold):
                return


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--menagerie", default="./mujoco_menagerie")
    ap.add_argument("--cube", type=float, nargs=2, default=[0.5, 0.25], metavar=("X", "Y"))
    ap.add_argument("--place", type=float, nargs=2, default=[0.5, -0.25], metavar=("X", "Y"))
    ap.add_argument("--no-wall", action="store_true")
    ap.add_argument("--no-viewer", action="store_true")
    args = ap.parse_args()

    model = build_scene(args.menagerie, args.cube, args.place, wall=not args.no_wall)
    steps = plan_pick_place(model, args.cube, args.place)

    d = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, d, 0)
    mujoco.mj_forward(model, d)

    if args.no_viewer:
        execute(model, d, steps)
    else:
        from mujoco import viewer as mjviewer
        with mjviewer.launch_passive(model, d) as v:
            time.sleep(1.0)
            execute(model, d, steps, v)
            while v.is_running():
                time.sleep(0.05)

    cube = d.xpos[model.body("cube").id]
    err = np.linalg.norm(cube[:2] - np.array(args.place))
    print(f"Cube final position: {np.round(cube, 3)}  (error to place target: {err * 100:.1f} cm)")
    print("RESULT:", "SUCCESS" if err < 0.02 and cube[2] < TABLE_TOP + 0.05 else "FAILED")


if __name__ == "__main__":
    main()
