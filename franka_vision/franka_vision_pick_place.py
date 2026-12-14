#!/usr/bin/env python3
"""
Vision-guided Franka pick-and-place in MuJoCo.

An overhead camera looks at the table, the cube is detected in the image, the pixel is
back-projected to a world (x, y), and that position is handed to the planner from
franka_pick_place.py (IK + RRT-Connect + Cartesian moves).

Needs franka_plan.py and franka_pick_place.py in the same folder.

Camera modes
  --camera raycast  (default) GL-free: casts one ray per pixel with MuJoCo and segments the
                    cube's top face. Works everywhere, including mjpython on macOS.
  --camera render   Real RGB image from mujoco.Renderer + colour threshold (or --yolo).
                    On macOS this needs OpenGL; if it fails inside mjpython, use --no-viewer.

Examples
  mjpython franka_vision_pick_place.py --menagerie ./mujoco_menagerie --random-cube
  python   franka_vision_pick_place.py --menagerie ./mujoco_menagerie --no-viewer --camera render --save-image view.png
"""
import argparse
import struct
import time
import zlib

import mujoco
import numpy as np

from franka_pick_place import (CUBE_HALF, TABLE_TOP, build_scene, execute,
                               plan_pick_place)

CAM = "overhead"
# arm swung to the -y side so it does not hide the cube from the overhead camera
OBSERVE_Q = np.array([-1.57, -0.3, 0.0, -2.6, 0.0, 2.3, 0.78])
CUBE_TOP_Z = TABLE_TOP + 2 * CUBE_HALF


# --------------------------------------------------------------------------- geometry
def pixel_to_world(model, d, u, v, W, H, z_plane=CUBE_TOP_Z, cam=CAM):
    """Back-project continuous pixel (u right, v down) onto the horizontal plane z = z_plane."""
    cid = model.camera(cam).id
    f = (H / 2) / np.tan(np.radians(model.cam_fovy[cid]) / 2)
    ray_cam = np.array([(u - W / 2) / f, -(v - H / 2) / f, -1.0])
    ray = d.cam_xmat[cid].reshape(3, 3) @ ray_cam
    origin = d.cam_xpos[cid]
    t = (z_plane - origin[2]) / ray[2]
    return origin + t * ray


def save_png(path, img):
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].astype(np.uint8).tobytes() for y in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(png)


# --------------------------------------------------------------------------- detectors
def detect_raycast(model, d, W=160, H=120, save=None):
    """GL-free 'camera': one MuJoCo ray per pixel; cube pixels = rays whose first hit is the
    cube's top face (surface normal pointing up)."""
    cid = model.camera(CAM).id
    f = (H / 2) / np.tan(np.radians(model.cam_fovy[cid]) / 2)
    uu, vv = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    rays_cam = np.stack([(uu - W / 2) / f, -(vv - H / 2) / f, -np.ones_like(uu)], -1).reshape(-1, 3)
    rays = rays_cam @ d.cam_xmat[cid].reshape(3, 3).T
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    n = rays.shape[0]
    geomid = np.zeros(n, dtype=np.int32)
    dist = np.zeros(n)
    normal = np.zeros(3 * n)
    mujoco.mj_multiRay(model, d, d.cam_xpos[cid].copy(), rays.reshape(-1), None, 1, -1,
                       geomid, dist, normal, n, 10.0)
    cube = model.body("cube").id
    hit_cube = (geomid >= 0) & (model.geom_bodyid[np.maximum(geomid, 0)] == cube)
    top = hit_cube & (normal.reshape(-1, 3)[:, 2] > 0.9)
    if save:
        img = np.full((H, W, 3), 90, np.uint8)
        img[hit_cube.reshape(H, W)] = (40, 90, 240)
        img[top.reshape(H, W)] = (255, 255, 0)
        save_png(save, np.kron(img, np.ones((4, 4, 1), dtype=np.uint8)))   # 4x for readability
    if top.sum() < 4:
        return None
    return uu.reshape(-1)[top].mean(), vv.reshape(-1)[top].mean(), W, H


def render_rgb(model, d, W=640, H=480):
    r = mujoco.Renderer(model, H, W)
    r.update_scene(d, camera=CAM)
    img = r.render().copy()
    r.close()
    return img


def largest_blob(mask):
    """Pixels (ys, xs) of the largest 8-connected region of a boolean mask (numpy only)."""
    H, W = mask.shape
    todo = set(zip(*np.nonzero(mask)))
    best = []
    while todo:
        seed = todo.pop()
        blob, stack = [seed], [seed]
        while stack:
            y, x = stack.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    n = (y + dy, x + dx)
                    if n in todo:
                        todo.remove(n)
                        blob.append(n)
                        stack.append(n)
        if len(blob) > len(best):
            best = blob
    if not best:
        return np.array([]), np.array([])
    arr = np.array(best)
    return arr[:, 0], arr[:, 1]


def detect_color(img):
    """Colour threshold for the (lit) blue cube; returns the mask centroid."""
    rgb = img.astype(np.float32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    # the sim lighting washes the blue cube out to ~(110, 214, 255); the floor is darker and
    # the table/wall have a high red channel. Re-tune these numbers if you change the scene.
    mask = (b > 230) & (g > 190) & (r < 160)
    ys, xs = largest_blob(mask)       # ignore stray pixels (tile edges, highlights)
    if len(xs) < 50:
        return None
    return xs.mean() + 0.5, ys.mean() + 0.5


def detect_yolo(img, weights, conf=0.25):
    """Hook for your own YOLO model (ultralytics). Untested here: train/use weights that
    recognise the cube in these rendered images. Returns the centre of the best box."""
    from ultralytics import YOLO
    res = YOLO(weights)(img, verbose=False, conf=conf)[0]
    if len(res.boxes) == 0:
        return None
    x1, y1, x2, y2 = res.boxes.xyxy[int(res.boxes.conf.argmax())].tolist()
    return (x1 + x2) / 2, (y1 + y2) / 2


def locate_cube(model, d, args):
    q_saved = d.qpos[:7].copy()
    d.qpos[:7] = OBSERVE_Q            # take the picture with the arm out of the way
    mujoco.mj_forward(model, d)
    try:
        return _locate(model, d, args)
    finally:
        d.qpos[:7] = q_saved
        mujoco.mj_forward(model, d)


def _locate(model, d, args):
    if args.camera == "raycast":
        out = detect_raycast(model, d, save=args.save_image)
        if out is None:
            return None
        u, v, W, H = out
    else:
        img = render_rgb(model, d)
        if args.save_image:
            save_png(args.save_image, img)
        H, W = img.shape[:2]
        out = detect_yolo(img, args.yolo) if args.yolo else detect_color(img)
        if out is None:
            return None
        u, v = out
    print(f"  detected pixel ({u:.1f}, {v:.1f}) in {W}x{H} image")
    return pixel_to_world(model, d, u, v, W, H)


def show_camera_view(model, d, v, p, seconds=5.0):
    """Look through the overhead camera for a few seconds (arm moved aside) with a yellow dot
    on the detected cube position, then go back to the normal free camera."""
    g = v.user_scn.geoms[0]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.015, 0, 0]),
                        np.array([p[0], p[1], CUBE_TOP_Z + 0.02]), np.eye(3).flatten(),
                        np.array([1.0, 1.0, 0.0, 1.0], dtype=np.float32))
    v.user_scn.ngeom = 1                      # the dot stays visible for the whole run
    q_saved = d.qpos[:7].copy()
    d.qpos[:7] = OBSERVE_Q
    mujoco.mj_forward(model, d)
    v.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
    v.cam.fixedcamid = model.camera(CAM).id
    t0 = time.time()
    while v.is_running() and time.time() - t0 < seconds:
        v.sync()
        time.sleep(0.03)
    d.qpos[:7] = q_saved
    mujoco.mj_forward(model, d)
    v.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    v.sync()


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--menagerie", default="./mujoco_menagerie")
    ap.add_argument("--camera", choices=["raycast", "render"], default="raycast")
    ap.add_argument("--yolo", default=None, help="path to YOLO weights (render mode only)")
    ap.add_argument("--save-image", default=None, help="save what the camera sees (PNG)")
    ap.add_argument("--cube", type=float, nargs=2, default=[0.5, 0.25], metavar=("X", "Y"),
                    help="true cube position placed in the simulation")
    ap.add_argument("--random-cube", action="store_true", help="random cube position each run")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--place", type=float, nargs=2, default=[0.5, -0.25], metavar=("X", "Y"))
    ap.add_argument("--no-wall", action="store_true")
    ap.add_argument("--show", action="store_true",
                    help="viewer: first show the overhead camera view (with a yellow detection dot)")
    ap.add_argument("--no-viewer", action="store_true")
    args = ap.parse_args()

    if args.random_cube:
        rng = np.random.default_rng(args.seed)
        args.cube = [float(rng.uniform(0.38, 0.62)), float(rng.uniform(0.12, 0.32))]
    print(f"True cube position (sim): x={args.cube[0]:.3f}  y={args.cube[1]:.3f}")

    model = build_scene(args.menagerie, args.cube, args.place, wall=not args.no_wall)
    d = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, d, 0)
    mujoco.mj_forward(model, d)

    # ---- perception
    print("Perception:")
    p = locate_cube(model, d, args)
    if p is None:
        raise SystemExit("Cube not detected in the camera image.")
    err = np.linalg.norm(p[:2] - np.array(args.cube)) * 1000
    print(f"  estimated cube position: x={p[0]:.3f}  y={p[1]:.3f}   (error {err:.1f} mm)")

    # ---- planning + execution with the *estimated* position
    steps = plan_pick_place(model, [float(p[0]), float(p[1])], args.place)
    mujoco.mj_resetDataKeyframe(model, d, 0)
    mujoco.mj_forward(model, d)

    if args.no_viewer:
        execute(model, d, steps)
    else:
        from mujoco import viewer as mjviewer
        with mjviewer.launch_passive(model, d) as v:
            if args.show:
                show_camera_view(model, d, v, p)
            time.sleep(1.0)
            execute(model, d, steps, v)
            while v.is_running():
                time.sleep(0.05)

    cube = d.xpos[model.body("cube").id]
    e = np.linalg.norm(cube[:2] - np.array(args.place))
    print(f"Cube final position: {np.round(cube, 3)}  (error to place target: {e * 100:.1f} cm)")
    print("RESULT:", "SUCCESS" if e < 0.02 and cube[2] < TABLE_TOP + 0.05 else "FAILED")


if __name__ == "__main__":
    main()
