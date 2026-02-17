#!/usr/bin/env python3
"""Generate a trajectory-independent fixed evaluation testset.

Samples navigable points uniformly from the Habitat navmesh, renders
GT RGB + GT depth at multiple orientations per point, and saves them
along with camera extrinsics (w2c) in the *exact same* coordinate
system used by the Gaussian mapper (SplaTAM).

The resulting testset is deterministic (seeded) and can be used to
fairly compare any two Gaussian models trained on the same scene.

Usage
-----
python scripts/generate_fixed_testset.py \
    --scene_id skokloster-castle \
    --n_points 50 --n_orientations 4 \
    --output_dir data/fixed_testset/skokloster-castle
"""
import os, sys, json, argparse, cv2
import numpy as np
import quaternion  # numpy-quaternion

# ---------------------------------------------------------------------------
# Habitat-sim low-level API
# ---------------------------------------------------------------------------
import habitat_sim
import magnum as mn

# ---------------------------------------------------------------------------
# Constants (must match ActiveSplat exactly)
# ---------------------------------------------------------------------------
OPENCV_TO_OPENGL = np.array([
    [1,  0,  0, 0],
    [0, -1,  0, 0],
    [0,  0, -1, 0],
    [0,  0,  0, 1],
], dtype=np.float32)

SENSOR_HEIGHT = 1.25   # metres above agent position
IMG_RES       = 256
HFOV_DEG      = 90


def make_sim(scene_mesh: str, scene_dataset_config: str = "") -> habitat_sim.Simulator:
    """Create a Habitat-sim instance matching ActiveSplat's config."""
    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_id = scene_mesh
    sim_cfg.gpu_device_id = 0
    if scene_dataset_config:
        sim_cfg.scene_dataset_config_file = scene_dataset_config

    # RGB sensor
    rgb_spec = habitat_sim.CameraSensorSpec()
    rgb_spec.uuid = "rgb"
    rgb_spec.sensor_type = habitat_sim.SensorType.COLOR
    rgb_spec.resolution = [IMG_RES, IMG_RES]
    rgb_spec.position = [0.0, SENSOR_HEIGHT, 0.0]
    rgb_spec.hfov = mn.Deg(HFOV_DEG)

    # Depth sensor
    depth_spec = habitat_sim.CameraSensorSpec()
    depth_spec.uuid = "depth"
    depth_spec.sensor_type = habitat_sim.SensorType.DEPTH
    depth_spec.resolution = [IMG_RES, IMG_RES]
    depth_spec.position = [0.0, SENSOR_HEIGHT, 0.0]
    depth_spec.hfov = mn.Deg(HFOV_DEG)

    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.height = 1.5
    agent_cfg.radius = 0.1
    agent_cfg.sensor_specifications = [rgb_spec, depth_spec]

    cfg = habitat_sim.Configuration(sim_cfg, [agent_cfg])
    sim = habitat_sim.Simulator(cfg)
    return sim


def sensor_c2w(sim: habitat_sim.Simulator) -> np.ndarray:
    """Return the 4x4 c2w matrix from the *RGB sensor* state (Habitat convention)."""
    state = sim.get_agent(0).get_state()
    s = state.sensor_states["rgb"]
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, :3] = quaternion.as_rotation_matrix(s.rotation)
    c2w[:3, 3]  = s.position
    return c2w


def habitat_c2w_to_mapper_w2c(c2w_hab: np.ndarray,
                                c2w_0_hab: np.ndarray = None) -> np.ndarray:
    """Convert a Habitat camera pose to an ABSOLUTE w2c.

    Gaussians are stored in Habitat world coordinates.  The stored
    cam_unnorm_rots / cam_trans are the absolute world-to-camera
    transform (Habitat world → OpenCV camera frame).

    Formula:  w2c = inv(c2w_hab @ OPENCV_TO_OPENGL)
    """
    c2w_cv = c2w_hab @ OPENCV_TO_OPENGL
    w2c = np.linalg.inv(c2w_cv)
    return w2c.astype(np.float32)


def compute_intrinsics():
    """Compute camera intrinsics matching ActiveSplat's dataloader."""
    hfov_rad = np.deg2rad(HFOV_DEG)
    fx = 0.5 * IMG_RES / np.tan(hfov_rad / 2.0)
    fy = fx
    cx = IMG_RES / 2.0 - 1
    cy = IMG_RES / 2.0 - 1
    return fx, fy, cx, cy


def sample_navigable_points(sim, n_desired, min_spacing=0.5, max_attempts=2000):
    """Sample well-spaced navigable points from the navmesh."""
    points = []
    for _ in range(max_attempts):
        pt = np.array(sim.pathfinder.get_random_navigable_point(), dtype=np.float32)
        if np.any(np.isnan(pt)):
            continue
        # Check min spacing
        too_close = False
        for p in points:
            if np.linalg.norm(pt - p) < min_spacing:
                too_close = True
                break
        if not too_close:
            points.append(pt)
        if len(points) >= n_desired:
            break
    return points


def main():
    parser = argparse.ArgumentParser(description="Generate fixed evaluation testset")
    parser.add_argument("--scene_id", required=True,
                        help="Scene name (e.g. skokloster-castle)")
    parser.add_argument("--format", default="gibson", choices=["gibson", "replica", "mp3d"],
                        help="Dataset format: gibson, replica, or mp3d")
    parser.add_argument("--dataset_root", default=None,
                        help="Path to dataset root (auto-detected from user_config.json if omitted)")
    parser.add_argument("--n_points", type=int, default=50,
                        help="Number of navigable points to sample")
    parser.add_argument("--n_orientations", type=int, default=4,
                        help="Number of camera orientations per point (evenly spaced around Y)")
    parser.add_argument("--output_dir", default=None,
                        help="Output directory (default: data/fixed_testset/<scene_id>)")
    parser.add_argument("--seed", type=int, default=42,
                        help="RNG seed for navigable point sampling")
    args = parser.parse_args()

    # ---- Resolve dataset root ----
    script_dir = os.path.dirname(os.path.abspath(__file__))
    user_cfg_path = os.path.join(script_dir, "..", "config", "user_config.json")
    with open(user_cfg_path) as f:
        user_cfg = json.load(f)

    if args.dataset_root is None:
        args.dataset_root = user_cfg["datasets"][args.format]["root"]
        print(f"Auto-detected dataset root: {args.dataset_root}")

    scene_dataset_config = ""
    if args.format == "gibson":
        scene_mesh = os.path.join(args.dataset_root, f"{args.scene_id}.glb")
    elif args.format == "replica":
        scene_mesh = os.path.join(args.dataset_root, args.scene_id, "habitat", "mesh_semantic.ply")
        scene_dataset_config = os.path.join(args.dataset_root, "replica.scene_dataset_config.json")
    elif args.format == "mp3d":
        scene_mesh = os.path.join(args.dataset_root, "v1", "tasks", args.scene_id, f"{args.scene_id}.glb")
        scene_dataset_config = os.path.join(args.dataset_root, "v1", "tasks", "mp3d.scene_dataset_config.json")
    assert os.path.exists(scene_mesh), f"Scene file not found: {scene_mesh}"

    if args.output_dir is None:
        args.output_dir = os.path.join("data", "fixed_testset", args.scene_id)

    os.makedirs(os.path.join(args.output_dir, "rgb"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "depth"), exist_ok=True)

    # ---- Initialise Habitat ----
    print(f"Loading scene: {scene_mesh}")
    sim = make_sim(scene_mesh, scene_dataset_config)

    # Match experiments: seed(0) + reset → deterministic spawn
    sim.seed(0)
    obs = sim.reset()
    c2w_0_hab = sensor_c2w(sim)
    spawn_pos = sim.get_agent(0).get_state().position.copy()
    print(f"Spawn position (Y-up): {spawn_pos}")

    # ---- Validate: frame-0 w2c should match inv(c2w_0 @ OGL) ----
    w2c_0 = habitat_c2w_to_mapper_w2c(c2w_0_hab)
    expected = np.linalg.inv(c2w_0_hab @ OPENCV_TO_OPENGL)
    assert np.allclose(w2c_0, expected, atol=1e-5), \
        f"Frame-0 w2c mismatch:\n{w2c_0}\nvs expected:\n{expected}"
    print(f"Validation passed: frame-0 absolute w2c computed.")
    print(f"  w2c_0 trans: {w2c_0[:3,3]}")

    # ---- Sample navigable points ----
    np.random.seed(args.seed)
    sim.seed(args.seed + 1000)   # separate seed for point sampling
    points = sample_navigable_points(sim, args.n_points, min_spacing=0.5)
    print(f"Sampled {len(points)} navigable points (requested {args.n_points})")

    # ---- Compute intrinsics ----
    fx, fy, cx, cy = compute_intrinsics()

    # ---- Generate test viewpoints ----
    orientations_deg = np.linspace(0, 360, args.n_orientations, endpoint=False)

    frames = []
    idx = 0
    for pi, pt in enumerate(points):
        for oi, angle_deg in enumerate(orientations_deg):
            # Set agent state
            agent = sim.get_agent(0)
            state = habitat_sim.AgentState()
            state.position = np.array(pt, dtype=np.float32)
            state.rotation = quaternion.from_rotation_vector(
                np.array([0.0, np.deg2rad(angle_deg), 0.0]))
            agent.set_state(state, reset_sensors=True)

            # Render
            obs = sim.get_sensor_observations()
            rgb = obs["rgb"][:, :, :3]          # (H, W, 3) uint8, RGBA→RGB
            depth_raw = obs["depth"]            # (H, W) or (H, W, 1) float32
            depth_m = depth_raw.squeeze()       # (H, W) in metres

            # Get sensor c2w → compute w2c in Gaussian world frame
            c2w_hab = sensor_c2w(sim)
            w2c = habitat_c2w_to_mapper_w2c(c2w_hab, c2w_0_hab)

            # Save RGB (BGR for OpenCV)
            rgb_path = f"rgb/{idx:06d}.png"
            cv2.imwrite(os.path.join(args.output_dir, rgb_path),
                        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

            # Save depth as uint16 millimetres (matching experiment GT format)
            depth_path = f"depth/{idx:06d}.png"
            depth_mm = np.clip(depth_m * 1000, 0, 65535).astype(np.uint16)
            cv2.imwrite(os.path.join(args.output_dir, depth_path), depth_mm)

            # Record frame metadata
            frames.append({
                "idx": idx,
                "point_idx": pi,
                "orientation_deg": float(angle_deg),
                "position_hab": pt.tolist(),
                "file_path": rgb_path,
                "depth_path": depth_path,
                "w2c": w2c.tolist(),
                "fl_x": float(fx), "fl_y": float(fy),
                "cx": float(cx), "cy": float(cy),
                "w": IMG_RES, "h": IMG_RES,
            })

            idx += 1
            if idx % 20 == 0:
                print(f"  [{idx}/{len(points)*args.n_orientations}] generated")

    # ---- Save metadata ----
    meta = {
        "scene_id": args.scene_id,
        "scene_glb": scene_mesh,
        "spawn_position": spawn_pos.tolist(),
        "c2w_0_hab": c2w_0_hab.tolist(),
        "n_points": len(points),
        "n_orientations": args.n_orientations,
        "n_frames": len(frames),
        "img_res": IMG_RES,
        "hfov_deg": HFOV_DEG,
        "sensor_height": SENSOR_HEIGHT,
        "intrinsics": {"fx": float(fx), "fy": float(fy),
                       "cx": float(cx), "cy": float(cy)},
        "frames": frames,
    }
    meta_path = os.path.join(args.output_dir, "testset.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    sim.close()
    print(f"\nDone.  {len(frames)} viewpoints saved to {args.output_dir}/")
    print(f"Metadata: {meta_path}")


if __name__ == "__main__":
    main()
