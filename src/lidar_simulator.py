"""
LiDAR Simulator for ActiveSplat
================================
Physics-based Livox Mid-360 simulation + RealSense D455 degradation model.

Verified Habitat API (habitat 0.3.3):
  - sim.get_agent_state() → AgentState
  - sim.set_agent_state(position_list, rotation_quat)
  - sim.get_sensor_observations() → {'rgb': (256,256,4), 'depth': (256,256)}

Livox Mid-360 (from datasheet):
  FOV: 360° H × 59° V (-7° to +52°)
  Range: 0.1 - 40m (capped at Habitat's 10m)
  Point rate: 200k pts/s → ~5000 pts/frame
  Scan: Non-repetitive Lissajous pattern
  Noise: σ(d) = 3mm + 2mm/m × d (distance-linear, no texture dependency)

RealSense D455 (from datasheet + Keselman et al. CVPRW 2017):
  FOV: 87°×58° (90°×90° in Habitat)
  Range: 0.3 - 3.0m effective (structured light)
  Noise: σ(d) = 1mm + 4mm × d² (quadratic, structured light physics)
  Texture dropout: low-gradient → depth holes
  Edge artifacts at depth discontinuities

Measured overhead: 3.9ms for 6-view 360° rendering on RTX 5070 Ti.
"""

import numpy as np
from typing import Tuple, Dict
import cv2

try:
    import quaternion
except ImportError:
    import numpy.quaternion as quaternion


# =============================================================================
# LiDAR Simulator (Livox Mid-360)
# =============================================================================

class LiDARSimulator:
    """Livox Mid-360 LiDAR simulator using Habitat multi-view depth rendering.
    
    Pipeline per scan:
      1. Render 6× pinhole depth views (360° coverage) via Habitat
      2. Unproject to dense 3D point cloud in world frame
      3. Subsample using Livox non-repetitive scan pattern
      4. Apply distance-dependent noise
      5. Return world-frame point cloud
    """

    # Livox Mid-360 datasheet specs
    HFOV = 360.0
    VFOV_MIN = -7.0
    VFOV_MAX = 52.0
    VFOV = 59.0
    RANGE_MIN = 0.1
    NOISE_STD_PER_METER = 0.002   # 2mm per meter
    NOISE_STD_BASE = 0.003        # 3mm floor

    def __init__(self, sim, config: Dict = None):
        """
        Args:
            sim: habitat.Simulator instance (from sims.make_sim()).
                 Must support: sim.get_agent_state(), sim.set_agent_state(),
                 sim.get_sensor_observations()
            config: dict with optional keys:
                max_range (float): max sensing range, default 10.0
                points_per_scan (int): output points per scan, default 5000
                num_render_views (int): depth views for 360°, default 6
                render_resolution (int): per-view pixel resolution, default 128
                noise_enable (bool): apply noise model, default True
                sensor_height (float): height offset above agent, default 0.0
        """
        self._sim = sim
        self._config = config or {}

        self._num_views = self._config.get('num_render_views', 6)
        self._render_res = self._config.get('render_resolution', 128)
        self._points_per_scan = self._config.get('points_per_scan', 5000)
        self._max_range = self._config.get('max_range', 10.0)
        self._noise_enable = self._config.get('noise_enable', True)
        self._sensor_height = self._config.get('sensor_height', 0.0)
        self._scan_counter = 0

        # Read the ACTUAL Habitat depth sensor intrinsics.
        # _render_360_depth() rotates the agent and calls sim.get_sensor_observations()
        # which renders using the Habitat sensor's real HFOV/resolution, then we resize
        # to _render_res.  The unprojection must use the actual sensor HFOV scaled to
        # _render_res, NOT a fictional per-view HFOV (360/N).
        #
        # The sensor HFOV and resolution are passed via config keys:
        #   sensor_hfov (float): Habitat depth sensor's HFOV in degrees (e.g. 90)
        #   sensor_width (int):  Habitat depth sensor's width  in pixels (e.g. 256)
        #   sensor_height (int): Habitat depth sensor's height in pixels (e.g. 256)
        sensor_hfov_deg = float(self._config.get('sensor_hfov', 90))
        sensor_width  = int(self._config.get('habitat_sensor_width',
                            self._config.get('sensor_width', 256)))
        sensor_height_val = int(self._config.get('habitat_sensor_height',
                                self._config.get('sensor_width', sensor_width)))
        sensor_hfov_rad = np.deg2rad(sensor_hfov_deg)
        sensor_vfov_rad = 2.0 * np.arctan(
            sensor_height_val / sensor_width * np.tan(sensor_hfov_rad / 2.0))

        # Scale intrinsics from sensor resolution → _render_res
        scale = self._render_res / sensor_width
        self._fx = 0.5 * sensor_width / np.tan(sensor_hfov_rad / 2.0) * scale
        self._fy = 0.5 * sensor_height_val / np.tan(sensor_vfov_rad / 2.0) * scale
        self._cx = (sensor_width / 2.0) * scale
        self._cy = (sensor_height_val / 2.0) * scale

        print(f"[LiDAR] Intrinsics from Habitat sensor: HFOV={sensor_hfov_deg}°, "
              f"sensor={sensor_width}x{sensor_height_val}, render_res={self._render_res}, "
              f"fx={self._fx:.2f}, fy={self._fy:.2f}, cx={self._cx:.1f}, cy={self._cy:.1f}")

    # -------------------------------------------------------------------------
    # Step 1: Render 360° depth via Habitat
    # -------------------------------------------------------------------------

    def _render_360_depth(self, position: np.ndarray,
                           rotation) -> Tuple[list, list]:
        """Render depth from N directions by rotating the agent.
        
        Uses verified Habitat API:
          sim.set_agent_state(position_list, rotation_quat)
          sim.get_sensor_observations() → {'depth': (H, W)}
        
        IMPORTANT: sim.set_agent_state() only restores body position/rotation,
        but resets sensor orientations (pitch from look_up/look_down).
        We must save and restore the full sensor states separately.
        
        Args:
            position: (3,) agent world position
            rotation: quaternion agent body rotation
            
        Returns:
            depth_views: list of N (H, W) depth arrays
            view_rotations: list of N (3, 3) rotation matrices (cam→world)
        """
        # Save FULL original state including sensor orientations (pitch).
        # sim.set_agent_state(pos, rot) only restores body pose, it resets
        # sensor orientations (pitch from look_up/look_down) to defaults.
        # We must restore the complete AgentState with reset_sensors=False.
        orig_state = self._sim.get_agent_state()

        depth_views = []
        view_rotations = []

        for i in range(self._num_views):
            yaw = i * (2.0 * np.pi / self._num_views)
            yaw_quat = quaternion.from_euler_angles(0, yaw, 0)
            view_rot = rotation * yaw_quat
            view_rotations.append(quaternion.as_rotation_matrix(view_rot))

            # Rotate agent to look in this direction
            self._sim.set_agent_state(position.tolist(), view_rot)

            # Render depth
            obs = self._sim.get_sensor_observations()
            dv = obs['depth'].squeeze().astype(np.float32)

            # Resize to target resolution if needed
            if dv.shape[0] != self._render_res or dv.shape[1] != self._render_res:
                dv = cv2.resize(dv, (self._render_res, self._render_res),
                                interpolation=cv2.INTER_NEAREST)
            depth_views.append(dv)

        # Restore original agent state.
        # CRITICAL: sensor_states in AgentState are in WORLD frame,
        # but sensor nodes expect LOCAL frame (relative to agent body).
        # We must: 1) restore body pose, 2) compute local sensor rotation.
        self._sim.set_agent_state(
            orig_state.position.tolist(), orig_state.rotation)
        # Compute local sensor rotations from world-frame sensor states
        agent = self._sim.get_agent(0)
        body_rot_inv = orig_state.rotation.inverse()
        for sensor_name, sensor_state in orig_state.sensor_states.items():
            if sensor_name in agent._sensors:
                # local_rot = inv(body_world_rot) * sensor_world_rot
                local_rot = body_rot_inv * sensor_state.rotation
                from habitat_sim.utils.common import quat_to_magnum
                agent._sensors[sensor_name].node.rotation = quat_to_magnum(local_rot)

        return depth_views, view_rotations

    # -------------------------------------------------------------------------
    # Step 2: Unproject depth views to world-frame point cloud
    # -------------------------------------------------------------------------

    def _views_to_pointcloud(self, depth_views: list,
                              view_rotations: list,
                              position: np.ndarray) -> np.ndarray:
        """Convert N pinhole depth views to world-frame 3D point cloud.
        
        Habitat camera convention (verified):
          - Pixel (u, v) with depth d
          - Camera local: x-right, y-up, z-back (OpenGL convention)
          - depth sensor returns positive distance along optical axis
          
        Args:
            depth_views: list of N (H, W) depth arrays
            view_rotations: list of N (3, 3) rotation matrices
            position: (3,) sensor world position
            
        Returns:
            points_world: (M, 3) dense point cloud
        """
        all_points = []

        for dv, R in zip(depth_views, view_rotations):
            valid = (dv > self.RANGE_MIN) & (dv < self._max_range)
            if valid.sum() == 0:
                continue

            v_idx, u_idx = np.where(valid)
            d = dv[v_idx, u_idx]

            # Unproject: pixel → camera local frame
            # Habitat OpenGL convention: x-right, y-up, z-back
            x_cam = (u_idx - self._cx) / self._fx * d       # right
            y_cam = -(v_idx - self._cy) / self._fy * d       # up (flip pixel v)
            z_cam = -d                                         # back (optical axis is -z)

            pts_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)  # (M, 3)

            # Rotate to world frame + translate
            pts_world = (R @ pts_cam.T).T + position
            all_points.append(pts_world)

        if not all_points:
            return np.zeros((0, 3), dtype=np.float32)

        return np.concatenate(all_points, axis=0).astype(np.float32)

    # -------------------------------------------------------------------------
    # Step 3: Subsample using Livox non-repetitive scan pattern
    # -------------------------------------------------------------------------

    def _subsample_scan_pattern(self, points_world: np.ndarray,
                                 position: np.ndarray) -> np.ndarray:
        """Subsample dense point cloud to Livox Mid-360 scan pattern.
        
        Livox uses a non-repetitive Lissajous (flower) pattern that covers
        the full FOV over time. Each individual frame captures a sparse
        but spatially distributed subset.
        
        Implementation: stratified random sampling across angular bins,
        with a different random seed per scan (non-repetitive property).
        
        Args:
            points_world: (N, 3) dense point cloud
            position: (3,) sensor position
            
        Returns:
            sampled: (M, 3) subsampled point cloud, M ≤ points_per_scan
        """
        if len(points_world) == 0:
            return points_world

        pts_local = points_world - position
        ranges = np.linalg.norm(pts_local, axis=1)
        valid = ranges > 0.01
        pts_local = pts_local[valid]
        ranges = ranges[valid]
        points_world = points_world[valid]

        # Compute spherical coordinates
        azimuth = np.degrees(np.arctan2(pts_local[:, 0], -pts_local[:, 2])) % 360.0
        elevation = np.degrees(np.arcsin(np.clip(pts_local[:, 1] / ranges, -1, 1)))

        # Filter to Mid-360 vertical FOV
        in_fov = (elevation >= self.VFOV_MIN) & (elevation <= self.VFOV_MAX)
        points_world = points_world[in_fov]
        azimuth = azimuth[in_fov]
        elevation = elevation[in_fov]

        if len(points_world) == 0:
            return np.zeros((0, 3), dtype=np.float32)

        n_target = min(self._points_per_scan, len(points_world))

        # Stratified sampling: divide angular space into bins,
        # sample roughly equally from each occupied bin
        self._scan_counter += 1
        rng = np.random.RandomState(self._scan_counter * 137 + 42)

        n_az_bins = 72    # 5° azimuth bins
        n_el_bins = 12    # ~5° elevation bins
        az_bins = np.digitize(azimuth, np.linspace(0, 360, n_az_bins + 1))
        el_bins = np.digitize(elevation,
                              np.linspace(self.VFOV_MIN, self.VFOV_MAX, n_el_bins + 1))
        bin_ids = az_bins * (n_el_bins + 2) + el_bins

        unique_bins = np.unique(bin_ids)
        pts_per_bin = max(1, n_target // len(unique_bins))

        selected = []
        for b in unique_bins:
            idx = np.where(bin_ids == b)[0]
            n = min(pts_per_bin, len(idx))
            selected.extend(rng.choice(idx, n, replace=False))

        # Trim or pad to target count
        if len(selected) > n_target:
            selected = list(rng.choice(selected, n_target, replace=False))
        elif len(selected) < n_target:
            remaining = np.setdiff1d(np.arange(len(points_world)), selected)
            if len(remaining) > 0:
                extra = min(n_target - len(selected), len(remaining))
                selected.extend(rng.choice(remaining, extra, replace=False))

        return points_world[np.array(selected)]

    # -------------------------------------------------------------------------
    # Step 4: Apply distance-dependent noise
    # -------------------------------------------------------------------------

    def _apply_noise(self, points_world: np.ndarray,
                      position: np.ndarray) -> np.ndarray:
        """Apply Livox Mid-360 noise model: σ(d) = 3mm + 2mm/m × d.
        
        Noise is applied radially (along range direction) as per ToF physics.
        No texture dependency — LiDAR measures time-of-flight, not stereo matching.
        """
        if not self._noise_enable or len(points_world) == 0:
            return points_world

        pts_local = points_world - position
        dists = np.linalg.norm(pts_local, axis=1)
        sigma = self.NOISE_STD_BASE + self.NOISE_STD_PER_METER * dists
        noise = np.random.normal(0, sigma)
        scale = np.clip((dists + noise) / (dists + 1e-8), 0.5, 2.0)
        return (pts_local * scale[:, np.newaxis] + position).astype(np.float32)

    # -------------------------------------------------------------------------
    # Main interface: scan()
    # -------------------------------------------------------------------------

    def scan(self, agent_state=None) -> Dict[str, np.ndarray]:
        """Perform one full LiDAR scan from current agent position.
        
        Args:
            agent_state: Optional AgentState. If None, uses current sim state.
            
        Returns:
            dict with keys:
                points_world: (N, 3) float32, world-frame point cloud
                points_local: (N, 3) float32, sensor-local point cloud
                distances: (N,) float32, range per point
                n_points: int
                timestamp: int, scan counter
                agent_position: (3,) sensor position used
                agent_rotation: quaternion rotation used
        """
        if agent_state is None:
            agent_state = self._sim.get_agent_state()

        position = agent_state.position.copy()
        position[1] += self._sensor_height  # height offset for LiDAR mount
        rotation = agent_state.rotation

        # Pipeline
        depth_views, view_rots = self._render_360_depth(position, rotation)
        pts_dense = self._views_to_pointcloud(depth_views, view_rots, position)
        pts_scan = self._subsample_scan_pattern(pts_dense, position)
        pts_scan = self._apply_noise(pts_scan, position)

        # Compute local-frame and ranges
        pts_local = pts_scan - position
        distances = np.linalg.norm(pts_local, axis=1)

        return {
            'points_world': pts_scan,
            'points_local': pts_local.astype(np.float32),
            'distances': distances.astype(np.float32),
            'n_points': len(pts_scan),
            'timestamp': self._scan_counter,
            'agent_position': position,
            'agent_rotation': rotation,
        }

    # -------------------------------------------------------------------------
    # Utility: project points to camera depth map
    # -------------------------------------------------------------------------

    def project_to_depth_map(self, points_world: np.ndarray,
                              c2w: np.ndarray, intrinsics: np.ndarray,
                              width: int, height: int,
                              max_depth: float = None) -> np.ndarray:
        """Project LiDAR world points onto camera image → sparse depth map.
        
        Used by mapper for:
          - LiDAR depth loss (L_lidar)
          - Gaussian initialization in 3-10m range
          
        Args:
            points_world: (N, 3) world-frame points
            c2w: (4, 4) camera-to-world transform
            intrinsics: (3, 3) camera intrinsics [fx,0,cx; 0,fy,cy; 0,0,1]
            width, height: image dimensions
            max_depth: optional max depth clip
            
        Returns:
            depth_map: (H, W) float32, 0 where no LiDAR point projects
        """
        return LiDARSimulator.project_to_depth_map_static(
            points_world, c2w, intrinsics, width, height,
            max_depth or self._max_range)

    @staticmethod
    def project_to_depth_map_static(points_world: np.ndarray,
                                     c2w: np.ndarray,
                                     intrinsics: np.ndarray,
                                     width: int, height: int,
                                     max_depth: float = 10.0) -> np.ndarray:
        """Static version for use without simulator instance.
        
        Args:
            points_world: (N, 3) world-frame points
            c2w: (4, 4) camera-to-world
            intrinsics: (3, 3) [fx,0,cx; 0,fy,cy; 0,0,1]
            width, height: image size
            max_depth: max depth to include
            
        Returns:
            depth_map: (H, W) float32 sparse depth map
        """
        if len(points_world) == 0:
            return np.zeros((height, width), dtype=np.float32)

        w2c = np.linalg.inv(c2w)

        # Transform to camera frame
        pts_h = np.hstack([points_world, np.ones((len(points_world), 1))])
        pts_cam = (w2c @ pts_h.T).T[:, :3]

        # Keep points in front of camera and within range
        valid = (pts_cam[:, 2] > 0.01) & (pts_cam[:, 2] < max_depth)
        pts_cam = pts_cam[valid]

        if len(pts_cam) == 0:
            return np.zeros((height, width), dtype=np.float32)

        # Project to pixel coordinates
        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]
        u = (fx * pts_cam[:, 0] / pts_cam[:, 2] + cx).astype(int)
        v = (fy * pts_cam[:, 1] / pts_cam[:, 2] + cy).astype(int)
        z = pts_cam[:, 2]

        # Filter in-bounds
        in_bounds = (u >= 0) & (u < width) & (v >= 0) & (v < height)
        u, v, z = u[in_bounds], v[in_bounds], z[in_bounds]

        # Z-buffer: sort farthest-first so closest point overwrites
        depth_map = np.zeros((height, width), dtype=np.float32)
        order = np.argsort(-z)
        depth_map[v[order], u[order]] = z[order]

        return depth_map


# =============================================================================
# RGB-D Degradation Model (RealSense D455)
# =============================================================================

class RGBDDegradationModel:
    """Physics-based depth degradation simulating Intel RealSense D455.
    
    References:
      - Intel RealSense D400 Series Datasheet (Document 337029-008)
      - Keselman et al., "Intel RealSense Stereoscopic Depth Cameras", CVPRW 2017
    
    Models four physical phenomena:
      1. Range cutoff: structured light pattern becomes unresolvable > 3m
      2. Distance noise: σ(d) = σ_base + k × d² (disparity → depth conversion)
      3. Texture dropout: stereo matching fails on low-gradient regions
      4. Edge artifacts: depth discontinuities cause half-occlusion noise
    """

    def __init__(self, config: Dict = None):
        """
        Args:
            config: dict with optional keys:
                max_range (float): effective max depth, default 3.0m
                min_range (float): min depth, default 0.3m
                noise_base (float): base noise σ, default 0.001m
                noise_quadratic (float): quadratic noise coeff, default 0.004
                texture_grad_threshold (float): gradient threshold, default 10.0
                dropout_max_prob (float): max dropout probability, default 0.5
                edge_noise_mult (float): edge noise multiplier, default 3.0
        """
        config = config or {}
        self.max_range = config.get('max_range', 3.0)
        self.min_range = config.get('min_range', 0.3)
        self.noise_base = config.get('noise_base', 0.001)
        self.noise_quadratic = config.get('noise_quadratic', 0.004)
        self.texture_grad_threshold = config.get('texture_grad_threshold', 10.0)
        self.dropout_max_prob = config.get('dropout_max_prob', 0.5)
        self.edge_noise_mult = config.get('edge_noise_mult', 3.0)

    def degrade(self, depth: np.ndarray, rgb: np.ndarray) -> np.ndarray:
        """Apply physics-based degradation to clean GT depth.
        
        Args:
            depth: (H, W) float32 GT depth in meters (from Habitat)
            rgb: (H, W, 3) RGB image, uint8 or float32 [0,1]
            
        Returns:
            degraded: (H, W) float32 degraded depth (0 = invalid/no reading)
        """
        H, W = depth.shape
        out = depth.copy()

        # --- 1. Range cutoff ---
        # Structured light pattern unresolvable beyond max_range
        out[depth > self.max_range] = 0.0
        out[depth < self.min_range] = 0.0
        valid = out > 0

        # --- 2. Distance-dependent noise: σ(d) = σ_base + k × d² ---
        # From stereo matching: disparity error → depth error scales as d²
        if valid.sum() > 0:
            d = out[valid]
            sigma = self.noise_base + self.noise_quadratic * d * d
            out[valid] = d + np.random.normal(0, sigma)

        # --- 3. Texture-dependent dropout ---
        # Stereo matching requires texture. Low gradient → matching failure → no depth.
        if rgb.dtype != np.uint8:
            if rgb.max() <= 1.0:
                rgb_u8 = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
            else:
                rgb_u8 = rgb.astype(np.uint8)
        else:
            rgb_u8 = rgb

        gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        tex_mag = np.sqrt(gx**2 + gy**2)

        # Dropout probability: high at low texture, zero at high texture
        dropout_prob = np.zeros((H, W), dtype=np.float32)
        low_tex = tex_mag < self.texture_grad_threshold
        dropout_prob[low_tex] = self.dropout_max_prob * (
            1.0 - tex_mag[low_tex] / self.texture_grad_threshold)

        # Compound with distance: far + low texture = worst case
        dist_factor = np.clip(out / self.max_range, 0, 1)
        dropout_prob *= (0.5 + 0.5 * dist_factor)

        dropout = np.random.random((H, W)) < dropout_prob
        out[dropout] = 0.0

        # --- 4. Edge artifacts ---
        # Depth discontinuities cause half-occlusion: one camera sees surface, other doesn't
        still_valid = out > 0
        if still_valid.sum() > 100:
            lap = np.abs(cv2.Laplacian(out, cv2.CV_32F))
            thr = np.percentile(lap[still_valid], 90)
            edges = (lap > thr) & still_valid

            if edges.sum() > 0:
                d_e = out[edges]
                sig = (self.noise_base + self.noise_quadratic * d_e**2) * self.edge_noise_mult
                out[edges] = d_e + np.random.normal(0, sig)

        # Clamp to valid range
        out = np.clip(out, 0, self.max_range)
        out[out < self.min_range] = 0.0

        return out
