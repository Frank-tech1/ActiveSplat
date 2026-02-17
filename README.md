# LiDAR-Guided Gaussian Splatting for Active 3D Reconstruction in Sensor-Degraded Environments

A LiDAR-enhanced extension to [ActiveSplat](https://github.com/dmar-bonn/ActiveSplat) that improves active 3D reconstruction through place-and-release initialization and visibility-aware planning.

## Core Contributions

1. **LiDAR-Guided Gaussian Initialization** — A place-and-release strategy that uses simulated LiDAR point clouds to initialize 3D Gaussians in RGB-D blind spots (far-field, reflective, and textureless regions), providing geometric scaffolding without ongoing depth supervision.

2. **Visibility-Aware Planning** — An observation indicator (`rgb_observed`) that decouples the planner from the mapper by distinguishing photometrically confirmed Gaussians from LiDAR-only initializations, preventing the planner from falsely treating LiDAR-filled regions as fully reconstructed.

3. **Trajectory-Independent Evaluation Protocol** — A fixed-viewpoint evaluation framework that samples test cameras uniformly from the scene's navigable area, eliminating trajectory bias present in standard keyframe-based evaluation.

4. **Discovery of the Supervision Trap** — Empirical evidence that applying continuous LiDAR depth loss (naive fusion) degrades reconstruction quality compared to initialization-only use, revealing a fundamental tension between geometric supervision and photometric optimization in 3DGS.

## Supported Datasets

| Dataset | Format | Scenes Tested |
|---------|--------|---------------|
| Gibson | `.glb` | Skokloster Castle, Van Gogh Room, Apartment 1 |
| Replica | `.ply` | office_0, room_0, office_1 |
| Matterport3D | `.glb` | 17DRP5sb8fy |

## Environment

Developed and tested on:

| Component | Version |
|-----------|---------|
| OS | Ubuntu 24.04 LTS |
| GPU | NVIDIA RTX 5070 Ti Laptop (16 GB) |
| CUDA | 12.8 |
| Python | 3.11 |
| PyTorch | 2.11.0+cu128 |
| ROS | Noetic (via conda) |
| Conda env | `activesplat-5070ti` |

## Setup

### 1. Create conda environment and install dependencies

```bash
conda create -n activesplat-5070ti python=3.11
conda activate activesplat-5070ti

# PyTorch with CUDA 12.8
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128

# Core dependencies
pip install -r requirements.txt

# Build submodules
cd submodules/diff-gaussian-rasterization && pip install -e . && cd ../..
cd submodules/simple-knn && pip install -e . && cd ../..
```

### 2. Build the ROS catkin workspace

```bash
cd ~/catkin_ws
catkin_make
source devel/setup.bash
```

### 3. Download scene data

**Gibson** — Place `.glb` scene files under `data/scene_datasets/gibson/`:
```
data/scene_datasets/gibson/skokloster-castle.glb
data/scene_datasets/gibson/apartment_1.glb
data/scene_datasets/gibson/van-gogh-room.glb
```

**Replica** — Download via Habitat:
```bash
python -m habitat_sim.utils.datasets_download --uids replica_cad_dataset \
    --data-path data/replica_v1/
```

**Matterport3D** — Requires signing the [Terms of Use](https://niessner.github.io/Matterport/). Download individual scenes and place under `data/mp3d/v1/tasks/`.

## Usage

### Running Experiments

```bash
source ~/catkin_ws/devel/setup.bash

# Gibson Baseline (RGB-D only)
roslaunch activesplat habitat.launch \
    config:=config/datasets/gibson_baseline_realistic.json \
    scene_id:=skokloster-castle \
    step_num:=2000 remark:=castle_baseline

# Gibson Ours (LiDAR-assisted)
roslaunch activesplat habitat.launch \
    config:=config/datasets/gibson_lidar_final.json \
    scene_id:=skokloster-castle \
    step_num:=2000 remark:=castle_ours

# Replica
roslaunch activesplat habitat.launch \
    config:=config/datasets/replica_lidar_final.json \
    scene_id:=room_0 \
    step_num:=2000 remark:=replica_room0_ours

# Matterport3D
roslaunch activesplat habitat.launch \
    config:=config/datasets/mp3d_lidar_final.json \
    scene_id:=17DRP5sb8fy \
    step_num:=2000 remark:=mp3d_ours
```

Optional flags: `hide_planner_windows:=1 hide_mapper_windows:=1 planner_seed:=42`

### Key Configuration Files

| Config | Description |
|--------|-------------|
| `gibson_baseline_realistic.json` | Baseline: RGB-D with realistic sensor degradation |
| `gibson_lidar_final.json` | Ours: LiDAR init-only (lambda=0), 5000 pts/scan |
| `replica_baseline_realistic.json` | Baseline on Replica |
| `replica_lidar_final.json` | Ours on Replica |
| `mp3d_baseline_realistic.json` | Baseline on MP3D |
| `mp3d_lidar_final.json` | Ours on MP3D |

### Evaluation

```bash
# 1. Generate trajectory-independent test viewpoints
python scripts/generate_fixed_testset.py \
    --scene_id skokloster-castle \
    --format gibson \
    --n_points 50 --n_orientations 4 \
    --output_dir data/fixed_testset/skokloster-castle

# 2. Fixed-viewpoint evaluation (PSNR, SSIM, LPIPS, DL1, Coverage)
python scripts/eval_fixed_viewpoints.py \
    --testset_dir data/fixed_testset/skokloster-castle \
    --results results/<experiment_dir> \
    --labels "Ours"

# 3. Trajectory-based evaluation (keyframe-based)
python scripts/eval_comprehensive.py \
    --results results/<experiment_dir>

# 4. Zone-based evaluation (textured / low-texture / far)
python scripts/eval_zone.py \
    --testset_dir data/fixed_testset/skokloster-castle \
    --results results/<experiment_dir>
```

## Project Structure

```
ActiveSplat/
├── config/
│   ├── datasets/               # Experiment JSON configs (all ablations)
│   └── env/                    # Habitat environment configs
├── launch/
│   └── habitat.launch          # ROS launch file
├── scripts/
│   ├── nodes/
│   │   ├── mapper_node.py      # ROS mapper node
│   │   └── planner_node.py     # ROS planner node (configurable seed)
│   ├── generate_fixed_testset.py
│   ├── eval_fixed_viewpoints.py
│   ├── eval_comprehensive.py
│   └── eval_zone.py
├── src/
│   ├── dataloader/             # Habitat-sim loader (Gibson/Replica/MP3D)
│   ├── mapper/splatam/         # SplaTAM with LiDAR depth loss & naive fusion
│   ├── planner/                # Planner with rgb_observed visibility filter
│   ├── visualizer/             # Top-down map, free_map, height clipping
│   └── lidar_simulator.py      # 6-face LiDAR depth rendering
└── requirements.txt
```

## Acknowledgement

Built upon [ActiveSplat](https://github.com/dmar-bonn/ActiveSplat) (Zhong et al.) and [ActiveGS](https://github.com/dmar-bonn/active-gs) (Jin et al., IEEE RA-L 2025). Additional components from [SplaTAM](https://github.com/spla-tam/SplaTAM), [MonoGS](https://github.com/muskie82/MonoGS), and [GaussianSurfels](https://github.com/turandai/gaussian_surfels).

## License

See [LICENSE](LICENSE).
