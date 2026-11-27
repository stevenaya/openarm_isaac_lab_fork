# OpenArm Isaac Lab

[![IsaacSim](https://img.shields.io/badge/IsaacSim-6.2.0-silver.svg)](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/index.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-3.0.0-silver)](https://isaac-sim.github.io/IsaacLab)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://docs.python.org/3/whatsnew/3.12.html)
[![Linux platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/22.04/)
[![License](https://img.shields.io/badge/license-Apache2.0-yellow.svg)](https://opensource.org/license/apache-2-0)

## Tasks

This package provides OpenArm manipulation environments for Isaac Lab 3.0.0, Isaac Sim 6.2.0 and Python 3.12. The tasks use the OpenArm 2026.11.26 USD library. Select `isaacsim_physx` or `newton_mjwarp` with Isaac Lab’s `physics=` preset. Cell Reach enables contact with its tabletop and enclosure on both backends. Set `env.scene.robot.spawn.workstation_collisions=false` to turn that contact off for an experiment. Each robot instance enables the corresponding USD variant.

| Task ID | Robot and objective |
| --- | --- |
| `Isaac-Reach-OpenArm-v0` | V1 single-arm reaching |
| `Isaac-Reach-OpenArm-Bi-v0` | V1 bimanual reaching |
| `Isaac-Reach-OpenArm-V2-Bi-v0` | V2 pedestal, two TCP targets |
| `Isaac-Reach-OpenArm-V2-Cell-v0` | V2 workstation, two TCP targets and a held lift |
| `Isaac-Lift-Cube-OpenArm-v0` | V1 single-arm cube lifting |
| `Isaac-Open-Drawer-OpenArm-v0` | V1 single-arm drawer opening |

Each task also provides a `-Play-v0` configuration. [Single-arm reach](video/openarm-reach-demo.gif) · [Bimanual reach](video/openarm-bi-reach-demo.gif) · [Cube lift](video/openarm-lift-demo.gif) · [Drawer opening](video/openarm-drawer-demo.gif)

## Installation

Install [Isaac Lab v3.0.0](https://github.com/isaac-sim/IsaacLab/releases/tag/v3.0.0) with the Isaac Sim extra. For a source installation on Linux:

```bash
git clone --depth 1 --branch v3.0.0 https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab
uv sync --frozen --python 3.12 --extra isaacsim
source .venv/bin/activate
cd ..
git clone --branch isaaclab-3.0-sim-6.2 https://github.com/enactic/openarm_isaac_lab.git
cd openarm_isaac_lab
uv pip install -e source/openarm
isaaclab list_envs --keyword OpenArm
```

The default installation includes RSL-RL. To use the supplied RL-Games or skrl configurations, include `--extra rl-games` or `--extra skrl` in the Isaac Lab sync command before installing OpenArm.

The first run downloads the fixed OpenArm asset revision from Hugging Face. A private dataset requires a Hugging Face login with read access. The same revision supports anonymous downloads once public. For offline use or a local USD mirror, see [asset setup](docs/external_usd_assets.md).

## Train and play

```bash
isaaclab train --rl_library rsl_rl --task Isaac-Reach-OpenArm-V2-Bi-v0 --num_envs 64 physics=isaacsim_physx
isaaclab play --rl_library rsl_rl --task Isaac-Reach-OpenArm-V2-Bi-Play-v0 --num_envs 4 --checkpoint /path/to/model.pt --viz kit physics=isaacsim_physx
```

For Newton, use the same task ID and change the backend:

```bash
isaaclab train --rl_library rsl_rl --task Isaac-Reach-OpenArm-V2-Bi-v0 --num_envs 64 physics=newton_mjwarp
```

To exercise reset, observations, actions and rewards without training:

```bash
python scripts/tools/smoke_tasks.py --task Isaac-Reach-OpenArm-V2-Cell-v0 --num-envs 2 --steps 120 --vary-actions --report /tmp/openarm-cell.json
```

## Related links

* Read the [documentation](https://docs.openarm.dev/)
* Join the community on [Discord](https://discord.gg/FsZaZ4z3We)
* Contact us through <openarm@enactic.ai>

## License

[Apache License 2.0](LICENSE.txt)

Copyright 2025 Enactic, Inc.

## Code of Conduct

All participation in the OpenArm project is governed by our [Code of Conduct](CODE_OF_CONDUCT.md).
