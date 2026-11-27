# OpenArm robot assets

The tasks load the four entries from the OpenArm USD Library in the [HF dataset](https://huggingface.co/datasets/enactic/openarm-isaac-assets/tree/7e7365002f47be8c860094998b0db43ab7577664/OpenArm_Library). The integration pins release 2026.11.26 by commit and selects the PhysX or Newton variant for the active simulation backend on each robot instance. The ROS bridge defaults to disabled. In Newton all four models disable self-collision. The Newton USD disables the 16 static workstation colliders. Cell Reach enables them on the scene instance before physics initialization, so the arms interact with the work surface and enclosure. Use `env.scene.robot.spawn.workstation_collisions=false` for a no-workstation-contact run. Finger colliders stay active for contact with task objects.

The first task configuration downloads the shared library through Hugging Face Hub. Subsequent launches reuse its cache. Set `HF_HUB_OFFLINE=1` for offline runs after downloading the library. The Hub uses the user's existing credentials when access to a private dataset is required.

To use an unpacked library, set `OPENARM_USD_DIR` to the directory containing the four entry USDs, `assemblies/`, `components/`, and `runnables/`:

```bash
export OPENARM_USD_DIR=/path/to/OpenArm_Library/usd
```

Position drives inherit the gains and limits authored in USD. V1 Reach uses its task-specific gravity setting. V2 Reach uses the wrist grasp frames, and the Cell task initializes the physical base and moving lift relative to the workstation. The V1 TCP sits 95 mm along the hand's local Z axis. Policy action and observation order are defined by each task.

For the optional URDF forward-kinematics comparison, set `OPENARM_SOURCE_DIR` to the matching asset generator's `sources/` directory.
