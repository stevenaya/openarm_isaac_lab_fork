"""Open a component-library entry in Isaac Sim's full USD viewer."""

import argparse
import asyncio
import math
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--asset", choices=["v1_single", "v1_bimanual", "v2_bimanual", "v2_cell"], default="v2_cell")
parser.add_argument("--collisions", action="store_true", help="Show cooked colliders as a gray solid model")
parser.add_argument("--capture", type=Path, help="Save one viewport image after opening")
parser.add_argument("--inspector", action="store_true", help="Open the native joint drive inspector")
parser.add_argument("--eye", nargs=3, type=float, default=None, help="Camera eye position")
parser.add_argument("--target", nargs=3, type=float, default=None, help="Camera look-at target")
parser.add_argument("--finger-armature", type=float, default=None, help="Override finger joint armature in kg m^2 for this Inspector session")
args = parser.parse_args()
if args.finger_armature is not None:
    if not args.inspector or not args.asset.startswith("v2_"):
        parser.error("--finger-armature requires --inspector with a V2 asset")
    if not math.isfinite(args.finger_armature) or args.finger_armature < 0:
        parser.error("--finger-armature must be finite and nonnegative")

sys.argv.extend(["--/exts/omni.services.transport.server.http/http/enabled=false",
                 "--/exts/omni.services.transport.server.http/https/enabled=false",
                 "--/app/runLoops/main/rateLimitEnabled=true",
                 "--/app/runLoops/main/rateLimitFrequency=60"])

import isaacsim
from isaacsim import SimulationApp

experience = Path(isaacsim.__file__).parent / "apps/isaacsim.exp.full.kit"
app = SimulationApp({"headless": False}, experience=str(experience))

import omni.kit.app
import omni.usd
from omni.kit.viewport.utility import frame_viewport_prims, get_active_viewport

from openarm.tasks.manager_based.openarm_manipulation.asset_paths import asset_usd_path

asset = asset_usd_path(args.asset)


async def open_asset():
    context = omni.usd.get_context()
    success, error = await context.open_stage_async(str(asset))
    if not success:
        raise RuntimeError(error)
    for _ in range(10):
        await omni.kit.app.get_app().next_update_async()
    context.get_stage().SetEditTarget(context.get_stage().GetSessionLayer())
    robot = context.get_stage().GetDefaultPrim()
    robot.GetVariantSet("PhysX").SetVariantSelection("Enabled")
    root = str(robot.GetPath())
    if args.collisions:
        from gray_collision_preview import show_gray_colliders
        root, count = await show_gray_colliders(context.get_stage())
        print("Gray collision shapes", count, flush=True)
    frame_viewport_prims(get_active_viewport(), [root])
    if args.asset == "v2_cell" or args.eye or args.target:
        from isaacsim.core.utils.viewports import set_camera_view
        eye = args.eye or [-2.7, -2.4, 2.4]
        target = args.target or [0.4, 0.0, 1.05]
        set_camera_view(eye=list(eye), target=list(target), camera_prim_path=str(get_active_viewport().camera_path))
    import carb.settings
    from omni.physx.bindings import _physx as physics_settings
    settings = carb.settings.get_settings()
    settings.set_int(physics_settings.SETTING_DISPLAY_COLLIDERS, 0)
    settings.set_bool("/app/runLoops/main/rateLimitEnabled", True)
    settings.set_int("/app/runLoops/main/rateLimitFrequency", 60)
    print("Preview frame cap", settings.get("/app/runLoops/main/rateLimitFrequency"), flush=True)
    for _ in range(45):
        await omni.kit.app.get_app().next_update_async()
    if args.inspector:
        from native_joint_inspector import open_joint_inspector
        await open_joint_inspector(context, finger_armature=args.finger_armature)
    print("USD preview ready", asset, "collisions=" + str(args.collisions), flush=True)
    if args.capture:
        from omni.kit.viewport.utility import capture_viewport_to_file
        args.capture.parent.mkdir(parents=True, exist_ok=True)
        capture = capture_viewport_to_file(get_active_viewport(), str(args.capture))
        await capture.wait_for_result()
        print("Viewport image saved", args.capture, flush=True)


opening = asyncio.ensure_future(open_asset())
next_frame = time.perf_counter()
while app.is_running():
    app.update()
    if opening.done():
        opening.result()
    next_frame += 1.0 / 60.0
    remaining = next_frame - time.perf_counter()
    if remaining > 0:
        time.sleep(remaining)
    else:
        next_frame = time.perf_counter()
app.close()
