"""Render V2/Cell camera RGB and check camera mounting during robot motion.

Camera intrinsics and reference transforms come from USD. Test lights, objects,
render products and motion live only in the in-memory scene.
"""
import argparse
import json
from pathlib import Path
import sys
import traceback

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--asset', choices=['v2_bimanual', 'v2_cell'], required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--motion-check', action='store_true')
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'width': 1280, 'height': 720, 'multi_gpu': False})
report = {'asset': args.asset, 'state': 'starting', 'cameras': {}, 'test_scene': 'DomeLight 700, distant light 1200, colored boxes; not saved to assets'}
try:
    import numpy as np
    from PIL import Image
    from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Sdf
    import omni.usd
    import omni.replicator.core as rep
    from isaacsim.core.api import World
    from isaacsim.core.experimental.prims import Articulation
    from isaacsim.core.utils.stage import add_reference_to_stage

    from openarm.tasks.manager_based.openarm_manipulation.asset_paths import asset_usd_path

    asset = asset_usd_path(args.asset)
    world = World(stage_units_in_meters=1., physics_dt=1/120, rendering_dt=1/30, backend='numpy', device='cpu')
    world.get_physics_context().enable_gpu_dynamics(False)
    world.get_physics_context().set_broadphase_type('MBP')
    world.get_physics_context().set_physx_update_transformations_settings(update_to_usd=True)
    add_reference_to_stage(asset, '/World/Robot').GetVariantSet('PhysX').SetVariantSelection('Enabled')
    stage = omni.usd.get_context().get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    UsdLux.DomeLight.Define(stage, '/World/TestLight').CreateIntensityAttr(700.)
    sun = UsdLux.DistantLight.Define(stage, '/World/TestSun')
    sun.CreateIntensityAttr(1200.)
    UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-35, -20, -30))

    def box(name, position, scale, color):
        cube = UsdGeom.Cube.Define(stage, '/World/TestProps/' + name)
        cube.CreateSizeAttr(1.)
        cube.AddTranslateOp().Set(Gf.Vec3d(*position))
        cube.AddScaleOp().Set(Gf.Vec3f(*scale))
        material = UsdShade.Material.Define(stage, '/World/TestMaterials/' + name)
        shader = UsdShade.Shader.Define(stage, str(material.GetPath()) + '/Shader')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.7)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)

    if args.asset == 'v2_bimanual':
        box('table', (.5, 0, .38), (.8, .65, .04), (.3, .3, .3))
        positions = [(.45, .10, .44), (.65, -.10, .44), (.3, -.12, .44)]
    else:
        positions = [(.64, .10, 1.08), (.73, -.10, 1.08), (.45, 0, 1.08)]
    if args.asset == 'v2_cell':
        for i, position in enumerate([(.45, .3, 1.6), (.65, -.3, 1.6)]):
            light = UsdLux.SphereLight.Define(stage, f'/World/TestInteriorLight_{i}')
            light.CreateRadiusAttr(.01)
            light.CreateIntensityAttr(150000.)
            UsdGeom.Xformable(light.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(*position))
        report['test_scene'] += '; two interior sphere lights 150000'
    for name, position, color in zip(['red', 'green', 'blue'], positions, [(1., .02, .02), (.02, 1., .02), (.02, .02, 1.)]):
        box(name, position, (.075, .075, .08), color)

    world.reset()
    robot = Articulation('/World/Robot')
    names = list(robot.dof_names)
    target = np.zeros(len(names))
    for side in ['left', 'right']:
        target[names.index(f'openarm_{side}_joint4')] = np.pi/2
    robot.set_dof_positions(target[None, :])
    robot.set_dof_velocities(np.zeros_like(target)[None, :])

    camera_paths = {}
    root = stage.GetPrimAtPath('/World/Robot')
    for relation in root.GetRelationships():
        if relation.GetName().startswith('openarm:cameras:'):
            targets = relation.GetTargets()
            assert len(targets) == 1
            camera_paths[relation.GetName().split(':')[-1]] = str(targets[0])
    assert len(camera_paths) == (5 if args.asset == 'v2_cell' else 4)
    renderers = {}
    for key, path in camera_paths.items():
        prim = stage.GetPrimAtPath(path)
        camera = UsdGeom.Camera(prim)
        width, height = prim.GetAttribute('openarm:defaultResolution').Get()
        product = rep.create.render_product(path, (width, height))
        rgb = rep.AnnotatorRegistry.get_annotator('rgb')
        rgb.attach([product.path])
        renderers[key] = (product, rgb)
        f, ha, va = camera.GetFocalLengthAttr().Get(), camera.GetHorizontalApertureAttr().Get(), camera.GetVerticalApertureAttr().Get()
        actual_k = [width*f/ha, height*f/va, width/2, height/2]
        np.testing.assert_allclose(actual_k, prim.GetAttribute('openarm:intrinsics').Get(), rtol=1e-6, atol=1e-4)
        report['cameras'][key] = {'path': path, 'resolution': [width, height], 'intrinsics': actual_k, 'vertical_fov_deg': float(np.rad2deg(2*np.arctan(va/(2*f))))}

    def tick(count):
        for _ in range(count):
            robot.set_dof_position_targets(target[None, :])
            world.step(render=True)

    def world_pose(path):
        return np.array(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T

    def capture(label):
        rep.orchestrator.step(rt_subframes=8, pause_timeline=False)
        result = {}
        for key, (_, rgb) in renderers.items():
            data = np.asarray(rgb.get_data())
            width, height = report['cameras'][key]['resolution']
            assert data.shape[:2] == (height, width) and data.shape[2] >= 3, (key, data.shape)
            data = data[:, :, :3].copy()
            assert np.isfinite(data).all(), key
            Image.fromarray(data.astype(np.uint8)).save(args.output / f'{label}_{key}.png')
            result[key] = {'mean_rgb': data.mean(axis=(0,1)).tolist(), 'std': float(data.std()), 'world_pose': world_pose(camera_paths[key]).tolist()}
        report[label + '_capture'] = result
        for key, item in result.items():
            assert item['std'] > 2, (key, item)
        return result

    tick(36)
    report['home'] = capture('home')
    report['initial_joint_positions'] = dict(zip(names, map(float, robot.get_dof_positions().numpy()[0])))
    before_lift = world_pose('/World/Robot/openarm_cell_lifter_link') if args.asset == 'v2_cell' else None
    if args.motion_check:
        for side, sign in [('left', 1), ('right', -1)]:
            target[names.index(f'openarm_{side}_finger_joint1')] = sign*.70
        tick(36)
        report['open_gripper'] = capture('open')
        for side, sign in [('left', 1), ('right', -1)]:
            target[names.index(f'openarm_{side}_joint6')] = sign*.20
        if args.asset == 'v2_cell':
            target[names.index('openarm_cell_lifter_joint')] = .10
        tick(90)
        report['moved'] = capture('moved')
        for key in camera_paths:
            old = np.array(report['home'][key]['world_pose'])
            new = np.array(report['moved'][key]['world_pose'])
            delta = new[:3,3]-old[:3,3]
            report['moved'][key]['translation_delta_m'] = delta.tolist()
            if key == 'ceiling' or (key.startswith('head_') and args.asset == 'v2_bimanual'):
                np.testing.assert_allclose(new, old, atol=2e-5)
            elif key.startswith('head_'):
                lift_delta = world_pose('/World/Robot/openarm_cell_lifter_link')[:3,3]-before_lift[:3,3]
                np.testing.assert_allclose(delta, lift_delta, atol=2e-5)
                assert delta[2] > .04, delta
            else:
                assert np.linalg.norm(new[:3,:3]-old[:3,:3]) > .05
        report['final_joint_positions'] = dict(zip(names, map(float, robot.get_dof_positions().numpy()[0])))
    left = world_pose(camera_paths['head_left'])
    right = world_pose(camera_paths['head_right'])
    report['stereo_baseline_m'] = float(np.linalg.norm(left[:3,3]-right[:3,3]))
    assert abs(report['stereo_baseline_m']-.063) < 1e-6
    report['state'] = 'passed'
    # The temporary stage owns all render products; release them together on close.
    rep.orchestrator.stop()
    world.stop()
    World.clear_instance()
except Exception:
    report['state'] = 'failed'
    report['error'] = traceback.format_exc()
    print(report['error'], flush=True)
finally:
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'state': report['state'], 'output': str(args.output)}), flush=True)
    app.close(wait_for_replicator=False)
