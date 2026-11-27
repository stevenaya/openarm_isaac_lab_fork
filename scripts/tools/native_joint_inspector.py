"""Open Isaac's native Physics Inspector in drive-position mode."""
import omni.kit.app
import omni.ui as ui
import carb.settings

async def open_joint_inspector(context, finger_armature=None):
    manager = omni.kit.app.get_app().get_extension_manager()
    manager.set_extension_enabled_immediate('omni.physx.supportui', True)
    from omni.physxsupportui.bindings import _physxSupportUi as support
    from pxr import UsdPhysics, PhysxSchema, Gf
    stage = context.get_stage()
    stage.GetSessionLayer().timeCodesPerSecond = 60
    stage.GetSessionLayer().framesPerSecond = 60
    if not any(p.IsA(UsdPhysics.Scene) for p in stage.Traverse()):
        scene = UsdPhysics.Scene.Define(stage, '/PreviewPhysics')
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0., 0., -1.))
        scene.CreateGravityMagnitudeAttr(9.81)
    armature_joints = []
    for prim in stage.Traverse():
        if finger_armature is not None and prim.IsA(UsdPhysics.RevoluteJoint) and prim.GetName() in {
            f'openarm_{side}_finger_joint{index}' for side in ['left', 'right'] for index in [1, 2]
        }:
            PhysxSchema.PhysxJointAPI.Apply(prim).CreateArmatureAttr(finger_armature)
            armature_joints.append(str(prim.GetPath()))
        if prim.IsA(UsdPhysics.Scene):
            scene_api = PhysxSchema.PhysxSceneAPI.Apply(prim)
            scene_api.CreateTimeStepsPerSecondAttr(120)
            scene_api.CreateSolverTypeAttr('TGS')
            scene_api.CreateEnableGPUDynamicsAttr(False)
            scene_api.CreateBroadphaseTypeAttr('MBP')
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            articulation_api = PhysxSchema.PhysxArticulationAPI.Apply(prim)
            articulation_api.CreateSolverPositionIterationCountAttr(32)
            articulation_api.CreateSolverVelocityIterationCountAttr(1)
        for kind in ['angular', 'linear']:
            if prim.HasAPI(UsdPhysics.DriveAPI, kind):
                drive = UsdPhysics.DriveAPI.Get(prim, kind)
                drive.CreateTargetPositionAttr(float(drive.GetTargetPositionAttr().Get() or 0.))
                drive.CreateTargetVelocityAttr(float(drive.GetTargetVelocityAttr().Get() or 0.))
    if finger_armature is not None:
        if len(armature_joints) != 4:
            raise RuntimeError(f'Expected four V2 finger joints, found {armature_joints}')
        print('Finger armature', finger_armature, 'kg m^2', armature_joints, flush=True)
    settings = carb.settings.get_settings()
    settings.set_bool(support.SETTINGS_PHYSICS_INSPECTOR_ENABLED, False)
    settings.set_bool(support.SETTINGS_PHYSICS_INSPECTOR_ENABLED, True)
    from pxr import UsdPhysics
    from omni.physx.bindings._physx import SETTING_UPDATE_TO_USD
    settings.set_bool(SETTING_UPDATE_TO_USD, True)
    root = str(next(p.GetPath() for p in context.get_stage().Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)))
    context.get_selection().set_selected_prim_paths([root], False)
    window = None
    for _ in range(30):
        await omni.kit.app.get_app().next_update_async()
        window = ui.Workspace.get_window('Physics Inspector: ###PhysicsInspector1')
        if window is not None and hasattr(window, '_model_inspector'):
            break
    if window is None or not hasattr(window, '_model_inspector'):
        raise RuntimeError('Native Physics Inspector window did not initialize')
    model = window._model_inspector
    model.set_selected_paths([root])
    window._inspector_toolbar.label_selection.model.set_value(root)
    model.get_control_type_model().set_value(str(int(support.PhysXInspectorModelControlType.JOINT_DRIVE)))
    for _ in range(10):
        await omni.kit.app.get_app().next_update_async()
    from omni.physxsupportui import get_physx_supportui_private_interface
    backend = get_physx_supportui_private_interface()
    backend.enable_inspector_authoring_mode()
    from omni import timeline
    timeline.get_timeline_interface().set_target_framerate(60)
    timeline.get_timeline_interface().play()
    for _ in range(30):
        await omni.kit.app.get_app().next_update_async()
    print('Inspector state', backend.get_inspector_state(), 'selection', model.get_inspected_prim_string_model().as_string, flush=True)
    print('Physics Inspector ready:', root, 'Joint Drives Target Position', flush=True)
    return window
