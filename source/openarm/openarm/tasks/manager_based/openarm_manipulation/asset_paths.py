"""Resolve OpenArm release assets and articulation frames."""
import os
from functools import lru_cache
from pathlib import Path

ASSET_REPO = "enactic/openarm-isaac-assets"
ASSET_REVISION = "7e7365002f47be8c860094998b0db43ab7577664"
MODELS = ("v1_single", "v1_bimanual", "v2_bimanual", "v2_cell")


@lru_cache(maxsize=1)
def _published_library():
    from huggingface_hub import snapshot_download

    snapshot = snapshot_download(
        repo_id=ASSET_REPO, repo_type="dataset", revision=ASSET_REVISION,
        allow_patterns=["OpenArm_Library/usd/**"],
    )
    return Path(snapshot) / "OpenArm_Library" / "usd"


def asset_usd_path(case):
    if case not in MODELS:
        raise ValueError(f"Unknown OpenArm configuration: {case}")
    override = os.environ.get("OPENARM_USD_DIR")
    directory = Path(override).expanduser().resolve() if override else _published_library()
    path = directory / f"openarm_{case}.usd"
    if not path.is_file():
        raise FileNotFoundError(f"Missing OpenArm entry: {path}")
    return str(path)


def asset_source_directory(usd_path):
    """Locate optional URDF inputs for source/FK checks, not runtime loading."""
    path = Path(usd_path).absolute()
    if (path.parent / 'source.urdf').is_file():
        return path.parent
    case = next((key for key in MODELS if path.stem == 'openarm_' + key), None)
    if case:
        source_root = Path(os.environ.get('OPENARM_SOURCE_DIR', path.parent.parent / 'sources'))
        directory = source_root / case
        if (directory / 'source.urdf').is_file():
            return directory
    raise FileNotFoundError('Set OPENARM_SOURCE_DIR to the matching description build’s sources directory for URDF comparison')


def cell_structure(usd_path, physics_variant='PhysX'):
    """Read fixed root and lifter from USD, including self-contained HF packages."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(usd_path))
    if not stage or not stage.GetDefaultPrim():
        raise ValueError(f"Invalid Cell USD: {usd_path}")
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        stage.GetDefaultPrim().GetVariantSet(physics_variant).SetVariantSelection("Enabled")
    anchors = [UsdPhysics.Joint(p) for p in stage.Traverse()
               if p.IsA(UsdPhysics.FixedJoint) and not UsdPhysics.Joint(p).GetBody0Rel().GetTargets()]
    if len(anchors) != 1 or len(anchors[0].GetBody1Rel().GetTargets()) != 1:
        raise ValueError(f"Expected one fixed world anchor in {usd_path}")
    base_path = anchors[0].GetBody1Rel().GetTargets()[0]
    lifters = [UsdPhysics.Joint(p) for p in stage.Traverse()
               if p.IsA(UsdPhysics.PrismaticJoint) and p.GetName().endswith('lifter_joint')]
    if len(lifters) != 1 or len(lifters[0].GetBody1Rel().GetTargets()) != 1:
        raise ValueError(f"Expected one lifter in {usd_path}")
    base = stage.GetPrimAtPath(base_path)
    lifter_body = lifters[0].GetBody1Rel().GetTargets()[0]
    moving = {lifter_body}
    joints = [UsdPhysics.Joint(p) for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)]
    while True:
        expanded = moving | {child for joint in joints
                             if any(parent in moving for parent in joint.GetBody0Rel().GetTargets())
                             for child in joint.GetBody1Rel().GetTargets()}
        if expanded == moving:
            break
        moving = expanded
    moving_mass = sum(UsdPhysics.MassAPI(stage.GetPrimAtPath(path)).GetMassAttr().Get() for path in moving)
    root_path = stage.GetDefaultPrim().GetPath()
    environment = stage.GetPrimAtPath(root_path.AppendChild('Environment'))
    if not environment:
        raise ValueError(f'Missing Cell static environment in {usd_path}')
    guides = stage.GetPrimAtPath(lifter_body).GetRelationship('physics:filteredPairs').GetTargets()
    transform = Gf.Transform(UsdGeom.XformCache().GetLocalToWorldTransform(base))
    quat = transform.GetRotation().GetQuat()
    return {'base_path': str(base_path), 'base_name': base_path.name,
            'base_mass_kg': UsdPhysics.MassAPI(base).GetMassAttr().Get(),
            'moving_mass_kg': moving_mass, 'gravity_force_N': moving_mass * 9.81,
            'environment_relative': str(environment.GetPath().MakeRelativePath(root_path)),
            'environment_position': tuple(UsdGeom.XformCache().GetLocalToWorldTransform(environment).ExtractTranslation()),
            'guide_colliders': [str(p.MakeRelativePath(root_path)) for p in guides if p.HasPrefix(environment.GetPath())],
            'position': tuple(transform.GetTranslation()),
            'orientation': (*quat.GetImaginary(), quat.GetReal()),
            'lifter_joint': lifters[0].GetPrim().GetName(),
            'lifter_body': lifters[0].GetBody1Rel().GetTargets()[0].name}


def _runtime_usd_cfg(cfg):
    """Select the release variant using the resolved scene physics backend."""
    from isaaclab.sim import SimulationContext
    from isaaclab_newton.physics import NewtonCfg
    from isaaclab_newton.sim.schemas import MujocoRigidBodyCfg
    from isaaclab_physx.physics import PhysxCfg

    physics = SimulationContext.instance().cfg.physics
    if isinstance(physics, NewtonCfg):
        props = MujocoRigidBodyCfg(gravcomp=1.0) if cfg.rigid_props and cfg.rigid_props.disable_gravity else None
        cfg = cfg.replace(variants={"Newton": "Enabled"}, rigid_props=props)
    elif isinstance(physics, PhysxCfg):
        cfg = cfg.replace(variants={"PhysX": "Enabled"})
    else:
        raise ValueError(f"Unsupported OpenArm physics backend: {type(physics).__name__}")
    return cfg


def apply_mujoco_gripper_settings(robot):
    """Author the gripper settings for Newton's MuJoCo solver on a spawned robot.

    The Newton variant carries the finger material and coupling, and leaves the contact, coupling
    and stop response to the solver. These are the values of the asset's MuJoCo variant, which the
    asset's runtime notes list for Newton scenes that grasp objects.
    """
    from pxr import Sdf, Usd, UsdPhysics

    def author(prim, schema, values):
        prim.AddAppliedSchema(schema)
        for name, value in values.items():
            kind = Sdf.ValueTypeNames.Int if isinstance(value, int) else Sdf.ValueTypeNames.DoubleArray
            prim.CreateAttribute(name, kind).Set(value)

    for prim in Usd.PrimRange(robot):
        if prim.IsA(UsdPhysics.Joint) and "finger_joint" in prim.GetName():
            author(prim, "MjcJointAPI", {"mjc:solreflimit": [0.02, 1.0], "mjc:solimplimit": [0.9, 0.95, 0.001, 0.5, 2.0]})
            if prim.GetRelationship("newton:mimicJoint").GetTargets():
                author(prim, "MjcEqualityJointAPI", {"mjc:solref": [0.005, 1.0], "mjc:solimp": [0.95, 0.99, 0.001, 0.5, 2.0]})
        elif prim.HasAPI(UsdPhysics.CollisionAPI) and prim.GetName().startswith("finger_"):
            author(prim, "MjcCollisionAPI", {"mjc:condim": 4, "mjc:priority": 1, "mjc:solref": [0.005, 1.0]})


def spawn_openarm(prim_path, cfg, translation=None, orientation=None, **kwargs):
    from isaaclab.sim import spawn_from_usd

    cfg = _runtime_usd_cfg(cfg)
    prim = spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    if "Newton" in cfg.variants:
        apply_mujoco_gripper_settings(prim)
    return prim


def spawn_usd_at_articulation_root(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Place the physical root at init_state while preserving the static enclosure.

    Lab uses init_state for both the asset container and its articulation root.
    These frames differ when the Cell entry is normalized for publication.
    Resolve the internal base transform so both old and normalized USDs work.
    """
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(cfg.usd_path)
    base = stage.GetPrimAtPath(cell_structure(cfg.usd_path)["base_path"])
    root = stage.GetDefaultPrim()
    if not base or not root:
        raise ValueError(f"Missing Cell entry or articulation root in {cfg.usd_path}")
    cache = UsdGeom.XformCache()
    base_in_asset = cache.GetLocalToWorldTransform(base) * cache.GetLocalToWorldTransform(root).GetInverse()
    position = translation if translation is not None else (0., 0., 0.)
    rotation = orientation if orientation is not None else (0., 0., 0., 1.)
    desired = Gf.Matrix4d().SetRotate(Gf.Quatd(rotation[3], Gf.Vec3d(*rotation[:3])))
    desired.SetTranslateOnly(Gf.Vec3d(*position))
    placement = Gf.Transform(base_in_asset.GetInverse() * desired)
    quat = placement.GetRotation().GetQuat()
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file

    cfg = _runtime_usd_cfg(cfg)
    prim = spawn_from_usd_file(
        prim_path, cfg.usd_path, cfg, translation=tuple(placement.GetTranslation()),
        orientation=(*quat.GetImaginary(), quat.GetReal()), **kwargs,
    )
    if "Newton" in cfg.variants:
        # Newton takes a non-identity world-side pose of a world anchor as absolute coordinates,
        # which would leave the robot at the asset origin instead of in its environment.
        # With an identity pose it derives the anchor from the placed base body.
        for joint in Usd.PrimRange(prim):
            if joint.IsA(UsdPhysics.FixedJoint) and not UsdPhysics.Joint(joint).GetBody0Rel().GetTargets():
                UsdPhysics.Joint(joint).GetLocalPos0Attr().Set(Gf.Vec3f(0.0))
                UsdPhysics.Joint(joint).GetLocalRot0Attr().Set(Gf.Quatf(1.0))
        apply_mujoco_gripper_settings(prim)
    if cfg.hide_walls_from_camera:
        for wall in Usd.PrimRange(prim.GetChild("Environment")):
            if wall.GetName() in ("front_wall", "left_wall", "right_wall"):
                UsdGeom.PrimvarsAPI(wall).CreatePrimvar("hideForCamera", Sdf.ValueTypeNames.Bool).Set(True)
    if cfg.workstation_collisions is not None:
        for shape in Usd.PrimRange(prim.GetChild("Environment")):
            if shape.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(shape).CreateCollisionEnabledAttr().Set(cfg.workstation_collisions)
    return prim
