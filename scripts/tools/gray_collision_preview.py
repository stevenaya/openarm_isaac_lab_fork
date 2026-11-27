"""Render cooked colliders as gray meshes in a temporary USD session layer."""
import asyncio
import numpy as np
from pxr import Usd, UsdGeom, UsdShade, UsdPhysics, UsdUtils, PhysicsSchemaTools, Gf, Sdf, Vt
import omni.kit.app

_motion_subscription = None

from omni.physx import get_physx_cooking_interface
from omni.physx.bindings._physx import PhysxCollisionRepresentationResult

async def show_gray_colliders(stage):
    cache = UsdGeom.XformCache()
    stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
    cooking = get_physx_cooking_interface()
    colliders = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)
                 and p.GetAttribute('physics:collisionEnabled').Get() is not False]
    geometry = []
    for p in colliders:
        mat = np.asarray(cache.GetLocalToWorldTransform(p)).T
        meshes = []
        if p.IsA(UsdGeom.Mesh):
            approx = UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get()
            if approx in ('convexHull', 'convexDecomposition'):
                future = asyncio.get_running_loop().create_future()
                def done(result, hulls):
                    if future.done():
                        return
                    if result != PhysxCollisionRepresentationResult.RESULT_VALID:
                        future.set_exception(RuntimeError(str(p.GetPath()) + ': ' + str(result)))
                        return
                    result_meshes = []
                    for hull in hulls:
                        vertices = [[v.x, v.y, v.z] for v in hull.vertices]
                        ids = list(hull.indices)
                        faces = []
                        for poly in hull.polygons:
                            q = ids[poly.index_base:poly.index_base + poly.num_vertices]
                            faces.extend([[q[0], q[i], q[i + 1]] for i in range(1, len(q) - 1)])
                        result_meshes.append((vertices, faces))
                    future.set_result(result_meshes)
                cooking.request_convex_collision_representation(
                    stage_id=stage_id, collision_prim_id=PhysicsSchemaTools.sdfPathToInt(str(p.GetPath())),
                    run_asynchronously=True, on_result=done)
                meshes = await asyncio.wait_for(future, 60.)
            else:
                m = UsdGeom.Mesh(p); ids = list(m.GetFaceVertexIndicesAttr().Get()); offset = 0; faces = []
                for count in m.GetFaceVertexCountsAttr().Get():
                    q = ids[offset:offset + count]; offset += count
                    faces.extend([[q[0], q[i], q[i + 1]] for i in range(1, count - 1)])
                meshes = [(m.GetPointsAttr().Get(), faces)]
        elif p.IsA(UsdGeom.Cube):
            h = UsdGeom.Cube(p).GetSizeAttr().Get() / 2.
            v = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]]) * h
            f = [[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]]
            meshes = [(v, f)]
        else:
            raise ValueError('Unsupported collider shape: ' + str(p.GetPath()))
        for v, f in meshes:
            v = np.asarray(v); geometry.append((v @ mat[:3,:3].T + mat[:3,3], f, str(p.GetPath()), cache.GetLocalToWorldTransform(p).GetInverse()))
    stage.SetEditTarget(stage.GetSessionLayer())
    UsdGeom.Imageable(stage.GetDefaultPrim()).MakeInvisible()
    root = UsdGeom.Xform.Define(stage, '/CollisionPreview')
    material = UsdShade.Material.Define(stage, '/CollisionPreview/Gray')
    shader = UsdShade.Shader.Define(stage, '/CollisionPreview/Gray/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.45))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.8)
    shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    followers = []
    for i, (v, f, source, initial_inverse) in enumerate(geometry):
        m = UsdGeom.Mesh.Define(stage, f'/CollisionPreview/part_{i:03}')
        m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(v, dtype=np.float32)))
        m.CreateFaceVertexCountsAttr([3] * len(f))
        m.CreateFaceVertexIndicesAttr(np.asarray(f).ravel().tolist())
        m.CreateSubdivisionSchemeAttr('none');m.CreateDoubleSidedAttr(True)
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(material)
        m.GetPrim().SetCustomDataByKey('openarm:sourceCollider', source)
        op = m.AddTransformOp()
        op.Set(Gf.Matrix4d(1.))
        followers.append((op, stage.GetPrimAtPath(source), initial_inverse))
    def follow_motion(event):
        cache.Clear()
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            for op, source, initial_inverse in followers:
                if source.IsValid():
                    matrix = initial_inverse * cache.GetLocalToWorldTransform(source)
                    if op.Get() != matrix:
                        op.Set(matrix)
    global _motion_subscription
    _motion_subscription = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(follow_motion)
    return str(root.GetPath()), len(geometry)
