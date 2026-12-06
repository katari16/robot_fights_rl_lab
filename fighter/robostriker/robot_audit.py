"""Record the author's URDF and the colliders actually imported into PhysX."""

from collections import Counter
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

URDF_SHA256 = "45b6c2203ce1ca0f78c16b3040d62515ebd57b48a217369de20cbee593b5d0fc"


def audit_robot(env):
    from pxr import Usd, UsdPhysics
    path = Path(env.cfg.scene.robot_A.spawn.asset_path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != URDF_SHA256:
        raise ValueError("The RoboStriker URDF differs from the verified release")
    if Path(env.cfg.scene.robot_B.spawn.asset_path).resolve() != path.resolve():
        raise ValueError("The two fighters must use the same released URDF")
    xml = ET.parse(path).getroot()
    colliders = []
    root = env.sim.stage.GetPrimAtPath("/World/envs/env_0/robotA")
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            collision = UsdPhysics.CollisionAPI(prim)
            colliders.append({"path": str(prim.GetPath()), "type": prim.GetTypeName(),
                              "enabled": collision.GetCollisionEnabledAttr().Get()})
    if not colliders:
        raise ValueError("No imported robot colliders found")
    robot = env.scene["robot_A"]
    result = {"asset": "RoboStriker author release: assets/unitree_description/urdf/g1/main.urdf",
              "urdf_sha256": digest,
              "joint_types": dict(Counter(j.get("type") for j in xml.findall("joint"))),
              "urdf_collision_geometry": dict(Counter(c.find("geometry")[0].tag for c in xml.findall("./link/collision"))),
              "replace_cylinders_with_capsules": env.cfg.scene.robot_A.spawn.replace_cylinders_with_capsules,
              "self_collision": env.cfg.scene.robot_A.spawn.articulation_props.enabled_self_collisions,
              "imported_colliders": colliders,
              "joint_names": robot.joint_names,
              "actuators": {k: type(v).__name__ for k, v in robot.actuators.items()}}
    for name in ("joint_stiffness", "joint_damping", "joint_armature", "joint_effort_limits", "joint_vel_limits"):
        value = getattr(robot.data, name, None)
        if value is not None:
            result[name] = value[0].cpu().tolist()
    return result


def show_collision_geometry(env):
    """Draw exact collider copies, driven by measured link poses, without physics."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    stage = env.sim.stage
    cache = UsdGeom.XformCache()
    tracked = []
    for name, robot_name, color in (("robotA", "robot_A", (0.10, 0.70, 0.62)),
                                    ("robotB", "robot_B", (0.65, 0.35, 0.85))):
        root = stage.GetPrimAtPath(f"/World/envs/env_0/{name}")
        robot = env.scene[robot_name]
        bodies = {}
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            body_name = str(prim.GetPath()).split("/")[5]
            body_prim = stage.GetPrimAtPath(f"/World/envs/env_0/{name}/{body_name}")
            if body_name not in bodies:
                xform = UsdGeom.Xform.Define(stage, f"/World/CollisionView/{name}/{body_name}")
                transform = xform.AddTransformOp()
                bodies[body_name] = xform.GetPath()
                tracked.append((robot, robot.body_names.index(body_name), transform))
            shape_path = str(bodies[body_name]) + "/shape_" + str(len(stage.GetPrimAtPath(bodies[body_name]).GetChildren()))
            if prim.IsA(UsdGeom.Capsule):
                original = UsdGeom.Capsule(prim)
                shape = UsdGeom.Capsule.Define(stage, shape_path)
                shape.CreateRadiusAttr(original.GetRadiusAttr().Get())
                shape.CreateHeightAttr(original.GetHeightAttr().Get())
                shape.CreateAxisAttr(original.GetAxisAttr().Get())
            elif prim.IsA(UsdGeom.Sphere):
                shape = UsdGeom.Sphere.Define(stage, shape_path)
                shape.CreateRadiusAttr(UsdGeom.Sphere(prim).GetRadiusAttr().Get())
            else:
                raise ValueError(f"Unsupported imported collider: {prim.GetTypeName()}")
            relative, _ = cache.ComputeRelativeTransform(prim, body_prim)
            UsdGeom.Xformable(shape).AddTransformOp().Set(relative)
            shape.CreateDisplayColorAttr([color])
            shape.CreateDisplayOpacityAttr([1.0])
        # Visibility does not change articulation instances or collider APIs.
        UsdGeom.Imageable(root).MakeInvisible()

    def update():
        for robot, index, transform in tracked:
            pos = robot.data.body_pos_w[0, index].cpu().tolist()
            quat = robot.data.body_quat_w[0, index].cpu().tolist()
            matrix = Gf.Matrix4d(1.0)
            matrix.SetRotate(Gf.Quatd(quat[0], Gf.Vec3d(*quat[1:])))
            matrix.SetTranslateOnly(Gf.Vec3d(*pos))
            transform.Set(matrix)
    update()
    return update


def color_fighters(env):
    """Apply team materials at the robot roots without changing instancing."""
    from pxr import Sdf, UsdShade
    stage = env.sim.stage
    for name, color in (("robotA", (0.10, 0.62, 0.55)), ("robotB", (0.55, 0.30, 0.80))):
        path = f"/World/TeamMaterials/{name}"
        material = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, path + "/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.65)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        root = stage.GetPrimAtPath(f"/World/envs/env_0/{name}")
        UsdShade.MaterialBindingAPI.Apply(root).Bind(material, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
