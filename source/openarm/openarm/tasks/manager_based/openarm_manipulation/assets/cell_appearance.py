"""Set the enclosure appearance without changing collision geometry."""

from pxr import UsdShade, UsdGeom

PANEL_OPACITY = {"solid": 1.0, "transparent": 0.18, "hidden": 0.0}


def set_cell_panel_mode(stage, cell_path, mode):
    opacity = PANEL_OPACITY[mode]
    root = stage.GetPrimAtPath(cell_path)
    targets = root.GetRelationship("openarm:panelMaterial").GetTargets()
    if len(targets) != 1:
        raise ValueError(f"Cell panel material is missing at {cell_path}")
    shader = UsdShade.Shader.Get(stage, targets[0].AppendChild("Shader"))
    shader.GetInput("opacity").Set(opacity)
    for path in root.GetRelationship("openarm:panelVisual").GetTargets():
        UsdGeom.Imageable(stage.GetPrimAtPath(path)).GetVisibilityAttr().Set(
            "invisible" if mode == "hidden" else "inherited"
        )
