"""Open the spherical LFRic time series as a radially stretched cutaway.

Use Run Script in ParaView's Python Shell, or launch ParaView with
``--script=path/to/paraview_lfric.py``. The script reads the PVD file in
the output directory next to it.
"""

from pathlib import Path

from paraview import simple as pv


RADIAL_EXAGGERATION = 500.0


def prepare_view(filename: Path, exaggeration: float):
    """Show a temperature-coloured cutaway at the last available time."""
    atmosphere = pv.PVDReader(registrationName="LFRic atmosphere", FileName=str(filename))

    radius = pv.Calculator(Input=atmosphere, Function="mag(coords)", ResultArrayName="radius")
    radius.UpdatePipeline()
    surface_radius, outer_radius = radius.PointData["radius"].GetRange()
    pv.Delete(radius)
    if surface_radius <= 0 or outer_radius <= surface_radius:
        raise ValueError("Expected a spherical shell centred at the origin.")

    merged = pv.CleantoGrid(registrationName="Merge coincident points", Input=atmosphere, Tolerance=0.0)
    stretched = pv.Calculator(
        registrationName=f"Radial stretch ({exaggeration:g}x)",
        Input=merged,
        CoordinateResults=1,
        Function=(f"(({surface_radius:.17g} + {exaggeration:.17g} * "
                  f"(mag(coords) - {surface_radius:.17g})) / mag(coords)) * coords"),
    )
    cutaway = pv.Clip(registrationName="Atmosphere cutaway", Input=stretched, ClipType="Plane", Invert=1)
    cutaway.ClipType.Origin = [0, 0, 0]
    cutaway.ClipType.Normal = [1, 0, 0]
    surface = pv.ExtractSurface(Input=cutaway)
    # The exported cells have mixed winding. Orient the display surface
    # consistently so all panels are lit from the correct side.
    shaded = pv.GenerateSurfaceNormals(registrationName="Oriented cutaway surface", Input=surface, Consistency=1, FlipNormals=1)

    scene = pv.GetAnimationScene()
    scene.UpdateAnimationUsingDataTimeSteps()
    scene.AnimationTime = atmosphere.TimestepValues[-1]

    view = pv.GetActiveViewOrCreate("RenderView")
    pv.HideAll(view)
    display = pv.Show(shaded, view)
    display.Representation = "Surface"
    pv.ColorBy(display, ("POINTS", "potential_temperature"))
    display.RescaleTransferFunctionToDataRange()
    display.SetScalarBarVisibility(view, True)
    legend = pv.GetScalarBar(pv.GetColorTransferFunction("potential_temperature"), view)
    legend.Title = "Potential temperature"
    legend.ComponentTitle = ""
    legend.Orientation = "Horizontal"
    legend.WindowLocation = "Lower Center"
    legend.ScalarBarLength = 0.32
    legend.TitleFontSize = 12
    legend.LabelFontSize = 10
    legend.AutomaticLabelFormat = 0
    legend.LabelFormat = "%.2f"
    legend.RangeLabelFormat = "%.2f"
    pv.HideInteractiveWidgets(proxy=cutaway.ClipType)

    stretched_radius = surface_radius + exaggeration * (outer_radius - surface_radius)
    view.CameraFocalPoint = [0, 0, 0]
    view.CameraPosition = [3 * stretched_radius, -1.5 * stretched_radius, stretched_radius]
    view.CameraViewUp = [0, 0, 1]
    view.CameraParallelProjection = 1
    pv.ResetCamera(view)
    pv.Render(view)
    return shaded, view


if __name__ == "__main__":
    pvd_file = Path(__file__).resolve().parent / "output" / "lfric_irksome.pvd"
    prepare_view(pvd_file, RADIAL_EXAGGERATION)
