"""FreeCAD compatibility: the netgen Python API that FreeCAD's FEM workbench uses.

FreeCAD meshes with netgen only through Python: src/Mod/Fem/femmesh/netgentools.py
writes a script that runs in a separate interpreter (conda-forge's smesh builds its
own netgen, so FreeCAD links no netgen library). This test runs that script's calls,
with FreeCAD's default meshing parameters, and the node-order tables FreeCAD uses to
convert netgen elements to SMESH ones.
"""
import os
import tempfile

import numpy as np
import pyngcore as ngcore
from netgen import config, meshing, occ

# FreeCAD shows the netgen version in its FEM preferences
assert config.version

# Elements per node count that FreeCAD converts (netgentools.py order_face and
# order_volume); a node count outside these tables raises a KeyError in FreeCAD
FACE_NP = {3, 6, 4, 8}
VOLUME_NP = {4, 10, 8, 20, 5, 13, 6, 15}

# FreeCAD's defaults (femobjects/mesh_netgen.py) with the "Moderate" fineness, as
# get_meshing_parameters() passes them: every key must still be a MeshingParameters
# keyword
PARAMS = {
    "optimize3d": "cmdDmustm",
    "optimize2d": "smcmSmcmSmcm",
    "optsteps3d": 5,
    "optsteps2d": 3,
    "opterrpow": 2.0,
    "blockfill": True,
    "filldist": 0.1,
    "safety": 5.0,
    "relinnersafety": 3.0,
    "uselocalh": True,
    "grading": 0.3,
    "delaunay": True,
    "delaunay2d": False,
    "maxh": 0.5,
    "minh": 0.0,
    "startinsurface": False,
    "checkoverlap": True,
    "checkoverlappingboundary": True,
    "checkchartboundary": True,
    "curvaturesafety": 2,
    "segmentsperedge": 1,
    "elsizeweight": 0.2,
    "parthread": True,
    "perfstepsstart": 1,  # MESHCONST_ANALYSE
    "perfstepsend": 6,  # MESHCONST_OPTVOLUME
    "giveuptol2d": 200,
    "giveuptol": 10,
    "giveuptolopenquads": 15,
    "maxoutersteps": 10,
    "starshapeclass": 5,
    "baseelnp": 0,
    "sloppy": 10,
    "badellimit": 175,
    "check_impossible": False,
    "only3D_domain_nr": 0,
    "secondorder": True,
    "elementorder": 1,
    "quad_dominated": False,
    "try_hexes": False,
    "inverttets": False,
    "inverttrigs": False,
    "parallel_meshing": True,
    "nthreads": 2,
    "closeedgefac": 2,
}


def node_counts(arr):
    """Nodes per element, from the "np" field of older netgen or from "type"."""
    if "np" in arr.dtype.names:
        return arr["np"]
    return meshing.ElementNP[arr["type"]]


def run_netgen(brep_file, zrefine, second_order_linear):
    """The meshing steps of FreeCAD's run_netgen(), in its order."""
    geom = occ.OCCGeometry(brep_file)
    ngcore.SetNumThreads(2)

    # mesh regions: local sizes on sub-shapes
    shape = geom.shape
    shape.faces.faces[0].maxh = 0.25
    shape.edges.edges[0].maxh = 0.25
    shape.vertices.vertices[0].maxh = 0.25

    if zrefine:
        for sol in shape.solids:
            bottom = sol.faces.Min(occ.Z)
            top = sol.faces.Max(occ.Z)
            bottom.Identify(top, "bot-top", type=occ.IdentificationType.CLOSESURFACES)

    with ngcore.TaskManager():
        meshing.SetMessageImportance(0)
        geom = occ.OCCGeometry(shape)
        geom.Glue()
        mesh = geom.GenerateMesh(mp=meshing.MeshingParameters(**PARAMS))
        if zrefine:
            mesh.ZRefine("bot-top", np.arange(0.25, 1, 0.25))

    if second_order_linear:
        mesh.SetGeometry(None)
    mesh.SecondOrder()

    coords = mesh.Coordinates()
    edges = mesh.Elements1D().NumPy()
    faces = mesh.Elements2D().NumPy()
    volumes = mesh.Elements3D().NumPy()

    # the record fields FreeCAD reads
    assert coords.shape[1] == 3
    for arr in (edges, faces, volumes):
        for name in ("nodes", "index"):
            assert name in arr.dtype.names
    assert edges.size and faces.size and volumes.size

    # netgen 6.2.2608 replaced the "np" field of surface and volume elements by
    # "type"; meshing.ElementNP maps a type to its node count
    np_faces = set(node_counts(faces).tolist())
    np_volumes = set(node_counts(volumes).tolist())
    assert np_faces <= FACE_NP, np_faces
    assert np_volumes <= VOLUME_NP, np_volumes
    # FreeCAD flattens the node arrays with nodes != 0: the slots past an element's
    # node count must be zero
    for arr, counts in ((faces, node_counts(faces)), (volumes, node_counts(volumes))):
        nodes = arr["nodes"]
        assert nodes.shape[1] >= counts.max()
        assert all((row[:n] != 0).all() and not row[n:].any() for row, n in zip(nodes, counts))
    # second order edges carry 3 nodes
    assert set((edges["nodes"] != 0).sum(axis=1).tolist()) == {3}
    # every node index is a valid 1-based coordinate row
    for arr in (edges, faces, volumes):
        nodes = arr["nodes"]
        assert nodes.max() <= len(coords) and nodes[nodes != 0].min() >= 1
    return np_faces, np_volumes


with tempfile.TemporaryDirectory() as tmp:
    # FreeCAD passes the shape as a BREP file
    brep = os.path.join(tmp, "shape.brep")
    occ.Box(occ.Pnt(0, 0, 0), occ.Pnt(1, 1, 1)).WriteBrep(brep)

    # plain tetrahedra: second order gives tet10 and trig6
    faces, volumes = run_netgen(brep, zrefine=False, second_order_linear=False)
    assert faces == {6} and volumes == {10}, (faces, volumes)
    faces, volumes = run_netgen(brep, zrefine=False, second_order_linear=True)
    assert faces == {6} and volumes == {10}, (faces, volumes)

    # ZRefine turns the box into prisms; second order must give 15-node prisms
    # (penta15), which FreeCAD's node-order table expects, never 18-node ones
    faces, volumes = run_netgen(brep, zrefine=True, second_order_linear=False)
    assert 15 in volumes and 18 not in volumes, volumes

print("FreeCAD FEM netgen API: OK")
