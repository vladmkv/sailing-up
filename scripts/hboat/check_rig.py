"""Check the saved rig in Blender, including evaluated geometry, not just shape keys."""

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def geometry(obj, graph):
    evaluated = obj.evaluated_get(graph)
    mesh = evaluated.to_mesh()
    try:
        vertices = [evaluated.matrix_world @ v.co for v in mesh.vertices]
        tree = BVHTree.FromPolygons(vertices, [p.vertices[:] for p in mesh.polygons])
        return vertices, tree
    finally:
        evaluated.to_mesh_clear()


def ends(vertices):
    # Only the evaluated tube follows the switch; spline.points stays at Basis.
    def centre(z):
        ring = [p for p in vertices if abs(p.z-z)<.025]
        return sum(ring, Vector()) / len(ring)

    return centre(min(p.z for p in vertices)), centre(max(p.z for p in vertices))


def sheerline(hull):
    bm = bmesh.new()
    bm.from_mesh(hull.data)
    rim = sorted({(v.co.y,v.co.x) for e in bm.edges if e.is_boundary
                  for v in e.verts if v.co.x >= 0})
    bm.free()
    return tuple(zip(*rim))


def check(scene, control, swapped, rim):
    bpy.context.window.scene = scene
    assert scene.objects['Aluminium mast'] == control
    graph = bpy.context.evaluated_depsgraph_get()
    deck = scene.objects['Cambered deck']
    forestay = scene.objects['Forestay'].data.splines[0].points[0].co.xyz
    assert 1.575 <= forestay.y - 1.890 <= 1.585
    sails = {o.name: geometry(o,graph)[1] for o in scene.objects
             if o.type == 'MESH' and o.name.startswith(('Mainsail','Jib','Spinnaker'))}
    assert len(sails) == 2
    for side, sign in [('Port',-1),('Starboard',1)]:
        spreader = scene.objects[f'Spreader | {side}'].data.splines[0].points
        root, tip = (p.co.xyz for p in spreader)
        wires = []
        for kind in ('Cap','Lower'):
            name = f'{kind} shroud | {side}'
            vertices, wire = geometry(scene.objects[name],graph)
            wires.append(wire)
            base, upper = ends(vertices)
            forward = (kind == 'Lower') == swapped
            assert abs(base.y - (.59 if forward else .47)) < .0001 and sign*base.x > 0
            hit, point, _, _ = deck.ray_cast((base.x,base.y,2),(0,0,-1))
            assert hit and (base-point).length < .0001
            assert 0 <= np.interp(base.y,*rim)-abs(base.x) <= .075
            assert 2.85 <= (forestay-base).xy.length <= 3.25
            fixed = scene.objects[name].data.splines[0].points[-1].co.xyz
            assert (upper-fixed).length < .0001
            if kind == 'Lower':
                assert 0 < root.z-upper.z <= .20
                assert 3.32 <= upper.z-1.60 <= 3.62
            else:
                assert abs(upper.z-8.645) < .10
                assert min((p-tip).length for p in vertices) < .01
            buckle = scene.objects[f'{kind} turnbuckle | {side}']
            start, end = ends(geometry(buckle,graph)[0])
            target = tip if kind == 'Cap' else upper
            assert (start-base).length < .0001
            assert (end-base-(target-base).normalized()*.18).length < .0001
            for sail, surface in sails.items():
                assert not surface.overlap(wire), (name,sail,swapped)
        assert not wires[0].overlap(wires[1]), (side,swapped)
    print(scene.name, 'lower forward:', swapped, 'passed')


if __name__ == '__main__':
    if not bpy.app.background:
        raise RuntimeError('Run against the saved boat in background mode')
    mast = bpy.data.objects['Aluminium mast']
    rim = sheerline(bpy.data.objects['H-Boat | hull'])
    switch = 'Lower shrouds forward'
    assert len(bpy.data.scenes) == 2 and mast[switch] is False
    for value in (False, True, False):
        mast[switch] = value
        mast.update_tag()
        bpy.context.view_layer.update()
        for trim in bpy.data.scenes:
            check(trim, mast, value, rim)
