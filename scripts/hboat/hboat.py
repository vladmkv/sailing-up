"""International H-Boat. Bare shell to the iron keel joint, not a mould template."""

from math import hypot, radians, tan
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


# IHA A1.2 p.1, mm. Station, deck x/z, half-widths from VL1 through VL7.5,
# D1..4 lengths, V0.5/1/1.5 heights, outer bottom. None = no printed intersection.
# Parenthesized offsets and uncertain entries are handled separately below.
ROWS = [
    (-1.5, 427, 633, [427,395,201], [None,43,280,421], [288,342], 270),
    (-1, 525, 625, [525,505,404], [None,166,394,524], [196,239,346], 174),
    (-0.5, 618, 618, [618,600,530,294], [73,272,492,618], [112,152,226], 84),
    (0, 704, 612, [704,689,635,477,0], [162,363,580,705], [33,74,135], 0),
    (0.5, 782, 606, [782,768,724,605,300], [242,447,662,784], [-42,0,56], -205),
    (1, 851, 602, [851,841,801,703,479], [313,520,734,855], [-111,-67,-12], -244),
    (1.5, 913, 600, [913,903,869,785,607,226], [376,585,799,919], [-172,-127,-74], -273),
    (2, 967, 599, [967,959,929,854,696,387], [430,640,854,974], [-226,-180,-126], -322),
    (2.5, 1012, 600, [1012,1005,978,912,772,503,71], [477,686,903,1023], [-275,-226,-171], -365),
    (3, 1046, 601, [1046,1042,1018,960,834,587,197], [515,723,944,1062], [-317,-265,-207], -407),
    (3.5, 1072, 603, [1072,1070,1050,995,879,646,288,4], [544,752,977,1093], [-351,-296,-236], -450),
    (4, 1088, 607, [1089,1089,1071,1020,910,686,344,34,21,17], [566,772,998,1115], [-376,-318,-256], -600),
    (4.5, 1092, 612, [1093,1092,1078,1029,922,706,374,66,54,51], [577,783,1008,1123], [-392,-331,-268], -600),
    (5, 1085, 618, [1086,1087,1069,1018,912,704,380,85,75,71], [581,782,1002,1114], [-400,-335,-269], -600),
    (5.5, 1064, 626, [1064,1058,1036,982,874,674,368,92,80,76], [576,771,975,1081], [-400,-332,-262], -600),
    (6, 1032, 635, [1030,1015,985,925,817,623,338,79,65,58], [563,747,932,1030], [-391,-319,-244], -600),
    (6.5, 993, 644, [989,965,924,857,745,558,297,44,28,14], [543,713,879,970], [-377,-299,-216], -546),
    (7, 944, 655, [934,901,851,777,660,484,242], [515,669,813,901], [-352,-267,-174], -446),
    (7.5, 884, 667, [869,827,769,686,566,397,176], [476,612,738,825], [-317,-220,-108], -404),
    (8, 818, 680, [796,745,678,588,466,304,96], [424,545,658,743], [-264,-154,-17], -360),
    (8.5, 736, 695, [708,650,577,481,358,201,5], [359,468,570,653], [-192,-60,108], -304),
    (9, 651, 712, [612,549,469,370,246,93], [285,384,478,560], [-98,60,268], -227),
    (9.5, 555, 729, [505,437,353,250,127], [199,291,380,459], [25,218,476], -126),
    (10, 449, 748, [388,316,231,127,5], [103,192,275,351], [180,420,748], 0),
    (10.5, 330, 768, [259,187,100,0], [None,85,163,236], [383,693], 156),
    (11, 198, 789, [122,50], [None,None,46,111], [668], 366),
]
LEVELS = [600, 450, 300, 150, 0, -150, -300, -450, -487.5, -525]
RAYS = [(150,450,-450), (300,900,-450), (450,1090,-150), (600,1090,150)]

# Estimated blends to the narrow aft spine using the paired keel-line values,
# parenthesized intersections and A1.1 profile. No rudder blade.
AFT = {
    0.5: [(70,-62), (44,-81), (33,-150)],
    1: [(95,-127), (62,-150), (40,-205)],
    1.5: [(80,-191), (38,-218), (20,-258)],
    2: [(80,-247), (35,-271), (16,-300)],
    2.5: [(34,-324), (15,-356)],
    3: [(48,-351), (19,-375)],
    3.5: [(55,-388), (22,-411)],
}


def offsets(row):
    n, beam, deck, widths, diagonals, heights, bottom = row
    points = [(beam, deck)]
    if n != 10:
        points.append((0, bottom))
    points.extend((x, z) for x, z in zip(widths, LEVELS) if x and bottom <= z < deck)
    points.extend((x, z) for x, z in zip([150, 300, 450], heights) if z < deck)
    for d, (top, x, z) in zip(diagonals, RAYS, strict=True):
        if d is not None:
            t = d / hypot(x, top - z)
            points.append((x*t, top + t*(z-top)))
    return list(dict.fromkeys(points))


def interpolate(t, values, target):
    """Cubic Hermite interpolation along the first axis, through every sample."""
    t = np.asarray(t)
    i = np.clip(np.searchsorted(t, target) - 1, 0, len(t)-2)
    delta = (t[i+1] - t[i]).reshape((-1,) + (1,)*(values.ndim-1))
    u = (target - t[i]).reshape(delta.shape) / delta
    if np.any(np.diff(t) <= 0):
        raise ValueError("Repeated or reversed interpolation sample")
    slope = np.gradient(values, t, axis=0)
    if values.ndim == 2:
        # Natural cubic section: continuous curvature even at unevenly spaced offsets.
        h = np.diff(t)
        secant = np.diff(values, axis=0)/h[:,None]
        matrix = np.diag(2*(h[:-1]+h[1:])) + np.diag(h[1:-1], 1) + np.diag(h[1:-1], -1)
        second = np.zeros_like(values)
        second[1:-1] = np.linalg.solve(matrix, 6*np.diff(secant, axis=0))
        slope[:-1] = secant - h[:,None]*(2*second[:-1]+second[1:])/6
        slope[-1] = secant[-1] + h[-1]*second[-2]/6
    return (values[i] + u*u*(3-2*u)*(values[i+1]-values[i])
            + delta*u*(1-u)*((1-u)*slope[i]-u*slope[i+1]))


def root_width(y):
    # A1.3, VL8. Nose 1470 mm ahead of frame 4, trailing edge 99 mm aft.
    percent = (840-y) * 100 / 1569
    return np.interp(percent, [0,2.5,5,10,20,30,40,50,60,70,80,90,100],
                     [0,21,31.2,45.6,63.5,72.3,75,73,66.3,57.5,41.5,23.2,0])


def section(row):
    n = row[0]
    points = offsets(row) + AFT.get(n, [])
    if n == 10:
        # A1.1 rounded stem: estimate the centre just below the 5 mm KVL hit.
        points.append((0, -1.5))
    if 4 <= n <= 6:
        points.append((root_width((n-5)*630), -600))
    profile = np.array(sorted(points, key=sum), dtype=float)
    # Diagonals and grid intersections are independently rounded in A1.2.
    # Fit their midpoint when close, but test both original readings.
    for i in reversed(np.flatnonzero(np.linalg.norm(np.diff(profile,axis=0),axis=1) < 10)):
        if 0 < i < len(profile)-2:
            if profile[i+1,1] == 0:
                profile[i] = profile[i+1]
            elif profile[i,1] != 0:
                profile[i] = (profile[i]+profile[i+1])/2
            profile = np.delete(profile, i+1, axis=0)
    lengths = np.linalg.norm(np.diff(profile, axis=0), axis=1)
    arc = np.r_[0, lengths.cumsum()]
    # Extra samples near the keel; retain a separate flat mounting face.
    if 4 <= n <= 6:
        profile = profile[1:]
        arc = arc[1:] - arc[1]
    u = np.linspace(0, 1, 161)
    target = arc[-1]*(0.32*u + 0.68*u*u)
    kvl = np.flatnonzero(profile[:,1] == 0)
    if len(kvl):
        distance = arc[kvl[0]]
        target[np.argmin(abs(target-distance))] = distance
    return interpolate(arc, profile, target)


def loft():
    stations = np.array([(row[0]-5)*630 for row in ROWS])
    sections = np.array([section(row) for row in ROWS])
    # A1.1: stem at 1040 mm forward of frame 10. Continue the last measured
    # section to the VL2 and VL1 hits 409 and 557 mm ahead of frame 10.5.
    tip = 3150 + 1040
    last = sections[-1]
    for y, z in [(3150+315+409, 450), (3150+315+557, 600)]:
        fraction = (tip-y)/(tip-3780)
        deck = 820-(820-789)*fraction
        s = last.copy()
        s[:, 0] *= fraction
        s[:, 1] = z + (last[:,1]-last[0,1]) * (deck-z)/(last[-1,1]-last[0,1])
        sections = np.concatenate((sections, [s]))
        stations = np.r_[stations, y]
    y = np.concatenate([np.linspace(a,b,6,endpoint=False) for a,b in zip(stations,stations[1:])] + [stations[-1:]])
    landing = np.r_[-729, 840-1569*np.array([0,0.025,0.05,0.10,0.20,0.30,0.40,0.50,0.60,0.70,0.80,0.90])]
    y = np.sort(np.r_[y[np.min(abs(y[:,None]-landing),axis=1)>10], landing, 3685])
    grid = interpolate(stations, sections, y)
    # The third stem height falls between frames 10.5 and 11.
    stem = (y > 3465) & (y < 3780)
    at_vl3 = interpolate(stations, sections, np.array([3465+220]))[0,0,1]
    weight = np.interp(y[stem], [3465,3685,3780], [0,1,0])
    grid[stem,:,1] += (300-at_vl3)*weight[:,None]*(1-grid[stem,:,0]/grid[stem,-1:,0])
    # Constrain the landing to a flat joint, fading the correction into the fillet.
    root = (y >= -729) & (y <= 840)
    bottom = grid[:,0,:].copy()
    bottom[:,0] = root_width(y)
    bottom[root,1] = -600
    for a,b,za,zb in [(-945,-729,-450,-600), (840,945,-600,-546)]:
        mask = (y > a) & (y < b)
        bottom[mask,1] = np.interp(y[mask], [a,b], [za,zb])
    distance = np.linalg.norm(grid-grid[:,:1], axis=2)
    grid += (bottom-grid[:,0])[:,None,:] * np.exp(-(distance/95)**2)[:,:,None]
    # A1.1 raked stern: trim the virtual -1.5 frame to the 25 degree plane.
    rake = tan(radians(25))
    stern = grid[0].copy()
    for _ in range(6):
        f = (stern[:, 1:]-270)*rake/315
        stern = sections[0] + f*(sections[1]-sections[0])
    grid[:6] = np.linspace(stern, sections[1], 6, endpoint=False)
    along = np.broadcast_to(y[:,None], grid.shape[:2]).copy()
    along[:6] = np.linspace(-4095+(stern[:,1]-270)*rake, np.full(len(stern),-3780), 6, endpoint=False)
    if (not np.isfinite(grid).all() or grid[:,:,0].min() < -1e-6
            or np.any(np.diff(grid.sum(axis=2),axis=1) <= 0)):
        raise ValueError("Invalid half-section")
    return np.stack((grid[:,:,0], along, grid[:,:,1]), axis=-1), tip


def mesh_data():
    grid, tip = loft()
    verts, faces, rings = [], [], []
    for half in grid:
        port = half[::-1].copy()
        port[:,0] *= -1
        ring = np.vstack((port, half))
        indices = list(range(len(verts), len(verts)+len(ring)))
        if half[0,0] < 1e-6:
            ring = np.delete(ring, len(half), axis=0)
            indices[len(half):] = indices[len(half)-1:-1]
        verts.extend(ring)
        rings.append(indices)
    for a,b in zip(rings, rings[1:]):
        for j in range(len(a)-1):
            face = tuple(dict.fromkeys((a[j], b[j], b[j+1], a[j+1])))
            if len(face) >= 3:
                faces.append(face)
    bow = len(verts)
    verts.append((0,tip,820))
    fore = list(dict.fromkeys(rings[-1]))
    faces.extend((i,bow,j) for i,j in zip(fore,fore[1:]))
    aft = list(dict.fromkeys(rings[0]))
    faces.append(tuple(aft))
    return np.array(verts)/1000, faces


def check(obj):
    mesh = obj.data
    tree = BVHTree.FromPolygons([v.co for v in mesh.vertices], [p.vertices[:] for p in mesh.polygons])
    errors = []
    widths = []
    for row in ROWS:
        n = row[0]
        if 0 <= n <= 10:
            y = (n-5)*0.63
            ring = [v.co.x for v in mesh.vertices if abs(v.co.y-y)<1e-6 and abs(v.co.z)<1e-6]
            widths.append(abs((max(ring)-min(ring))*1000-2*row[3][4]))
        for x,z in offsets(row):
            if n == -1.5 and z > 270:
                continue
            for sign in (-1,1) if x else (1,):
                point = Vector((sign*x, (n-5)*630, z))/1000
                errors.append((tree.find_nearest(point)[3]*1000, n, x, z))
    print('Distances to mesh (mm):', len(errors), 'samples; median, p95, max:',
          np.percentile([e[0] for e in errors], [50,95,100]))
    print('Over 1 mm:', sum(e[0] > 1 for e in errors), sorted(errors, reverse=True)[:6])
    print('XYZ bounds (mm):', np.array(obj.bound_box).min(axis=0)*1000, np.array(obj.bound_box).max(axis=0)*1000)
    print('KVL: maximum full width error (mm):', max(widths), 'at', len(widths), 'stations checked')
    if max(errors)[0] > 1 or max(widths) > 1:
        raise ValueError("Offset fit exceeds 1 mm")


def build():
    if not bpy.app.background or bpy.data.filepath:
        raise RuntimeError("Use a new background Blender process without a file.")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    scene.unit_settings.length_unit = 'MILLIMETERS'
    mesh = bpy.data.meshes.new('A1.2 | loft')
    vertices, faces = mesh_data()
    mesh.from_pydata(vertices.tolist(), [], faces)
    if mesh.validate():
        raise ValueError("Blender had to repair the geometry")
    mesh.update()
    mesh.set_sharp_from_angle(angle=radians(42))
    obj = bpy.data.objects.new('H-Boat | moulded hull', mesh)
    scene.collection.objects.link(obj)
    obj['Reference'] = 'IHA A1.1, A1.2 p.1, A1.3. Frame 5 at Y=0. KVL at Z=0. Bow +Y.'
    obj['Estimates'] = 'Aft spine, transom, stem, keel transitions and interpolation. No iron keel, rudder or deck.'
    obj.color = (0.79, 0.85, 0.89, 1)
    for face in mesh.polygons:
        face.use_smooth = len(face.vertices) <= 4
    scene.render.engine = 'BLENDER_WORKBENCH'
    scene.render.resolution_x, scene.render.resolution_y = 1600, 900
    scene.render.resolution_percentage = 100
    scene.world = bpy.data.worlds.new('Deep blue')
    scene.world.color = (0.012, 0.024, 0.045)
    camera = bpy.data.objects.new('Bow quarter', bpy.data.cameras.new('Overview'))
    scene.collection.objects.link(camera)
    scene.camera = camera
    focus = Vector((0, -0.18, 0.37))
    camera.location = (10, 6, 5.5)
    camera.rotation_euler = (camera.location-focus).to_track_quat('Z','Y').to_euler()
    camera.data.type = 'ORTHO'
    camera.data.ortho_scale = 8.8
    view = next(a.spaces.active for a in bpy.context.screen.areas if a.type == 'VIEW_3D')
    for shading in (scene.display.shading, view.shading):
        shading.color_type = 'OBJECT'
        shading.background_type = 'WORLD'
        shading.show_object_outline = False
        shading.show_cavity = True
        shading.cavity_type = 'WORLD'
    view.overlay.show_floor = view.overlay.show_axis_x = view.overlay.show_axis_y = False
    view.overlay.show_cursor = False
    view.region_3d.view_rotation = camera.rotation_euler.to_quaternion()
    view.region_3d.view_perspective = 'ORTHO'
    view.region_3d.view_distance = 6.6
    view.region_3d.view_location = focus
    bpy.context.view_layer.objects.active = obj
    bpy.context.view_layer.update()
    check(obj)


if __name__ == '__main__':
    output = Path(__file__).resolve().parents[2] / 'assets' / 'hboat' / 'hboat.blend'
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    build()
    if bpy.ops.wm.save_as_mainfile(filepath=str(output)) != {'FINISHED'}:
        raise RuntimeError('Save failed')
