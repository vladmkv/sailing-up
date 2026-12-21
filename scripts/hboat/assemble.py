"""Build two independent trims of the International H-Boat from the local bare shell."""

import csv
import json
from math import cos, pi, radians, sin, tan
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector as V

REF = Path(__file__).resolve().parent
HERE = REF.parents[1] / 'assets' / 'hboat'
DATA = json.loads((REF / 'assembly.json').read_text())
RIG, PLAN, EST = DATA['A3.2'], DATA['A4.1'], DATA['estimates_m']
HULL = HERE / 'hboat.blend'
STEP = PLAN['step_above_KVL']/1000
RAKE = radians(EST['aft_rake_deg'])
LOW = STEP + RIG['lower_band_above_step']/1000*cos(RAKE)
HIGH = LOW + RIG['bands']/1000*cos(RAKE)
HOUNDS = LOW + 7.045*cos(RAKE)
SWITCH = 'Lower shrouds forward'
WHITE, DECK, NAVY, TEAL = 'f4f2e9', 'd6e1df', '153650', '008c92'
METAL, DARK, WOOD, RED = 'b8c8cf', '243642', 'ae6632', 'ed5034'
CLOTH, TAPE, GOLD = 'fffbed', 'b2b8b5', 'ffb136'


def group(scene, name):
    collection = bpy.data.collections.new(name)
    scene.collection.children.link(collection)
    return collection


def add(collection, name, data, color):
    obj = bpy.data.objects.new(name, data)
    collection.objects.link(obj)
    material = bpy.data.materials.get(color)
    if material is None:
        material = bpy.data.materials.new(color)
        material.diffuse_color = (*[(c/255)**2.2 for c in bytes.fromhex(color)], 1)
        material.metallic = 0.65 if color == METAL else 0
        material.roughness = 0.65 if color == CLOTH else 0.32
    data.materials.append(material)
    obj.color = material.diffuse_color
    return obj


def mesh(c, name, points, faces, color, smooth=True):
    data = bpy.data.meshes.new(name)
    data.from_pydata(points, [], faces)
    if data.validate():
        raise ValueError(name)
    data.update()
    if smooth:
        data.polygons.foreach_set('use_smooth', [True]*len(data.polygons))
        data.set_sharp_from_angle(angle=radians(40))
    return add(c, name, data, color)


def sheet(c, name, rows, color, closed=False, caps=False):
    n = len(rows[0])
    assert all(len(row) == n for row in rows)
    faces = []
    for i in range(len(rows)-1):
        for j in range(n if closed else n-1):
            a, b = i*n+j, i*n+(j+1)%n
            faces.append((a,b,b+n,a+n))
    if caps:
        faces.extend([tuple(reversed(range(n))), tuple(range(n*(len(rows)-1),n*len(rows)))])
    return mesh(c, name, [p for row in rows for p in row], faces, color)


def line(c, name, pts, radius, color):
    curve = bpy.data.curves.new(name, 'CURVE')
    curve.dimensions = '3D'
    curve.bevel_depth = radius
    curve.bevel_resolution = 2
    curve.use_fill_caps = True
    spline = curve.splines.new('POLY')
    spline.points.add(len(pts)-1)
    for p, xyz in zip(spline.points, pts, strict=True):
        p.co = (*xyz, 1)
    return add(c, name, curve, color)


def box(c, name, center, size, color, bevel=0.012):
    x,y,z = (a/2 for a in size)
    obj = sheet(c,name,[[(i*x,j*y,k*z) for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)]]
                        for k in (-1,1)],color,True,True)
    obj.location = center
    mod = obj.modifiers.new('Rounded edges','BEVEL')
    mod.width, mod.segments = bevel, 4
    return obj


def hull(scene):
    c = group(scene, '01  Hull and keel')
    with bpy.data.libraries.load(str(HULL), link=False) as (src,dst):
        dst.objects = [n for n in src.objects if n.startswith('H-Boat |')]
    boat, = dst.objects
    boat=add(c, 'H-Boat | hull', boat.data, WHITE)
    bpy.context.view_layer.update()
    bm = bmesh.new()
    bm.from_mesh(boat.data)
    rim = sorted({(v.co.y,v.co.x,v.co.z) for e in bm.edges if e.is_boundary
                  for v in e.verts if v.co.x >= 0})
    landing = sorted((v.co.y,v.co.x) for v in bm.verts if abs(v.co.z+0.6)<1e-6 and v.co.x>=0)
    bm.free()
    assert len(landing)>25 and len(rim)>150
    for sign in (-1,1):
        line(c,'Sheer rail',[(sign*x,y,z) for y,x,z in rim],.015,NAVY)
        for height,radius,color in [(0.015,.017,NAVY),(.055,.006,TEAL)]:
            points=[]
            for k in range(1,160):
                y=-3.15+6.35*k/160
                hit,p,_,_=boat.ray_cast((2,y,height),(-1,0,0))
                if hit:
                    points.append((sign*p.x,y,height))
            line(c,'Waterline trim',points,radius,color)
    rings=[]
    for z,aft,fore,thickness in [(-.600,-.729,.84,.075),(-.75,-.764,.639,.079),
                                (-1.05,-.835,.364,.087),(-1.20,-.867,.24,.090),
                                (-1.25,-.884,.19,.086),(-1.30,-.90,.132,.010)]:
        side=[(x*thickness/.075,aft+(y+.729)/1.569*(fore-aft),z) for y,x in landing]
        rings.append(side+[(-x,y,z) for x,y,z in side[-2:0:-1]])
    sheet(c,'Cast iron | 725 kg nominal',rings[::-1],TEAL,True,True)
    return rim


def deck(scene,rim):
    c = group(scene,'02  Deck and coachroof')
    with (REF/'A1.2-offsets.csv').open() as stream:
        heights=[((float(r['station'])-5)*.63,float(r['deck_center_z'])/1000)
                 for r in csv.DictReader(stream) if r['deck_center_z']]
    h,w,z = np.array(rim).T
    def top(x,y):
        width = np.interp(y,h,w)
        edge = np.interp(y,h,z)
        centre = max(edge,np.interp(y,*zip(*heights)))
        return edge+(centre-edge)*(1-(x/max(width,.001))**2)

    back,front = EST['cockpit_aft'],EST['cabin_aft_forward'][0]
    r=DATA['A2.1']['labels']['cockpit_half_width']/1000
    ys=sorted([*(y for y in h[:-1] if min(abs(y-back),abs(y-front))>1e-5),back,front])
    rows=[]
    for y in ys:
        b=np.interp(y,h,w)
        limit=min(r,b*.8)
        xs=np.r_[np.linspace(-b,-limit,7)[:-1],np.linspace(-limit,limit,9),np.linspace(limit,b,7)[1:]]
        rows.append([(x,y,top(x,y)) for x in xs])
    n=len(rows[0])
    points=[p for row in rows for p in row]+[(0,h[-1],z[-1])]
    faces=[]
    for i,y in enumerate(ys[:-1]):
        for j in range(n-1):
            if back<=y<front and 6<=j<14:
                continue
            k=i*n+j
            faces.append((k,k+1,k+n+1,k+n))
    faces.extend((k,k+1,len(points)-1) for k in range(len(points)-n-1,len(points)-2))
    used=sorted({v for f in faces for v in f})
    index={v:i for i,v in enumerate(used)}
    mesh(c,'Cambered deck', [points[i] for i in used], [tuple(index[v] for v in f) for f in faces], DECK)
    first,last=ys.index(back),ys.index(front)
    lip=rows[first][6:14]+[row[14] for row in rows[first:last]]+rows[last][14:6:-1]+[row[6] for row in rows[last:first:-1]]
    sheet(c,'Cockpit well',[lip,[(x,y,.10) for x,y,_ in lip]],WHITE,True)
    box(c,'Sole',(0,(back+front)/2,.09),(2*r,front-back,.02),DECK,.005)
    for sign in (-1,1):
        line(c,'Coaming',[(sign*x,y,top(x,y)+.024) for y,x in [(-2.92,.14),(-2.74,.44),(-2.42,.56),(-1.4,.71),(-.76,.73)]],.04,WHITE)
    # Cross sections of the coachroof; taper the front into the foredeck.
    cabin=[]
    for y,b,t in [(-.77,.73,.68),(-.71,.72,1.015),(-.64,.72,1.05),(.9,.61,1.05),
                  (1.28,.54,1.026),(1.5,.48,.99),(1.91,.34,.765)]:
        cabin.append([(x*b,y,alt) for x,alt in [(-1,.605),(-.94,t-.085),(-.89,t-.04),
                     (-.81,t-.02),(0,t),(.81,t-.02),(.89,t-.04),(.94,t-.085),(1,.605)]])
    sheet(c,'Coachroof',cabin,WHITE,True,True)
    box(c,'Sliding hatch', (0,-.36,1.059),(.59,.74,.046),METAL,.022)
    box(c,'Companionway',(0,-.761,.838),(.56,.04,.39),NAVY).rotation_euler.x=-.17
    for sign in (-1,1):
        # The glazing follows the flare and taper of the cabin wall.
        pts=[]
        for cy,cz,base in [(-.46,.84,pi),(.11,.84,1.5*pi),(.11,.93,0),(-.46,.93,.5*pi)]:
            for a in np.linspace(base,base+pi/2,7):
                y,alt=cy+.052*cos(a),cz+.052*sin(a)
                b=.72-(y+.64)*.11/1.54
                pts.append((sign*(b*(1-.06*(alt-.605)/.36)+.008),y,alt))
        mesh(c,'Portlight',pts,[tuple(range(len(pts)))],NAVY,False)
        line(c,'Window gasket',pts+[pts[0]],.009,DARK)
        line(c,'Grab rail',[(sign*.44,y,t) for y,t in [(-.55,1.02),(-.49,1.09),(.59,1.09),(.65,1.02)]],.016,WOOD)
    box(c,'Forehatch',(0,1.708,.895),(.48,.43,.036),NAVY).rotation_euler.x=-.49
    return top


def rudder(scene):
    c=group(scene,'03  Steering')
    y=EST['stock_y']
    shaft=line(c,'Stock | turn about Z',[(0,0,-.48),(0,0,.71)],.0125,METAL)
    shaft.location.y=y
    rows=[]
    for z,back,front,b in [(-1.04,-.447,-.194,.015),(-1.01,-.44,-.16,.021),
                           (-.56,-.316,.05,.026),(-.27,-.23,.20,.030)]:
        rows.append([(b*sin(a)*(1+.26*cos(a)),(front+back+(front-back)*cos(a))/2,z)
                     for a in np.linspace(0,2*pi,40,endpoint=False)])
    shell=scene.objects['H-Boat | hull']
    crown=[]
    for x,dy,_ in rows[-1]:
        hit,p,_,_=shell.ray_cast((0,y+dy,-2),(0,0,1))
        if not hit:
            raise ValueError('Missing hull above rudder')
        crown.append((x,dy,p.z-.005))
    rows.append(crown)
    # A single non-planar cap triangulates across the curved underside.
    faces=[(i+j,i+(j+1)%40,i+40+(j+1)%40,i+40+j)
           for i in range(0,160,40) for j in range(40)]
    faces.append(tuple(reversed(range(40))))
    for j in range(20):
        faces.append(tuple(dict.fromkeys(160+k%40 for k in (j,j+1,-j-1,-j))))
    mesh(c,'Balanced blade',[p for row in rows for p in row],[f[::-1] for f in faces],TEAL).parent=shaft
    line(c,'Tiller',[(0,0,.70),(0,.19,.738),(0,.70,.84)],.025,WOOD).parent=shaft
    line(c,'Extension',[(0,.66,.84),(.06,.32,1.09)],.011,DARK).parent=shaft


def mast(z):
    return V((0,EST['mast_y']-(z-STEP)*tan(RAKE),z))


def switched_line(c, control, name, normal, swapped, radius, color):
    obj = line(c, name, normal, radius, color)
    obj.shape_key_add(name='Basis')
    key = obj.shape_key_add(name=SWITCH)
    for p, xyz in zip(key.data, swapped, strict=True):
        p.co = xyz
    # A built-in single-property driver works even with Python auto-execution off.
    driver = key.driver_add('value').driver
    driver.type = 'AVERAGE'
    target = driver.variables.new().targets[0]
    target.id = control
    target.data_path = f'["{SWITCH}"]'


def adjuster(start, towards):
    return [start, start + (towards-start).normalized()*.18]


def standing(scene,top):
    c=group(scene,'04  Spars and standing rig')
    head=STEP+RIG['mast_approx']/1000
    rows=[]
    for z,f in [(STEP,1),(HOUNDS,1),(head,.69)]:
        rows.append([mast(z)+V((.04*f*cos(a),.0575*f*sin(a),0)) for a in np.linspace(0,2*pi,24,endpoint=False)])
    control=sheet(c,'Aluminium mast',rows,METAL,True,True)
    control[SWITCH] = False
    control.id_properties_ui(SWITCH).update(description='Swap both deck pairs in both scenes. Off: cap shrouds forward.')
    # Band 1 is measured at its upper edge, bands 2 and 3 at their lower edges.
    for z,delta in [(LOW,-.024),(HOUNDS,.024),(HIGH,.024)]:
        line(c,'Band',[mast(z),mast(z+delta)],.059,DARK)
    bpy.context.view_layer.update()
    deck_mesh = scene.objects['Cambered deck']

    def fitting(x,y):
        hit, point, _, _ = deck_mesh.ray_cast((x,y,2),(0,0,-1))
        if not hit:
            raise ValueError(f'No deck beneath rig fitting at {x}, {y}')
        return point

    tack=fitting(0,(8-5)*.630+1.580)
    stay=mast(HOUNDS)+V((0,.058,0))
    line(c,'Forestay',[tack,stay],.0045,METAL)
    crane=mast(head)+V((0,-.17,0))
    line(c,'Crane',[mast(head),crane],.017,METAL)
    line(c,'Backstay',[crane,(0,-3.82,top(0,-3.82))],.0045,METAL)
    spread=LOW+RIG['lower_shroud']/1000*cos(RAKE)
    lower=mast(spread-EST['spreader_above_lower']*cos(RAKE))
    for sign,side in [(-1,'Port'),(1,'Starboard')]:
        x,y=sign*EST['chainplate_x'],EST['chainplate_y_forward']
        forward=fitting(x,y)
        aft=fitting(x,y-EST['chainplate_spacing'])
        end=mast(spread)+V((sign*EST['spreader_span_half'],-EST['spreader_sweep'],.048))
        line(c,f'Spreader | {side}',[mast(spread),end],.018,METAL)
        for kind,start,other,path in [('Cap',forward,aft,[end,mast(HOUNDS)]),('Lower',aft,forward,[lower])]:
            switched_line(c,control,f'{kind} shroud | {side}',[start,*path],[other,*path],.0045,METAL)
            switched_line(c,control,f'{kind} turnbuckle | {side}',
                          adjuster(start,path[0]),adjuster(other,path[0]),.012,DARK)
        line(c,'Halyard',[mast(HIGH if sign>0 else HOUNDS)+V((sign*.05,0,0)),
                           mast(STEP)+V((sign*.065,0,.015)),(sign*.34,-.61,1.053)],.005,RED if sign>0 else TEAL)
    return tack,stay


def sail(c,name,point,panels):
    us=np.linspace(0,1,41)
    rows=[[point(u,t) for u in us] for t in np.linspace(0,1,81)]
    obj=sheet(c,name,rows,CLOTH)
    for path in (rows[0],rows[-1],[row[0] for row in rows],[row[-1] for row in rows]):
        line(c,'Edge tape',path,.009,TAPE)
    for t in np.linspace(0,1,panels+1)[1:-1]:
        line(c,'Panel seam',[point(u,t) for u in us],.0035,TAPE)
    return obj


def main_sail(scene,down):
    c=group(scene,'05  Main and boom')
    angle=radians(EST['boom_angles_deg'][down])
    aft=V((sin(angle),-cos(angle),0))
    normal=V((cos(angle),sin(angle),0))
    pivot=mast(LOW)+V((0,-.058,0))
    boom=pivot-V((0,0,.041))
    line(c,'Boom',[boom,boom+aft*3.035],.039,METAL)
    line(c,'Vang',[mast(STEP+.05),boom+aft*.8],.009,DARK)
    line(c,'Mainsheet', [boom+aft*2.6,(0,-1.55,.665),boom+aft*2.55],.006,RED)
    line(c,'Traveller',[(-.43,-1.55,.62),(-.43,-1.55,.665),(.43,-1.55,.665),(.43,-1.55,.62)],.021,DARK)
    def point(u,t):
        chord=3*(1-t)+.105*t+1.34*t*(1-t)
        twist=angle+t*.14
        axis=V((sin(twist),-cos(twist),0))
        draft=EST['sail_draft_fraction'][0]*chord*4*u*(1-u)*sin(pi*t)**.45
        return mast(LOW+(HIGH-LOW)*t)+V((0,-.058,0))+axis*(chord*u)+normal*draft
    sail(c,'Mainsail',point,10)
    for t in (.2,.4,.6,.8):
        start=max(.03,1-.80/(point(1,t)-point(0,t)).length)
        line(c,'Batten',[point(u,t) for u in np.linspace(start,1,22)],.012,TAPE)
    for t in (.32,.66):
        line(c,'Draft stripe',[point(u,t) for u in np.linspace(0,1,41)],.014,TEAL)


def headsail(scene,tack,stay,top):
    c=group(scene,'06  Jib')
    clew=V(EST['jib_clew'])
    def point(u,t):
        leading=tack.lerp(stay,.007+.978*t)
        trailing=clew.lerp(stay,.972*t)+V((0,.07*t+EST['jib_leech_hollow']*sin(pi*t),0))
        p=leading.lerp(trailing,u)
        p.x+=EST['sail_draft_fraction'][1]*4*u*(1-u)*(leading-trailing).length
        p.z+=.072*4*u*(1-u)*(1-t)
        return p
    sail(c,'Jib',point,8)
    for t in (.32,.66):
        line(c,'Draft stripe',[point(u,t) for u in np.linspace(0,1,41)],.012,TEAL)
    for sign in (-1,1):
        lead=[(0,1.52,1.11),(-.74,.82,1.075)] if sign<0 else [(.76,.53,1.015)]
        line(c,'Jib sheet',[clew,*lead,(sign*.79,-.35,top(.79,-.35)+.035),(sign*.78,-1.47,.69)],.005,TEAL)
    line(c,'Jib halyard',[point(0,1),stay],.006,DARK)


def kite(scene,top):
    c=group(scene,'06  Symmetric spinnaker')
    eye=mast(LOW+.95)+V((0,.058,0))
    pole=eye+V((-.82,.572,0)).normalized()*(PLAN['pole_max']/1000)
    other=V((-pole.x,pole.y,pole.z))
    head=mast(HOUNDS+.09)+V((0,.108,0))
    line(c,'Spinnaker pole',[eye,pole],.028,METAL)
    line(c,'Pole end',[pole,pole.lerp(eye,.037)],.035,GOLD)
    line(c,'Pole lift',[mast(5.04),pole],.005,DARK)
    line(c,'Downhaul',[pole,(0,2.04,top(0,2.04))],.005,RED)
    line(c,'Kite halyard',[mast(HOUNDS+.09),head],.006,RED)
    for corner in (pole,other):
        sign=1 if corner.x>0 else -1
        lead=[(1.11,.06,.70)] if sign>0 else []
        line(c,'Sheet or guy',[corner,*lead,(sign*.67,-2.97,top(.67,-2.97)),(sign*.82,-1.47,.7)],.006,RED)
    shape=EST['spinnaker_shape']
    def point(u,t):
        v=2*u-1
        width=(1-t)*other.x+.035*t+shape['extra_half_span']*sin(pi*t)
        belly=(1-t)*shape['foot_belly']+shape['extra_belly']*sin(pi*t)
        return V((v*width,other.y*(1-t)+head.y*t+shape['forward_curve']*sin(pi*t)+belly*(1-v*v),
                  other.z*(1-t)+head.z*t-.49*(1-v*v)*(1-t)))
    obj=sail(c,'Spinnaker',point,8)
    for color in (TEAL,NAVY,GOLD,RED):
        obj.data.materials.append(bpy.data.materials[color])
    for p in obj.data.polygons:
        j=p.index%40
        p.material_index=[2,1,0,3,4,4,3,0,1,2][j//4]
    for u in np.linspace(.1,.9,9):
        line(c,'Radial seam',[point(u,t) for t in np.linspace(0,1,81)],.004,TAPE)


def setup(scene):
    scene.unit_settings.system='METRIC'
    scene.render.engine='BLENDER_WORKBENCH'
    scene.render.resolution_x,scene.render.resolution_y=1200,1500
    scene.render.resolution_percentage=100
    scene.view_settings.view_transform='Standard'
    scene.world=bpy.data.worlds.new('Slate')
    scene.world.color=(.015,.032,.055)
    scene['Scope']='Static concept | frame 5 origin, Z=0 design waterline. See assembly.json for estimates.'
    camera=bpy.data.objects.new('Overview',bpy.data.cameras.new('Portrait'))
    scene.collection.objects.link(camera)
    scene.camera=camera
    focus=V((0,0,4.45))
    camera.location=focus+V((16,6,4.1))
    camera.rotation_euler=(camera.location-focus).to_track_quat('Z','Y').to_euler()
    camera.data.type='ORTHO'
    camera.data.ortho_scale=13.6
    view=next(a.spaces.active for a in bpy.context.screen.areas if a.type=='VIEW_3D')
    for sh in (scene.display.shading,view.shading):
        sh.color_type='MATERIAL'
        sh.background_type='WORLD'
        sh.show_object_outline=False
        sh.show_cavity=True
        sh.cavity_type='WORLD'
        sh.show_specular_highlight=False
    view.overlay.show_overlays=False
    view.region_3d.view_rotation=camera.rotation_euler.to_quaternion()
    view.region_3d.view_distance=14.5
    view.region_3d.view_location=focus
    view.region_3d.view_perspective='ORTHO'


def build():
    if not bpy.app.background or bpy.data.filepath:
        raise RuntimeError('Start a new Blender background process')
    bpy.ops.wm.read_factory_settings(use_empty=True)
    up=bpy.context.scene
    up.name='01  Upwind'
    rim=hull(up)
    top=deck(up,rim)
    rudder(up)
    tack,stay=standing(up,top)
    down=bpy.data.scenes.new('02  Downwind')
    for c in up.collection.children:
        down.collection.children.link(c)
    main_sail(up,False)
    main_sail(down,True)
    headsail(up,tack,stay,top)
    kite(down,top)
    for scene in (up,down):
        setup(scene)
        scene.view_layers[0].update()
    return up,down


if __name__=='__main__':
    path=HERE/'International-H-Boat-Rig.blend'
    if path.exists():
        raise FileExistsError(path)
    build()
    if bpy.ops.wm.save_as_mainfile(filepath=str(path))!={'FINISHED'}:
        raise RuntimeError('Save failed')
