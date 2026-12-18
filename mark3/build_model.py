"""Generate the Mark III rigid armor project in Blender 4.5."""
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from choreography import BIND, PARTS, FPS, DURATION, DIGITS, finger_name, sample, locked, visor_angle

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = FPS
scene.frame_end = round(DURATION * FPS) + 1


def material(name, color, metal, rough, emission=0):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    for key, value in (("Base Color", (*color, 1)), ("Metallic", metal),
                       ("Roughness", rough), ("Emission Color", (*color, 1)),
                       ("Emission Strength", emission)):
        bsdf.inputs[key].default_value = value
    return mat


red = material("Candy hot-rod red alloy", (.36, .010, .016), .92, .18)
dark_red = material("Crimson panel recess", (.10, .005, .009), .80, .30)
gold = material("Polished titanium-gold alloy", (.86, .50, .14), 1.0, .19)
steel = material("Machined titanium", (.33, .35, .38), .95, .24)
joint = material("Charcoal joint elastomer", (.034, .038, .048), .16, .43)
light = material("Reactor and eye emission", (.55, .90, 1), .0, .2, 7.5)
# The green channel carries linear roughness through the glTF exporter.
grain = bpy.data.images.load(str(ROOT/"look"/"Brushed.png"))
grain.colorspace_settings.name = "Non-Color"
grain.pack()
for alloy in (red,gold,steel):
    nodes = alloy.node_tree.nodes
    image = nodes.new("ShaderNodeTexImage")
    image.image = grain
    image.label = "Directional brushed roughness"
    channels = nodes.new("ShaderNodeSeparateColor")
    alloy.node_tree.links.new(image.outputs["Color"], channels.inputs["Color"])
    alloy.node_tree.links.new(channels.outputs["Green"],nodes.get("Principled BSDF").inputs["Roughness"])

mannequin = material("Graphite mannequin", (.047, .058, .073), .27, .42)


def empty(name, parent=None, location=(0, 0, 0)):
    obj = bpy.data.objects.new(name, None)
    scene.collection.objects.link(obj)
    obj.empty_display_size = .027
    obj.parent = parent
    obj.location = location
    return obj


def shell(name, parent, rings, mat, arc=360, center=0, segments=32,
          thickness=.006, bevel=.005, offset=(0, 0, 0)):
    """Loft elliptical rings and give the shell physical thickness."""
    full = arc == 360
    count = segments if full else segments + 1
    angles = [math.radians(center - arc / 2 + arc * i / segments) for i in range(count)]
    verts = [(rx * math.sin(a), cy - ry * math.cos(a), z)
             for z, rx, ry, cy in rings for a in angles]
    faces = []
    for ring in range(len(rings) - 1):
        for i in range(segments):
            j = (i + 1) % count
            faces.append((ring * count + i, ring * count + j,
                          (ring + 1) * count + j, (ring + 1) * count + i))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    uv = mesh.uv_layers.new(name="Brushed plate UV")
    for poly in mesh.polygons:
        row, column = divmod(poly.index, segments)
        for loop, (x,y) in zip(poly.loop_indices,((0,0),(1,0),(1,1),(0,1))):
            uv.data[loop].uv = ((column+x)/segments,(row+y)/(len(rings)-1))
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    obj.parent = parent
    obj.location = offset
    obj.data.materials.append(mat)
    solid = obj.modifiers.new("Formed plate thickness", "SOLIDIFY")
    solid.thickness = thickness
    solid.offset = 0
    rounding = obj.modifiers.new("Machined bevels", "BEVEL")
    rounding.width = bevel
    rounding.segments = 3
    rounding.limit_method = "ANGLE"
    normals = obj.modifiers.new("Weighted panel normals", "WEIGHTED_NORMAL")
    normals.keep_sharp = True
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    return obj


def ellipsoid(name, parent, at, radii, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=18)
    obj = bpy.context.object
    obj.name = name
    obj.parent = parent
    obj.location = at
    obj.scale = radii
    obj.data.materials.append(mat)
    for poly in obj.data.polygons:
        poly.use_smooth = True
    return obj


def panel(name, parent, shape, y, mat, bevel=.004):
    """Create a bevelled front panel from ordered (x, z) vertices."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(x, y, z) for x, z in shape], [], [tuple(range(len(shape)))])
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    obj.parent = parent
    mesh.materials.append(mat)
    solid = obj.modifiers.new("Panel thickness", "SOLIDIFY")
    solid.thickness = .010
    b = obj.modifiers.new("Edge bevel", "BEVEL")
    b.width = bevel
    b.segments = 3
    return obj


def disc(name, parent, at, radius, depth, mat):
    bpy.ops.mesh.primitive_cylinder_add(vertices=40, radius=radius, depth=depth)
    obj = bpy.context.object
    obj.name = name
    obj.parent = parent
    obj.location = at
    obj.rotation_euler.x = math.pi / 2
    obj.data.materials.append(mat)
    b = obj.modifiers.new("Bevel", "BEVEL")
    b.width = min(.003, depth / 3)
    b.segments = 3
    return obj


def tube(name, parent, start, end, radius, mat):
    delta = Vector(end) - Vector(start)
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=radius, depth=delta.length)
    obj = bpy.context.object
    obj.name = name
    obj.parent = parent
    obj.location = (Vector(start) + Vector(end)) / 2
    obj.rotation_euler = delta.to_track_quat("Z", "Y").to_euler()
    obj.data.materials.append(mat)


rig = empty("MARK III | rigid attachment rig")
anchors = {key: empty("FIT_" + key, rig, at) for key, at in BIND.items()}
for side in "LR":
    for start, end in (("shoulder","elbow"),("elbow","wrist"),("hip","knee"),("knee","ankle")):
        a, b = f"{start}_{side}", f"{end}_{side}"
        axis = Vector(BIND[a]) - Vector(BIND[b])
        anchors[a].rotation_euler = Vector((0,0,1)).rotation_difference(axis.normalized()).to_euler()
parts = {name: empty("MOVE_" + name, anchors[data[0]]) for name, data in PARTS.items()}
base = empty("MANNEQUIN", rig)

for key, end in (
    ("shoulder", "elbow"), ("elbow", "wrist"), ("hip", "knee"), ("knee", "ankle"),
):
    for side in "LR":
        a, b = (BIND[f"{j}_{side}"] for j in (key, end))
        tube(f"Mannequin {key}.{side}", base, a, b,
             {"shoulder": .050, "elbow": .042, "hip": .072, "knee": .050}[key], mannequin)
for name, at, size in (
    ("Torso", (0, 0, 1.30), (.164, .089, .252)),
    ("Hips", (0, 0, 1.005), (.148, .094, .106)),
    ("Head", (0, 0, 1.698), (.084, .077, .116)),
    ("Neck", (0, .004, 1.567), (.057, .054, .080)),
):
    ellipsoid("Mannequin " + name, base, at, size, mannequin)

for side, sign in (("L", 1), ("R", -1)):
    upper = parts["UpperArm_" + side]
    shell("Bicep gold sleeve." + side, upper,
          [(-.266,.059,.056,0),(-.198,.071,.069,0),(-.084,.078,.071,0),(-.032,.062,.058,0)], gold)
    shell("Bicep dorsal guard." + side, upper,
          [(-.229,.070,.071,.005),(-.12,.082,.078,.004),(-.042,.070,.067,0)],
          red, 132, 180)
    shoulder = parts["Pauldron_" + side]
    shell("Layered shoulder cap." + side, shoulder,
          [(-.107,.127,.088,0),(-.046,.128,.104,0),(.015,.102,.094,0),
           (.045,.067,.060,0),(.060,.026,.031,0)], red, 256, 0, offset=(sign*.032,0,0))
    shell("Shoulder rim." + side, shoulder,
          [(-.111,.124,.087,0),(-.090,.127,.091,0)], dark_red, 254, 0,
          offset=(sign*.032,0,0))

    elbow = parts["Gauntlet_" + side]
    ellipsoid("Elbow articulation." + side, elbow, (0,0,-.003), (.058,.051,.050), joint)
    shell("Forged gauntlet." + side, elbow,
          [(-.242,.049,.045,0),(-.192,.064,.056,0),(-.079,.079,.065,.002),
           (-.033,.065,.054,.004)], red)
    shell("Gauntlet gold rail." + side, elbow,
          [(-.201,.065,.059,0),(-.097,.081,.068,0),(-.054,.071,.068,0)],
          gold, 68, sign * 52, 8)
    for z,rx,ry in ((-.214,.057,.051),(-.189,.064,.058),(-.163,.070,.062)):
        shell("Overlapping forearm seam." + side,elbow,
              [(z,rx,ry,0),(z+.005,rx+.0015,ry+.001,0)],
              dark_red,156,0,12,thickness=.0025,bevel=.001)
    for z in (-.253, -.235):
        shell("Wrist collar." + side, elbow, [(z,.047,.044,0),(z+.010,.050,.047,0)], steel)

    glove = parts["Glove_" + side]
    ellipsoid("Palm flex liner." + side, glove, (0,0,-.050), (.040,.020,.051), joint)
    palm = shell("Palm outer armor." + side, glove,
          [(-.095,.038,.021,0),(-.074,.046,.025,0),(-.026,.041,.029,0),
           (-.009,.030,.024,0)], red, thickness=.004)
    shell("Brushed gold back-of-hand shield." + side, glove,
          [(-.087,.035,.025,0),(-.065,.044,.030,0),(-.022,.039,.032,0),
           (-.013,.031,.025,0)], gold, 141, 180, 10, thickness=.004)
    # Cut the front shell so the light sits inside the palm surface.
    cutter = disc("Palm lens machining tool." + side,glove,(0,-.035,-.053),.025,.036,joint)
    cut = palm.modifiers.new("Recessed palm aperture","BOOLEAN")
    cut.operation = "DIFFERENCE"
    cut.object = cutter
    bpy.context.view_layer.objects.active = palm
    bpy.ops.object.modifier_apply(modifier=cut.name)
    bpy.data.objects.remove(cutter,do_unlink=True)
    disc("Recessed palm socket." + side, glove, (0,-.0215,-.053), .026, .005, joint)
    disc("Inset palm bezel." + side, glove, (0,-.024,-.053), .022, .003, steel)
    disc("Inset palm lens." + side, glove, (0,-.025,-.053), .016, .002, light)
    for i in range(8):
        t = i*math.tau/8
        disc(f"Lens retaining pin {i+1}.{side}",glove,
             (.019*math.sin(t),-.0265,-.053+.019*math.cos(t)),.0014,.0015,steel)
    shell("Flexible wrist connection." + side,glove,
          [(-.019,.031,.023,0),(-.004,.033,.026,0),(.021,.031,.027,0),
           (.043,.032,.029,0),(.059,.030,.027,0)],joint,thickness=.004)
    for z in (.003,.015,.027,.039):
        shell("Wrist bellows rib." + side,glove,[(z,.034,.029,0),(z+.005,.035,.030,0)],
              dark_red,thickness=.003,bevel=.001)
    for sign_x in (-1,1):
        tube("Palm inlay." + side, glove,(sign_x*.027,-.027,-.033),
             (sign_x*.033,-.026,-.075),.0025,gold)
    for sign_x in (-1,1):
        for row in range(3):
            x = sign_x*(.023+.003*row)
            z = -.075-.004*row
            tube("Palm plate relief." + side,glove,
                 (x,-.022,z),(x+sign_x*.009,-.021,z+.003),.0012,dark_red)
    for digit, (_, coordinates) in DIGITS.items():
        points = [Vector((sign*x,y,z)) for x,y,z in coordinates]
        for j, (origin, end) in enumerate(zip(points,points[1:])):
            name = finger_name(side,digit,j)
            link = empty(name,glove,origin)
            axis = end-origin
            length = axis.length
            link.rotation_euler = Vector((0,0,-1)).rotation_difference(axis.normalized()).to_euler()
            radius = (.010 if digit == "Pinky" else .0125) * (1-j*.13)
            ellipsoid(name+" flex joint",link,(0,0,0),
                      (radius*.88,radius*.78,radius*.61),joint)
            shell(name+" stamped plate",link,
                  [(-length*.96,radius*.62,radius*.62,0),
                   (-length*.77,radius*.87,radius*.83,0),
                   (-length*.33,radius,radius*.83,0),
                   (-length*.18,radius*.83,radius*.71,0)],
                  red,360,0,10,thickness=.002,bevel=.0011)
            if j == 0:
                shell(name+" knuckle inset",link,
                      [(-length*.58,radius*1.01,radius*.94,0),
                       (-length*.29,radius*.89,radius*.89,0)],
                      gold,88,180,6,thickness=.0015,bevel=.0008)

    thigh = parts["Thigh_" + side]
    shell("Thigh cuirass." + side, thigh,
          [(-.397,.066,.067,0),(-.294,.089,.077,0),(-.103,.100,.094,0),
           (-.036,.084,.083,0)], red)
    shell("Gold quadriceps plate." + side, thigh,
          [(-.367,.069,.073,0),(-.263,.097,.084,0),(-.109,.105,.100,0),
           (-.076,.087,.089,0)], gold, 100, sign * 15)
    for z in (-.413,-.396):
        shell("Knee flex collar." + side, thigh, [(z,.061,.070,0),(z+.012,.064,.070,0)], joint)

    knee = parts["Knee_" + side]
    ellipsoid("Knee bearing." + side, knee, (0,0,0), (.065,.065,.060), joint)
    shell("Patella shield." + side, knee,
          [(-.066,.050,.076,0),(-.032,.070,.088,0),(.018,.071,.092,0),
           (.068,.049,.069,0)], red, 157)
    shin = parts["Shin_" + side]
    shell("Shin calf armor." + side, shin,
          [(-.438,.059,.052,0),(-.322,.061,.061,0),(-.163,.084,.078,.009),
           (-.078,.075,.072,.006),(-.044,.061,.058,0)], red)
    shell("Tibial insert." + side, shin,
          [(-.402,.058,.060,0),(-.231,.075,.074,0),(-.104,.077,.079,0)],
          gold, 60, sign*26, 8)
    boot = parts["Boot_" + side]
    shell("Boot and toe cap." + side, boot,
          [(-.106,.074,.133,-.045),(-.084,.079,.137,-.050),(-.049,.074,.128,-.049),
           (-.007,.063,.093,-.023),(.045,.059,.066,0)], red)
    shell("Boot sole." + side, boot,
          [(-.122,.075,.133,-.046),(-.104,.076,.136,-.047)], joint)

abdomen = parts["Abdomen"]
shell("Hip girdle", abdomen, [(-.100,.154,.095,0),(-.050,.173,.103,0),(.044,.154,.102,0)], red)
for i in range(4):
    z = .048 + .059 * i
    rx = .141 + .005 * i
    shell(f"Floating abdominal laminate {i+1}", abdomen,
          [(z,rx,.101,0),(z+.022,rx+.012,.111,0),(z+.064,rx+.008,.108,0)],
          red if i % 2 else dark_red, 292)
    shell(f"Rib joint band {i+1}", abdomen,
          [(z-.008,rx,.098,0),(z+.008,rx,.102,0)], joint)

chest = parts["Chest"]
shell("Thoracic back shell", chest, [(-.253,.159,.104,0),(-.145,.190,.126,.009),
      (-.049,.216,.120,.011),(.035,.158,.089,0)], red, 205, 180)
shell("Thoracic front shell", chest, [(-.255,.150,.112,0),(-.176,.178,.136,0),
      (-.085,.219,.145,0),(.014,.190,.114,0),(.046,.118,.078,0)], red, 173)
for sign in (-1,1):
    panel("Gold collar inlay " + str(sign), chest,
          [(sign*x,z) for x,z in ((.053,.019),(.135,.007),(.178,-.031),(.089,-.021))], -.098, gold)
    panel("Pectoral seam " + str(sign), chest,
          [(sign*x,z) for x,z in ((.045,-.119),(.143,-.098),(.171,-.092),
                                   (.145,-.111),(.052,-.137))], -.133, dark_red)
    tube("Exposed chest piston " + str(sign), chest, (sign*.13,.057,-.22),
         (sign*.18,.061,-.083), .013, steel)
disc("Reactor bezel", chest, (0,-.138,-.104), .054, .022, joint)
disc("Reactor retaining ring", chest, (0,-.151,-.104), .046, .010, steel)
reactor = empty("LAMP_Reactor", chest, (0,-.157,-.104))
disc("Round Arc Reactor", reactor, (0,0,0), .035, .008, light)

head_rings = [(-.118,.071,.085,.012),(-.060,.096,.102,.011),(.035,.106,.105,.010),
              (.104,.091,.088,.012),(.142,.061,.061,.013),(.156,.025,.027,.012),
              (.161,.004,.004,.012)]
for side, sign in (("L",1),("R",-1)):
    ear = parts["Shell_" + side]
    shell("Split cranial helmet shell." + side, ear, head_rings, red, 114, 125*sign)
    shell("Brow crown overlap." + side, ear,
          [(.079,.087,.088,.002),(.106,.079,.080,.005),(.137,.039,.046,.006),
           (.146,.008,.023,.006)], red, 77, sign * 39, 10)
    ellipsoid("Helmet ear actuator." + side, ear, (sign*.094,.008,-.027), (.015,.028,.036), dark_red)
    ellipsoid("Hinge journal." + side, ear, (sign*.080,-.047,.077), (.021,.021,.021), steel)
    shell("Cheek and temple armor." + side, ear,
          [(-.093,.081,.084,0),(-.053,.098,.101,0),(.024,.100,.106,0),(.068,.090,.093,0)],
          red, 46, sign*61, 8)

jaw = parts["Jaw"]
shell("Segmented red jaw", jaw, [(-.126,.040,.069,0),(-.109,.069,.091,0),
      (-.088,.082,.097,0),(-.062,.087,.097,0)], red, 224)
panel("Chin alloy insert", jaw, [(-.034,-.103),(.034,-.103),(.056,-.080),
                              (.043,-.070),(-.043,-.070),(-.056,-.080)], -.091, gold)

face = parts["Faceplate"]
hinge = empty("HINGE_VisorForehead", face, (0,-.052,.093))
# Mesh origin is at the forehead hinge, with all plate geometry below it.
visor = shell("Hinged gold faceplate", hinge,
      [(-.188,.048,.054,-.016),(-.159,.066,.067,-.012),(-.122,.084,.063,-.006),
       (-.069,.086,.060,-.008),(-.006,.073,.055,-.006),(.014,.057,.038,-.004)],
      gold, 139, 0, 14, thickness=.010)
for side, sign in (("L",1),("R",-1)):
    # Dark cheek channels border the gold plate and catch the polished bevel.
    channel = shell("Recessed cheek intake." + side, hinge,
          [(-.174,.064,.073,-.012),(-.146,.084,.076,-.009),
           (-.116,.093,.067,-.007),(-.096,.091,.064,-.007)],
          joint, 13, sign*65, 4, thickness=.005, bevel=.002)
    shell("Machined cheek trim." + side, hinge,
          [(-.174,.065,.074,-.011),(-.146,.085,.077,-.008),
           (-.105,.093,.068,-.006)], steel, 5, sign*57, 4, thickness=.004, bevel=.0017)
    for z,x,y in ((-.015,.062,-.031),(-.122,.073,-.047)):
        disc("Recessed visor fastener." + side,hinge,(sign*x,y,z),.0036,.002,gold)
panel("Forehead inlay surround",hinge,
      [(-.025,.013),(.025,.013),(.019,-.035),(.012,-.048),(-.012,-.048),(-.019,-.035)],
      -.065,dark_red,.004)
panel("Forehead inset",hinge,
      [(-.020,.015),(.020,.015),(.016,-.023),(-.016,-.023)],
      -.069,red,.004)
eyes = empty("LAMP_Eyes", hinge, (0,0,-.083))
for sign in (-1,1):
    cutout = [(sign*x,z) for x,z in ((.011,-.003),(.066,.006),(.065,-.005),(.019,-.013))]
    outline = panel("Narrow eye recess " + str(sign), eyes,
                    [(x*1.04,z*1.5) for x,z in cutout], 0, joint, .002)
    lens = panel("Narrow illuminated eye " + str(sign), eyes, cutout, 0, light, .002)
    for obj, clearance in ((outline,.008),(lens,.012)):
        for vertex in obj.data.vertices:
            x = vertex.co.x
            vertex.co.y = -.007 - .061 * math.sqrt(1-(x/.087)**2) - clearance
        obj.data.update()

# Frame-by-frame transform animation exports as standard glTF node channels.
for frame in range(1, scene.frame_end + 1):
    t = (frame - 1) / FPS
    for name, obj in parts.items():
        pos, angle, scale = sample(name, t)
        obj.location = pos
        obj.scale = (max(.025,scale),)*3
        obj.rotation_euler.x = 0 if name == "Faceplate" else math.radians(angle)
        for path in ("location","rotation_euler","scale"):
            obj.keyframe_insert(path, frame=frame, group=name)
        if name == "Faceplate":
            hinge.rotation_euler.x = math.radians(visor_angle(t))
            hinge.keyframe_insert("rotation_euler", frame=frame, group="Forehead hinge")
    for obj, part in ((eyes,"Faceplate"),(reactor,"Chest")):
        obj.scale = ((1 if locked(part,t) else .025),)*3
        obj.keyframe_insert("scale", frame=frame)

for label, time in (("Gloves",0),("Arms",1.2),("Torso",2.17),("Legs",2.94),
                    ("Helmet",4.8),("Lock",6.42)):
    scene.timeline_markers.new(label, frame=round(time*FPS)+1)

# Export just the extensible rig, including the mannequin and glows.
scene.frame_set(scene.frame_end)
bpy.ops.export_scene.gltf(filepath=str(ROOT / "MarkIII.glb"), export_format="GLB",
                         export_animations=True, export_animation_mode="SCENE",
                         export_current_frame=True, export_anim_scene_split_object=False, export_cameras=False, export_lights=False)

def aim(obj, at):
    obj.rotation_euler = (Vector(at)-obj.location).to_track_quat("-Z","Y").to_euler()

bpy.ops.object.camera_add(location=(2.6,-5.2,2.28))
cam = bpy.context.object
cam.name = "Inspection camera"
cam.data.type = "ORTHO"
cam.data.ortho_scale = 2.35
scene.camera = cam
aim(cam,(0,0,.94))
for label, pos, power, size, color in (
    ("Warm key",(2,-3,4),320,2.4,(1,.82,.65)),
    ("Cool edge",(-2,2,3),560,2,(.52,.73,1)),
    ("Front softbox",(-2,-3,1.8),105,2,(.85,.94,1)),
):
    data = bpy.data.lights.new(label,"AREA")
    data.energy, data.shape, data.size, data.color = power,"DISK",size,color
    obj = bpy.data.objects.new(label,data)
    scene.collection.objects.link(obj)
    obj.location = pos
    aim(obj,(0,0,1))
world = bpy.data.worlds.new("Studio charcoal")
world.use_nodes = True
world_nodes = world.node_tree.nodes
world_nodes.clear()
studio_texture = world_nodes.new("ShaderNodeTexEnvironment")
studio_texture.image = bpy.data.images.load(str(ROOT/"look"/"Studio.hdr"))
studio_texture.image.pack()
studio = world_nodes.new("ShaderNodeBackground")
studio.inputs["Strength"].default_value = .58
world.node_tree.links.new(studio_texture.outputs["Color"],studio.inputs["Color"])
back = world_nodes.new("ShaderNodeBackground")
back.inputs["Color"].default_value = (.024,.034,.05,1)
path = world_nodes.new("ShaderNodeLightPath")
mix = world_nodes.new("ShaderNodeMixShader")
for output, socket in ((path.outputs["Is Camera Ray"],mix.inputs[0]),
                       (studio.outputs[0],mix.inputs[1]),(back.outputs[0],mix.inputs[2])):
    world.node_tree.links.new(output,socket)
world.node_tree.links.new(mix.outputs[0],world_nodes.new("ShaderNodeOutputWorld").inputs["Surface"])
scene.world = world
scene.render.engine = "CYCLES"
scene.cycles.samples = 20
scene.cycles.use_denoising = True
scene.render.resolution_x = 540
scene.render.resolution_y = 650
scene.render.resolution_percentage = 100
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == "VIEW_3D":
            region = area.spaces.active.region_3d
            region.view_distance = 3.1
            region.view_location = (0,0,.94)
            region.view_rotation = cam.rotation_euler.to_quaternion()
            region.view_perspective = "ORTHO"
            area.spaces.active.shading.color_type = "MATERIAL"
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(ROOT/"MarkIII.blend"))

if "--inspect" in sys.argv:
    folder = ROOT / "inspection"
    folder.mkdir(exist_ok=True)
    for label, pos, frame in (
        ("Front",(0,-5,1.21),scene.frame_end),
        ("Side",(5,0,1.21),scene.frame_end),
        ("Three-quarter",(2.6,-5.2,2.28),scene.frame_end),
        ("Glove detail",(.83,-2.7,1.08),scene.frame_end),
        ("Helmet detail",(.43,-2.9,1.82),scene.frame_end),
        ("Helmet assembly",(2.6,-5.2,2.28),171),
    ):
        scene.frame_set(frame)
        cam.location = pos
        cam.data.ortho_scale = {"Glove detail":.36,"Helmet detail":.38}.get(label,2.35)
        aim(cam,(.35,0,.89) if label == "Glove detail" else (0,0,1.71 if label == "Helmet detail" else .94))
        scene.render.filepath = str(folder/f"{label}.png")
        bpy.ops.render.render(write_still=True)




