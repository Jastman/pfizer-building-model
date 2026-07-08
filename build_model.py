"""
235 East 42nd Street (Pfizer Building) - structural massing model.

Massing per public record (Wikipedia / CTBUH / NYT 1959 + 2024-2026 coverage):
  - 33 stories, 409 ft (124.7 m) high  -> ~3.78 m floor-to-floor
  - NW corner of Second Ave & E 42nd St
  - Frontage: 225 ft (68.6 m) on 42nd St (south), 125 ft (38.1 m) on 43rd St (north)
    -> tapered through-block footprint (trapezoid), east face on Second Ave
  - Setbacks on the 42nd St facade at the 11th and 15th stories
  - Glass-and-aluminum International Style curtain wall
Incident 2026-07-07: two wide-flange columns buckled at the 21st floor,
sagging floors 21-26, facade brick loss. Public reporting gives "north side"
but not an exact bay gridline; column bay is modeled as a probable location.

Outputs:
  pfizer_235e42_damage.glb       - static, failure zone highlighted
  pfizer_235e42_remediation.glb  - 6-step animated remediation w/ text banners
"""
import math, io
import numpy as np
from PIL import Image as PILImage
from PIL import ImageDraw, ImageFont
from pygltflib import *
from pygltflib import Image as GLTFImage

# ---------------- dimensions (meters, glTF Y-up; +X east, +Z south) ----------
FT = 0.3048
NFLOORS = 33
H = 409 * FT                      # CTBUH / Wikipedia
FH = H / NFLOORS

# 235 E 42nd geometry from reported dimensions:
# - 225 ft frontage on 42nd (south), 125 ft frontage on 43rd (north)
# - 823,623 sf across 33 stories -> ~24,958 sf average floor plate
# Treat plan as a through-block tapered trapezoid (not L-shape).
SOUTH_W = 225 * FT
NORTH_W = 125 * FT
AVG_FLOOR_AREA_FT2 = 823623 / 33
DEPTH_FT = (2 * AVG_FLOOR_AREA_FT2) / (225 + 125)  # trapezoid area inversion
LOT_D = DEPTH_FT * FT

# East facade lines up on Second Avenue; west edge tapers toward the north.
XE = SOUTH_W / 2
XW_S = -SOUTH_W / 2
XW_N = XE - NORTH_W
X0, X1 = XW_S, XE
ZS, ZN = LOT_D / 2, -LOT_D / 2

SLAB_T = 0.32
COL_S = 0.55
BAY = 6.0

# tiers: setbacks on the 42nd Street (south) facade at stories 11 and 15.
SB1_LV, SB2_LV = 10, 14
SETBACK_S = {0: 0.0, 1: 2.4, 2: 4.9}  # meters recessed from 42nd facade
def tier_of(lv): return 0 if lv < SB1_LV else (1 if lv < SB2_LV else 2)
def south_z(lv): return ZS - SETBACK_S[tier_of(lv)]
def west_x_at(z):
    t = (z - ZN) / (ZS - ZN)
    return XW_N + t * (XW_S - XW_N)
def footprint_strips(lv, n=22):
    """Approximate tapered trapezoid slab with z-strips: (cx, cz, sx, sz)."""
    zs = south_z(lv)
    dz = (zs - ZN) / n
    strips = []
    for i in range(n):
        z0 = ZN + i * dz
        z1 = z0 + dz
        zc = (z0 + z1) / 2
        xw = west_x_at(zc)
        strips.append(((xw + XE) / 2, zc, XE - xw, dz * 1.02))
    return strips

FAIL_LO, FAIL_HI = 20, 26        # sagging slab levels (floors 21-26)
BUCKLE_LV = 20                   # 21st floor column segment

# ---------------- geometry primitives ----------------
def unit_cube():
    p, n, idx = [], [], []
    faces = [
        ((0,0,1),  [(-.5,0,.5),(.5,0,.5),(.5,1,.5),(-.5,1,.5)]),
        ((0,0,-1), [(.5,0,-.5),(-.5,0,-.5),(-.5,1,-.5),(.5,1,-.5)]),
        ((1,0,0),  [(.5,0,.5),(.5,0,-.5),(.5,1,-.5),(.5,1,.5)]),
        ((-1,0,0), [(-.5,0,-.5),(-.5,0,.5),(-.5,1,.5),(-.5,1,-.5)]),
        ((0,1,0),  [(-.5,1,.5),(.5,1,.5),(.5,1,-.5),(-.5,1,-.5)]),
        ((0,-1,0), [(-.5,0,-.5),(.5,0,-.5),(.5,0,.5),(-.5,0,.5)]),
    ]
    for nor, quad in faces:
        b = len(p); p += quad; n += [nor]*4
        idx += [b,b+1,b+2, b,b+2,b+3]
    return (np.array(p,np.float32), np.array(n,np.float32), np.array(idx,np.uint16))

def unit_quad():   # XY plane, facing +Z, centered, with UVs
    p = np.array([(-.5,-.5,0),(.5,-.5,0),(.5,.5,0),(-.5,.5,0)], np.float32)
    n = np.array([(0,0,1)]*4, np.float32)
    uv = np.array([(0,1),(1,1),(1,0),(0,0)], np.float32)
    i = np.array([0,1,2,0,2,3], np.uint16)
    return p, n, uv, i

CPOS, CNRM, CIDX = unit_cube()
QPOS, QNRM, QUV, QIDX = unit_quad()

def mat(name, rgba, metallic=0.0, rough=0.85, emissive=None, blend=False):
    m = Material(name=name, doubleSided=True,
        pbrMetallicRoughness=PbrMetallicRoughness(
            baseColorFactor=list(rgba), metallicFactor=metallic, roughnessFactor=rough))
    if emissive: m.emissiveFactor = list(emissive)
    if blend: m.alphaMode = "BLEND"
    return m

MATS = dict(
    slab    = mat("ConcreteSlab", (0.72,0.71,0.69,1)),
    steel   = mat("SteelColumn",  (0.45,0.47,0.52,1), metallic=0.9, rough=0.45),
    core    = mat("Core",         (0.58,0.57,0.55,1)),
    glass   = mat("AlumGlassCurtainWall", (0.55,0.68,0.72,0.22), metallic=0.5, rough=0.18, blend=True),
    buckled = mat("BuckledColumn",(0.85,0.08,0.05,1), metallic=0.8, rough=0.4, emissive=(0.5,0.02,0.01)),
    sagslab = mat("SaggingSlab",  (0.92,0.45,0.10,1), emissive=(0.25,0.08,0.0)),
    hazard  = mat("HazardZone",   (1.0,0.10,0.05,0.13), rough=1.0, blend=True),
    shoring = mat("ShoringPost",  (0.95,0.80,0.08,1), metallic=0.6, rough=0.5),
    newcol  = mat("NewColumn",    (0.10,0.75,0.20,1), metallic=0.85, rough=0.4, emissive=(0.0,0.18,0.03)),
    sensor  = mat("Sensor",       (0.05,0.75,0.95,1), emissive=(0.02,0.35,0.5)),
    ground  = mat("Ground",       (0.35,0.36,0.34,1)),
    asphalt = mat("Asphalt",      (0.15,0.15,0.17,1), rough=1.0),
)

def quat_z(deg):
    a = math.radians(deg)/2
    return [0,0,math.sin(a),math.cos(a)]
def quat_y(deg):
    a = math.radians(deg) / 2
    return [0, math.sin(a), 0, math.cos(a)]

class Builder:
    def __init__(self):
        self.nodes = []; self.banners = []   # banners: (node_idx, png_bytes)
    def box(self, name, matkey, cx, cz, y0, sx, sy, sz, rot=None):
        n = Node(name=name, translation=[cx,y0,cz], scale=[sx,sy,sz])
        if rot: n.rotation = rot
        n.extras = {"mat": matkey}
        self.nodes.append(n); return len(self.nodes)-1
    def banner(self, name, png, cx, cy, cz, w, h, face_north=False, rot=None):
        n = Node(name=name, translation=[cx,cy,cz], scale=[w,h,1])
        if rot: n.rotation = rot
        elif face_north: n.rotation = [0,1,0,0]   # 180 deg about Y
        n.extras = {"banner": True}
        self.nodes.append(n); self.banners.append((len(self.nodes)-1, png))
        return len(self.nodes)-1

# ---------------- banner texture rendering ----------------
def render_banner(step_no, title, lines, w=1024, h=280):
    img = PILImage.new("RGBA", (w,h), (16,18,22,235))
    d = ImageDraw.Draw(img)
    try:
        f_big = ImageFont.truetype("arialbd.ttf", 56)
        f_sm  = ImageFont.truetype("arial.ttf", 34)
    except OSError:
        f_big = f_sm = ImageFont.load_default()
    d.rectangle([0,0,w-1,h-1], outline=(240,200,20,255), width=6)
    d.rectangle([24,24,150,96], fill=(240,200,20,255))
    d.text((60,34), str(step_no), font=f_big, fill=(20,20,20,255))
    d.text((180,32), title, font=f_big, fill=(255,255,255,255))
    for i, ln in enumerate(lines):
        d.text((40,130+44*i), ln, font=f_sm, fill=(210,214,220,255))
    buf = io.BytesIO(); img.save(buf, "PNG"); return buf.getvalue()

def render_label(text, w=1024, h=192, rotate=False):
    """street name label: white text, translucent dark bg"""
    img = PILImage.new("RGBA", (w,h), (0,0,0,0))
    d = ImageDraw.Draw(img)
    try: f = ImageFont.truetype("arialbd.ttf", 110)
    except OSError: f = ImageFont.load_default()
    bb = d.textbbox((0,0), text, font=f)
    d.text(((w-bb[2])//2, (h-bb[3])//2-8), text, font=f, fill=(255,255,255,255))
    if rotate: img = img.transpose(PILImage.ROTATE_90)
    buf = io.BytesIO(); img.save(buf, "PNG"); return buf.getvalue()

# flat-on-ground quad, readable from the north-side default camera
Q_FLAT = [0, 0.70710678, 0.70710678, 0]

def add_streets(b):
    sw = 14.0   # street width
    b.box("St_42nd","asphalt", 0, ZS+3+sw/2, 0.02, SOUTH_W+44, 0.05, sw)
    b.box("St_43rd","asphalt", 0, ZN-3-sw/2, 0.02, SOUTH_W+44, 0.05, sw)
    b.box("Av_2nd","asphalt",  X1+3+sw/2, 0, 0.02, sw, 0.05, LOT_D+44)
    b.banner("Lbl_42nd", render_label("E 42ND ST"), 0, 0.3, ZS+3+sw/2, 42, 7.9, rot=Q_FLAT)
    b.banner("Lbl_43rd", render_label("E 43RD ST"), 0, 0.3, ZN-3-sw/2, 42, 7.9, rot=Q_FLAT)
    b.banner("Lbl_2av", render_label("SECOND AVE", rotate=True),
             X1+3+sw/2, 0.3, 0, 7.9, 42, rot=Q_FLAT)
    # sidewalk-side hint for orientation: small N arrow plate
    b.banner("Lbl_N", render_label("N ^"), X0-14, 0.3, ZN-3-sw/2, 12, 2.3, rot=Q_FLAT)

# ---------------- building assembly ----------------
def perimeter_cols(lv):
    """Column (x,z) positions along tapered trapezoid perimeter."""
    zs = south_z(lv)
    pts = set()
    def line(x0,z0,x1,z1):
        L = math.hypot(x1-x0, z1-z0); n = max(1, round(L/BAY))
        for i in range(n+1):
            pts.add((round(x0+(x1-x0)*i/n,2), round(z0+(z1-z0)*i/n,2)))
    m = COL_S  # light inset
    xw_s = west_x_at(zs)
    xw_n = west_x_at(ZN)
    line(xw_s + m, zs - m, XE - m, zs - m)    # south face (42nd)
    line(XE - m, zs - m, XE - m, ZN + m)      # east face (2nd Ave)
    line(XE - m, ZN + m, xw_n + m, ZN + m)    # north face (43rd)
    line(xw_n + m, ZN + m, xw_s + m, zs - m)  # west tapered face
    return sorted(pts)

# Two buckled columns (public evidence): north facade near a localized section.
# Source language identifies "north side" but not exact gridline, so anchor
# to two adjacent north-face bays toward the northeast quadrant.
_north_cols = sorted(
    [p for p in perimeter_cols(BUCKLE_LV) if abs(p[1] - (ZN + COL_S)) < 1.2],
    key=lambda p: p[0]
)
_i = max(1, int(0.72 * (len(_north_cols) - 1)))
BUCKLED_XZ = [_north_cols[_i - 1], _north_cols[_i]]
print("buckled columns (probable):", BUCKLED_XZ)

def build_building(b, damaged=True):
    out = {"sag": [], "buckled": [], "hazard": None, "sensors": []}
    b.box("Ground","ground", 0,0, -0.6, SOUTH_W+44, 0.6, LOT_D+44)
    add_streets(b)
    # slabs
    for lv in range(NFLOORS+1):
        y = lv*FH
        in_fail = damaged and FAIL_LO <= lv <= FAIL_HI
        dy = -0.9*math.sin(math.pi*(lv-FAIL_LO)/(FAIL_HI-FAIL_LO+1)) if in_fail else 0.0
        for j,(cx,cz,sx,sz) in enumerate(footprint_strips(min(lv, NFLOORS-1))):
            nid = b.box(f"Slab_L{lv}_{j}", "sagslab" if in_fail else "slab",
                        cx, cz, y+dy, sx, SLAB_T, sz)
            if in_fail: out["sag"].append((nid, cx, cz, y, dy))
    # columns
    for lv in range(NFLOORS):
        y = lv*FH
        for (x,z) in perimeter_cols(lv):
            if damaged and lv == BUCKLE_LV and any(
                    abs(x-bx)<0.6 and abs(z-bz)<0.6 for bx,bz in BUCKLED_XZ):
                n1 = b.box(f"Buckled_{x}_lo","buckled", x, z, y,
                           COL_S*1.7, FH/2*1.1, COL_S*1.7, rot=quat_z(20))
                n2 = b.box(f"Buckled_{x}_hi","buckled", x-0.62, z, y+FH/2,
                           COL_S*1.7, FH/2*1.1, COL_S*1.7, rot=quat_z(-20))
                out["buckled"] += [n1, n2]
            else:
                b.box(f"Col_{x}_{z}_L{lv}", "steel", x, z, y, COL_S, FH, COL_S)
    # core (approximate central-east service core)
    b.box("Core","core", XE - 15, (ZN + ZS) / 2, 0, 15, H, 8)
    # curtain wall per tier
    t = 0.12; off = 0.55
    for ti,(lv0,lv1) in enumerate([(0,SB1_LV),(SB1_LV,SB2_LV),(SB2_LV,NFLOORS)]):
        y0, hh = lv0*FH, (lv1-lv0)*FH
        zs = south_z(lv0)
        xw_s = west_x_at(zs)
        xw_n = west_x_at(ZN)
        b.box(f"Glass_S{ti}","glass", (xw_s+XE)/2, zs+off, y0, (XE-xw_s)+1, hh, t)
        b.box(f"Glass_E{ti}","glass", XE+off, (ZN+zs)/2, y0, t, hh, zs-ZN+1)
        b.box(f"Glass_N{ti}","glass", (xw_n+XE)/2, ZN-off, y0, (XE-xw_n)+1, hh, t)
        west_len = math.hypot((xw_s - xw_n), (zs - ZN))
        west_ang = math.degrees(math.atan2((xw_s - xw_n), (zs - ZN)))
        b.box(f"Glass_W{ti}","glass", (xw_s+xw_n)/2 - 0.15, (zs+ZN)/2, y0,
              t, hh, west_len + 1, rot=quat_y(west_ang))
    if damaged:
        hz_x = (BUCKLED_XZ[0][0] + BUCKLED_XZ[1][0]) / 2
        out["hazard"] = b.box("HazardZone","hazard", hz_x, ZN + 4.5,
                              FAIL_LO*FH-1.5, 30, (FAIL_HI-FAIL_LO)*FH+4, 18)
    return out

# ---------------- glTF assembly ----------------
def assemble(b, animations=None, path="out.glb", extras=None):
    g = GLTF2(asset=Asset(version="2.0",
        generator="massing model from public data - not construction documents"))
    if extras: g.asset.extras = extras
    blob = b""
    views, accs = [], []
    def add_view(data, target=None):
        nonlocal blob
        off = len(blob); blob += data; blob += b"\0"*((-len(blob))%4)
        v = BufferView(buffer=0, byteOffset=off, byteLength=len(data))
        if target: v.target = target
        views.append(v); return len(views)-1
    def add_acc(view, ctype, count, atype, mn=None, mx=None):
        a = Accessor(bufferView=view, componentType=ctype, count=count, type=atype)
        if mn is not None: a.min, a.max = mn, mx
        accs.append(a); return len(accs)-1
    # cube geometry
    cp = add_acc(add_view(CPOS.tobytes(), ARRAY_BUFFER), FLOAT, len(CPOS), "VEC3",
                 CPOS.min(0).tolist(), CPOS.max(0).tolist())
    cn = add_acc(add_view(CNRM.tobytes(), ARRAY_BUFFER), FLOAT, len(CNRM), "VEC3")
    ci = add_acc(add_view(CIDX.tobytes(), ELEMENT_ARRAY_BUFFER), UNSIGNED_SHORT, len(CIDX), "SCALAR")
    # quad geometry
    qp = add_acc(add_view(QPOS.tobytes(), ARRAY_BUFFER), FLOAT, len(QPOS), "VEC3",
                 QPOS.min(0).tolist(), QPOS.max(0).tolist())
    qn = add_acc(add_view(QNRM.tobytes(), ARRAY_BUFFER), FLOAT, len(QNRM), "VEC3")
    qt = add_acc(add_view(QUV.tobytes(), ARRAY_BUFFER), FLOAT, len(QUV), "VEC2")
    qi = add_acc(add_view(QIDX.tobytes(), ELEMENT_ARRAY_BUFFER), UNSIGNED_SHORT, len(QIDX), "SCALAR")

    g.materials = list(MATS.values())
    midx = {k:i for i,k in enumerate(MATS)}
    mesh_of = {}
    for k in MATS:
        g.meshes.append(Mesh(name=f"cube_{k}", primitives=[Primitive(
            attributes=Attributes(POSITION=cp, NORMAL=cn), indices=ci, material=midx[k])]))
        mesh_of[k] = len(g.meshes)-1
    # banner images/materials/meshes
    g.samplers = [Sampler(magFilter=LINEAR, minFilter=LINEAR_MIPMAP_LINEAR,
                          wrapS=CLAMP_TO_EDGE, wrapT=CLAMP_TO_EDGE)]
    banner_mesh = {}
    for node_idx, png in b.banners:
        iv = add_view(png)
        g.images.append(GLTFImage(bufferView=iv, mimeType="image/png"))
        g.textures.append(Texture(sampler=0, source=len(g.images)-1))
        ti = len(g.textures)-1
        g.materials.append(Material(name=f"Banner{node_idx}", doubleSided=True,
            alphaMode="BLEND",
            pbrMetallicRoughness=PbrMetallicRoughness(
                baseColorTexture=TextureInfo(index=ti),
                metallicFactor=0.0, roughnessFactor=1.0),
            emissiveTexture=TextureInfo(index=ti), emissiveFactor=[1,1,1]))
        g.meshes.append(Mesh(name=f"banner{node_idx}", primitives=[Primitive(
            attributes=Attributes(POSITION=qp, NORMAL=qn, TEXCOORD_0=qt),
            indices=qi, material=len(g.materials)-1)]))
        banner_mesh[node_idx] = len(g.meshes)-1

    for i, n in enumerate(b.nodes):
        if n.extras and n.extras.get("banner"):
            n.mesh = banner_mesh[i]
        else:
            n.mesh = mesh_of[n.extras["mat"]]
        n.extras = None
    g.nodes = b.nodes
    g.scenes = [Scene(nodes=list(range(len(g.nodes))))]; g.scene = 0

    if animations:
        anim = Animation(name="Remediation", samplers=[], channels=[])
        for node_id, prop, times, values, interp in animations:
            tarr = np.array(times, np.float32); varr = np.array(values, np.float32)
            ta = add_acc(add_view(tarr.tobytes()), FLOAT, len(tarr), "SCALAR",
                         [float(tarr.min())], [float(tarr.max())])
            va = add_acc(add_view(varr.tobytes()), FLOAT, len(varr),
                         "VEC4" if prop=="rotation" else "VEC3")
            s = len(anim.samplers)
            anim.samplers.append(AnimationSampler(input=ta, output=va, interpolation=interp))
            anim.channels.append(AnimationChannel(sampler=s,
                target=AnimationChannelTarget(node=node_id, path=prop)))
        g.animations = [anim]

    g.bufferViews = views; g.accessors = accs
    g.buffers = [Buffer(byteLength=len(blob))]
    g.set_binary_blob(blob)
    g.save_binary(path)
    print(f"wrote {path}: {len(b.nodes)} nodes, {len(blob)/1024:.0f} KiB")

# ================= 1) static damage model =================
b1 = Builder()
build_building(b1, damaged=True)
assemble(b1, path="pfizer_235e42_damage.glb")

# ================= 2) step-by-step remediation animation =================
STEPS = [
    ("Assess & monitor",
     ["Structural engineers survey damage; tilt/vibration sensors",
      "installed on floors 20-26. Frozen zone enforced at street level."]),
    ("Erect emergency shoring & trusses",
     ["Shoring posts and emergency truss X-braces installed on floors",
      "18-21 to bypass the buckled columns and arrest movement."]),
    ("Hydraulic re-leveling",
     ["Sagging floors 21-26 are jacked back toward level in small,",
      "monitored increments under staged loading."]),
    ("Remove buckled columns",
     ["With load fully transferred to shoring, the two failed",
      "wide-flange column segments are cut out and removed."]),
    ("Install replacement columns",
     ["New W-section columns spliced in with full-penetration welds;",
      "connections inspected (UT) before load transfer back."]),
    ("Verify & clear",
     ["Instrumentation confirms stability over monitoring period.",
      "Shoring de-tensioned; DOB sign-off; frozen zone lifted."]),
]
SD = 8.0                       # seconds per step
T = SD*len(STEPS)
def st(i): return i*SD         # step start time

b2 = Builder()
ids = build_building(b2, damaged=True)
anims = []

# banners: above the roof, facing north (damage side), one per step
BW, BH = 60, 16.4
for i,(title,lines) in enumerate(STEPS):
    png = render_banner(i+1, title, lines)
    nid = b2.banner(f"Banner{i+1}", png, (west_x_at(ZN)+XE)/2, H+18, ZN-2, BW, BH, face_north=True)
    t0, t1 = st(i), st(i+1)
    # visible only during its window: keys at 0(off), t0(on), t1(off)
    kt = [0.0, t0, t1] ; kv = [[BW*.001,BH*.001,1],[BW,BH,1],[BW*.001,BH*.001,1]]
    if i == 0: kt, kv = [0.0, t1], [[BW,BH,1],[BW*.001,BH*.001,1]]
    if i == len(STEPS)-1: kt, kv = kt[:2], kv[:2]  # last stays on
    anims.append((nid, "scale", kt, kv, "STEP"))

# highlight ring that hugs the work zone during steps 2-5 (pulses)
ring = b2.box("WorkZoneRing", "shoring", (BUCKLED_XZ[0][0]+BUCKLED_XZ[1][0])/2,
              ZN+2.5, (BUCKLE_LV-0.5)*FH, 22, 0.4, 10)
rk, rv = [0.0], [[.001]*3]
tt = st(1)
while tt < st(5):
    rk += [tt, tt+0.8];  rv += [[22,0.4,10],[16,0.4,8]]
    tt += 1.6
rk += [st(5)]; rv += [[.001]*3]
anims.append((ring, "scale", rk, rv, "LINEAR"))

# STEP 1: sensors appear on failure floors (north face) - large & staggered
for lv in range(FAIL_LO, FAIL_HI+1):
    for sx in (5, 15, 25):
        nid = b2.box(f"Sensor_L{lv}_{sx}", "sensor", sx, ZN-1.0, lv*FH+1.0, 1,1,1)
        t0 = 1.0 + (lv-FAIL_LO)*0.8
        anims.append((nid, "scale", [0, t0, t0+1.2],
                      [[.001]*3, [.001]*3, [2.0,2.0,2.0]], "LINEAR"))
# STEP 2: shoring posts + truss X-braces on floors 18-21 at buckled columns
for bx,bz in BUCKLED_XZ:
    for dx in (-2.5, 2.5):
        for lv in range(BUCKLE_LV-2, BUCKLE_LV+2):
            k = lv-(BUCKLE_LV-2)
            nid = b2.box(f"Shore_{bx+dx}_{lv}", "shoring", bx+dx, bz+1.2, lv*FH, 1.3, FH, 1.3)
            anims.append((nid, "scale", [0, st(1)+k*0.9, st(1)+2.5+k*0.9],
                          [[1.3,.001,1.3],[1.3,.001,1.3],[1.3,FH,1.3]], "LINEAR"))
    # emergency truss diagonals between posts (X-braces per level)
    for lv in range(BUCKLE_LV-2, BUCKLE_LV+2):
        for ang in (47, -47):
            y0 = lv*FH if ang > 0 else (lv+1)*FH
            nid = b2.box(f"Truss_{bx}_{lv}_{ang}", "shoring", bx+(2.4 if ang>0 else -2.4),
                         bz+1.2, y0, 0.55, 6.3, 0.55, rot=quat_z(ang))
            anims.append((nid, "scale", [0, st(1)+4.5, st(2)-0.5],
                          [[.55,.001,.55],[.55,.001,.55],[.55,6.3,.55]], "LINEAR"))
# STEP 3: re-level sagging slabs (slow, monitored)
for nid,cx,cz,y,dy in ids["sag"]:
    anims.append((nid, "translation", [0, st(2), st(3)-0.5],
                  [[cx,y+dy,cz],[cx,y+dy,cz],[cx,y,cz]], "LINEAR"))
# STEP 4: remove buckled column segments (blink 3x then vanish)
for nid in ids["buckled"]:
    s = b2.nodes[nid].scale
    big = [s[0]*1.6, s[1], s[2]*1.6]
    anims.append((nid, "scale",
                  [0, st(3), st(3)+1, st(3)+2, st(3)+3, st(3)+4, st(4)-1],
                  [s, s, big, s, big, s, [s[0],0.001,s[2]]], "LINEAR"))
# STEP 5: new columns grow in
for bx,bz in BUCKLED_XZ:
    nid = b2.box(f"NewCol_{bx}", "newcol", bx, bz, BUCKLE_LV*FH, COL_S*1.6, FH, COL_S*1.6)
    anims.append((nid, "scale", [0, st(4), st(5)-1],
                  [[COL_S*1.6,.001,COL_S*1.6]]*2 + [[COL_S*1.6,FH,COL_S*1.6]], "LINEAR"))
# STEP 6: shoring de-tensions (fades down) and hazard zone clears
hz = ids["hazard"]; hs = b2.nodes[hz].scale
anims.append((hz, "scale", [0, st(5), T-1], [hs, hs, [hs[0],.001,hs[2]]], "LINEAR"))

assemble(b2, animations=anims, path="pfizer_235e42_remediation.glb",
         extras={"steps":[{"n":i+1,"t0":i*SD,"t1":(i+1)*SD,"title":t,"text":" ".join(l)}
                          for i,(t,l) in enumerate(STEPS)]})
