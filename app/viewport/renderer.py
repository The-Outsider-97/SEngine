"""Draws compiled documents with OpenGL 3.3. Depends on data only, never on widgets.

Geometry, materials and textures come from the verified native asset, matrices from the
native rig evaluator or physics recording. Colours are linear until the final pass.
"""

import json
from dataclasses import dataclass, field
from hashlib import sha256
from uuid import UUID

import moderngl
import numpy as np

SHADOW = 2048
LIT, UNLIT, SOLID, WIRE = "Lit", "Unlit", "Solid", "Wireframe"
MODES = (LIT, SOLID, UNLIT, WIRE)

VERTEX = """#version 330 core
uniform mat4 u_view_projection, u_model, u_light;
uniform mat3 u_normal;
in vec3 in_position; in vec3 in_normal; in vec2 in_uv;
out vec3 v_world; out vec3 v_normal; out vec2 v_uv; out vec4 v_light;
void main() {
    vec4 world = u_model * vec4(in_position, 1.0);
    v_world = world.xyz; v_normal = u_normal * in_normal; v_uv = in_uv;
    v_light = u_light * world;
    gl_Position = u_view_projection * world;
}"""
FLAT = """#version 330 core
uniform mat4 u_view_projection, u_model;
in vec3 in_position;
void main() { gl_Position = u_view_projection * u_model * vec4(in_position, 1.0); }"""
NOTHING = "#version 330 core\nvoid main() {}"
IDENTITY = """#version 330 core
uniform int u_id; out int f_id;
void main() { f_id = u_id; }"""
SURFACE = """#version 330 core
uniform vec4 u_base; uniform vec3 u_emissive; uniform vec2 u_surface;
uniform ivec3 u_maps; uniform int u_mode; uniform float u_cutoff;
uniform sampler2D u_base_map, u_surface_map, u_emissive_map; uniform sampler2DShadow u_shadow;
uniform vec3 u_eye, u_back, u_sun, u_sun_colour; uniform int u_ortho;
uniform int u_points; uniform vec3 u_point_at[4], u_point_colour[4];
in vec3 v_world; in vec3 v_normal; in vec2 v_uv; in vec4 v_light;
layout(location = 0) out vec4 f_colour; layout(location = 1) out vec4 f_normal;
const float PI = 3.14159265;
float shadow(vec3 n) {
    vec3 p = v_light.xyz / v_light.w * 0.5 + 0.5;
    if (any(lessThan(p, vec3(0.0))) || any(greaterThan(p, vec3(1.0)))) return 1.0;
    float bias = mix(0.0022, 0.0006, clamp(dot(n, u_sun), 0.0, 1.0)), sum = 0.0;
    float texel = 1.0 / float(textureSize(u_shadow, 0).x);
    for (int x = -2; x <= 2; x++) for (int y = -2; y <= 2; y++)
        sum += texture(u_shadow, vec3(p.xy + vec2(x, y) * texel * 1.4, p.z - bias));
    return sum / 25.0;
}
vec3 sky(vec3 d, float rough) {
    vec3 up = vec3(0.62, 0.68, 0.76), side = vec3(0.30, 0.33, 0.38), down = vec3(0.13, 0.13, 0.14);
    float t = d.z;
    vec3 c = t > 0.0 ? mix(side, up, smoothstep(0.0, 0.9, t)) : mix(side, down, smoothstep(0.0, 0.5, -t));
    // Two soft ceiling panels keep metal and paint readable.
    float panel = smoothstep(0.55, 0.95, t) * (0.6 + 0.4 * smoothstep(-0.2, 0.6, -d.y));
    return c + vec3(1.0, 0.98, 0.94) * panel * mix(1.1, 0.15, rough);
}
vec3 direct(vec3 n, vec3 v, vec3 l, vec3 light, vec3 albedo, vec3 f0, float rough, float metal) {
    float nl = max(dot(n, l), 0.0); if (nl <= 0.0) return vec3(0.0);
    vec3 h = normalize(v + l);
    float nv = max(dot(n, v), 1e-3), nh = clamp(dot(n, h), 0.0, 1.0), vh = clamp(dot(v, h), 0.0, 1.0);
    float a = rough * rough, a2 = a * a, d = nh * nh * (a2 - 1.0) + 1.0, k = (rough + 1.0) * (rough + 1.0) / 8.0;
    float g = 1.0 / ((nv * (1.0 - k) + k) * (nl * (1.0 - k) + k));
    vec3 f = f0 + (1.0 - f0) * pow(1.0 - vh, 5.0);
    return ((1.0 - f) * (1.0 - metal) * albedo / PI + f * (a2 / (PI * d * d)) * g * 0.25) * light * nl;
}
void main() {
    vec3 v = u_ortho == 1 ? u_back : normalize(u_eye - v_world);
    vec3 n = normalize(v_normal);
    if (dot(n, v) < 0.0) n = -n;
    f_normal = vec4(n * 0.5 + 0.5, 1.0);
    vec4 base = u_base; vec2 surface = u_surface; vec3 emissive = u_emissive;
    if (u_maps.x == 1) base *= texture(u_base_map, v_uv);
    if (u_maps.y == 1) surface *= texture(u_surface_map, v_uv).bg;
    if (u_maps.z == 1) emissive *= texture(u_emissive_map, v_uv).rgb;
    if (base.a < u_cutoff) discard;
    if (u_mode == 1) { base.rgb = vec3(0.42, 0.44, 0.47); surface = vec2(0.0, 0.7); emissive = vec3(0.0); }
    if (u_mode == 2) { f_colour = vec4(base.rgb * 0.8 + emissive, base.a); return; }
    float metal = surface.x, rough = clamp(surface.y, 0.06, 1.0);
    vec3 f0 = mix(vec3(0.04), base.rgb, metal);
    vec3 colour = direct(n, v, u_sun, u_sun_colour * shadow(n), base.rgb, f0, rough, metal);
    for (int i = 0; i < u_points; i++) {
        vec3 to = u_point_at[i] - v_world; float d2 = max(dot(to, to), 0.01);
        colour += direct(n, v, to / sqrt(d2), u_point_colour[i] / d2, base.rgb, f0, rough, metal);
    }
    vec3 fill = normalize(u_back + vec3(0.0, 0.0, 0.35));
    colour += direct(n, v, fill, vec3(0.42, 0.45, 0.50), base.rgb, f0, rough, metal);
    float nv = clamp(dot(n, v), 0.0, 1.0);
    vec3 fresnel = f0 + (max(vec3(1.0 - rough), f0) - f0) * pow(1.0 - nv, 5.0);
    colour += (1.0 - fresnel) * (1.0 - metal) * base.rgb * sky(n, 1.0) * 0.85;
    colour += fresnel * sky(reflect(-v, n), rough) * mix(1.0, 0.45, rough);
    f_colour = vec4(colour + emissive, base.a);
}"""
SCREEN = """#version 330 core
in vec2 in_position; out vec2 v_uv;
void main() { v_uv = in_position * 0.5 + 0.5; gl_Position = vec4(in_position, 0.0, 1.0); }"""
COMPOSITE = """#version 330 core
uniform sampler2D u_colour, u_depth, u_normals, u_mask;
uniform mat4 u_projection, u_inverse, u_view; uniform vec2 u_size; uniform vec3 u_accent;
uniform int u_occlusion, u_clear; uniform float u_line;
in vec2 v_uv; out vec4 f_colour;
vec3 place(vec2 uv) {
    vec4 p = u_inverse * vec4(vec3(uv, texture(u_depth, uv).r) * 2.0 - 1.0, 1.0);
    return p.xyz / p.w;
}
float occlusion() {
    if (texture(u_depth, v_uv).r >= 1.0) return 1.0;
    vec3 p = place(v_uv), n = normalize(mat3(u_view) * (texture(u_normals, v_uv).xyz * 2.0 - 1.0));
    float turn = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) * 6.2831853;
    float sum = 0.0, reach = 0.32;
    for (int i = 0; i < 16; i++) {
        float t = (float(i) + 0.5) / 16.0, a = turn + float(i) * 2.399963;
        vec4 q = u_projection * vec4(p + vec3(cos(a), sin(a), 0.0) * reach * sqrt(t), 1.0);
        vec2 uv = q.xy / q.w * 0.5 + 0.5;
        if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) continue;
        vec3 d = place(uv) - p; float len = length(d);
        sum += max(dot(n, d / max(len, 1e-4)) - 0.12, 0.0) * smoothstep(reach * 1.6, 0.0, len);
    }
    return clamp(1.0 - sum / 16.0 * 2.6, 0.25, 1.0);
}
vec3 tone(vec3 c) {
    c *= 0.92;
    return clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), 0.0, 1.0);
}
void main() {
    vec4 colour = texture(u_colour, v_uv);
    if (u_occlusion == 1) colour.rgb *= occlusion();
    colour.rgb = pow(tone(colour.rgb), vec3(1.0 / 2.2));
    colour.rgb += (fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - 0.5) / 255.0;
    float own = texture(u_mask, v_uv).r, near = 0.0;
    for (int i = 0; i < 16; i++) {
        float a = float(i) * 0.3926991;
        near = max(near, texture(u_mask, v_uv + vec2(cos(a), sin(a)) * u_line / u_size).r);
    }
    float edge = near * (1.0 - own);
    f_colour = vec4(mix(colour.rgb, u_accent, edge), u_clear == 1 ? max(colour.a, edge) : 1.0);
}"""
LINES = """#version 330 core
uniform mat4 u_view_projection; in vec3 in_position; in vec4 in_colour; out vec4 v_colour; out vec3 v_world;
void main() { v_colour = in_colour; v_world = in_position; gl_Position = u_view_projection * vec4(in_position, 1.0); }"""
LINE_COLOUR = """#version 330 core
uniform vec3 u_centre; uniform float u_fade; in vec4 v_colour; in vec3 v_world;
layout(location = 0) out vec4 f_colour; layout(location = 1) out vec4 f_normal;
void main() {
    float fade = u_fade > 0.0 ? clamp(1.0 - length(v_world.xy - u_centre.xy) / u_fade, 0.0, 1.0) : 1.0;
    f_colour = vec4(v_colour.rgb, v_colour.a * fade); f_normal = vec4(0.5, 0.5, 1.0, 0.0);
}"""


def smooth(vertices, faces, normals, crease=np.radians(38)):
    """Per-corner normals averaged over neighbours that meet within the crease angle."""
    corners = vertices[faces].reshape(-1, 3)
    face = np.repeat(np.arange(len(faces)), 3)
    a, b, c = vertices[faces].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    _, spot = np.unique(np.round(corners, 6), axis=0, return_inverse=True)
    order = np.argsort(spot.ravel(), kind="stable")
    _, first, count = np.unique(spot.ravel()[order], return_index=True, return_counts=True)
    out = normals[face].copy()
    for size in np.unique(count):
        if size == 1 or size > 256:
            continue
        group = order[first[count == size][:, None] + np.arange(size)]
        for part in np.array_split(group, max(1, len(group) * size * size // 2_000_000 + 1)):
            n = normals[face[part]]
            near = np.einsum("gik,gjk->gij", n, n) > np.cos(crease)
            total = np.einsum("gij,gjk->gik", near * area[face[part]][:, None, :], n)
            out[part] = total / np.linalg.norm(total, axis=2, keepdims=True)
    return corners, out


@dataclass
class Mesh:
    buffer: object
    count: int
    arrays: dict
    lo: np.ndarray
    hi: np.ndarray


@dataclass
class Style:
    """What one frame shows, besides the scene itself."""

    mode: str = LIT
    grid: bool = True
    level: float = 0.0  # height of the grid
    selected: frozenset = frozenset()
    hidden: frozenset = frozenset()
    lines: tuple = ()  # (points (n, 2, 3), rgba)
    transparent: bool = False
    background: tuple = (0.021, 0.024, 0.031)
    accent: tuple = (0.84, 0.70, 0.0)  # as displayed, the editor's accent
    sun: tuple = ((-0.38, -0.56, 0.74), (3.2, 3.1, 2.95))  # towards the light, colour
    points: tuple = field(default=())  # (position, colour)
    line_width: float = 2.0


class Renderer:
    def __init__(self, context, decode):
        """`decode(bytes) -> (width, height, rgba bottom row first)` reads PNG and JPEG."""
        self.ctx, self.decode = context, decode
        program = context.program
        self.surface = program(vertex_shader=VERTEX, fragment_shader=SURFACE)
        self.depth = program(vertex_shader=FLAT, fragment_shader=NOTHING)
        self.identity = program(vertex_shader=FLAT, fragment_shader=IDENTITY)
        self.composite = program(vertex_shader=SCREEN, fragment_shader=COMPOSITE)
        self.line = program(vertex_shader=LINES, fragment_shader=LINE_COLOUR)
        self.meshes, self.textures = {}, {}
        self.objects, self.materials = [], {}
        self.asset = None
        self.size = None
        quad = context.buffer(np.array((-1, -1, 3, -1, -1, 3), "f4").tobytes())
        self.quad_buffer = quad
        self.quad = context.vertex_array(self.composite, [(quad, "2f", "in_position")])
        self.shadow_map = context.depth_texture((SHADOW, SHADOW))
        self.shadow_map.compare_func = "<="
        self.shadow_map.repeat_x = self.shadow_map.repeat_y = False
        self.shadow = context.framebuffer(depth_attachment=self.shadow_map)
        self.samples = min(4, context.max_samples)
        self.targets = []

    # ---- Resources ----

    def load(self, asset):
        """Upload what changed since the previous asset. Unused buffers are released."""
        used, images, self.objects, self.materials = {}, {}, [], {}
        for surface in asset.index.surfaces:
            oid = surface.id
            if oid not in asset.buffers:
                self.objects.append((oid, None, None))
                continue
            v, f, n, uv = asset.buffers[oid]
            key = sha256(v).digest() + sha256(f).digest() + sha256(uv).digest()
            if key not in used:
                used[key] = self.meshes.pop(key, None) or self._mesh(v, f, n, uv)
            material = json.loads(surface.material_json)
            for spec in material.get("textures", {}).values():
                data = asset.textures[UUID(spec["image"])]
                image = (sha256(data).digest(), spec is material["textures"].get("base_color"))
                spec["key"] = image
                if image not in images:
                    images[image] = self.textures.pop(image, None) or self._texture(data, image[1])
            self.objects.append((oid, used[key], material))
        for mesh in self.meshes.values():
            self._release(mesh)
        for texture in self.textures.values():
            texture.release()
        self.meshes, self.textures = used, images
        self.asset = asset

    def unload(self):
        """Forget the scene. A closed project may not leave its geometry on screen."""
        for mesh in self.meshes.values():
            self._release(mesh)
        for texture in self.textures.values():
            texture.release()
        self.meshes, self.textures, self.objects, self.materials, self.asset = {}, {}, [], {}, None

    def _mesh(self, v, f, n, uv):
        corners, normals = smooth(np.asarray(v), np.asarray(f), np.asarray(n))
        flat = np.asarray(uv)[np.asarray(f)].reshape(-1, 2) if len(uv) else np.zeros((len(corners), 2))
        data = np.column_stack((corners, normals, flat)).astype("f4")
        buffer = self.ctx.buffer(data.tobytes())
        arrays = {
            "surface": self.ctx.vertex_array(
                self.surface, [(buffer, "3f 3f 2f", "in_position", "in_normal", "in_uv")]
            )
        }
        for name in ("depth", "identity"):
            arrays[name] = self.ctx.vertex_array(
                getattr(self, name), [(buffer, "3f 20x", "in_position")]
            )
        return Mesh(buffer, len(data), arrays, np.min(v, 0), np.max(v, 0))

    @staticmethod
    def _release(mesh):
        for array in mesh.arrays.values():
            array.release()
        mesh.buffer.release()

    def _texture(self, data, colour):
        w, h, pixels = self.decode(bytes(data))
        srgb = {"internal_format": 0x8C43} if colour else {}
        texture = self.ctx.texture((w, h), 4, pixels, **srgb)
        texture.build_mipmaps()
        texture.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        texture.anisotropy = min(8.0, self.ctx.max_anisotropy)
        return texture

    def _resize(self, size):
        if self.size == size:
            return
        for item in self.targets:
            item.release()
        ctx, s = self.ctx, self.samples
        colour = ctx.renderbuffer(size, 4, samples=s, dtype="f2")
        normal = ctx.renderbuffer(size, 4, samples=s)
        depth = ctx.depth_renderbuffer(size, samples=s)
        self.scene = ctx.framebuffer([colour, normal], depth)
        self.colour = ctx.texture(size, 4, dtype="f2")
        self.normals = ctx.texture(size, 4)
        self.depth_map = ctx.depth_texture(size)
        self.depth_map.compare_func = ""
        self.resolved = ctx.framebuffer([self.colour, self.normals], self.depth_map)
        self.mask = ctx.texture(size, 1)
        self.mask.repeat_x = self.mask.repeat_y = False
        self.outline = ctx.framebuffer([self.mask])
        self.ids = ctx.renderbuffer(size, 1, dtype="i4")
        ids_depth = ctx.depth_renderbuffer(size)
        self.picking = ctx.framebuffer([self.ids], ids_depth)
        self.targets = [self.scene, self.resolved, self.outline, self.picking, colour, normal,
                        depth, self.colour, self.normals, self.depth_map, self.mask, self.ids, ids_depth]
        self.size = size

    # ---- Frame ----

    def _visible(self, style):
        for i, (oid, mesh, material) in enumerate(self.objects):
            if mesh is not None and oid not in style.hidden:
                yield i, oid, mesh, material

    def bounds(self, matrices, objects=None, hidden=frozenset()):
        """World box of the named objects, or of everything."""
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for i, (oid, mesh, _) in enumerate(self.objects):
            if mesh is None or oid in hidden or objects is not None and oid not in objects:
                continue
            corners = np.array(np.meshgrid(*zip(mesh.lo, mesh.hi))).reshape(3, -1)
            world = matrices[i][:3, :3] @ corners + matrices[i][:3, 3:]
            lo, hi = np.minimum(lo, world.min(1)), np.maximum(hi, world.max(1))
        return (lo, hi) if np.isfinite(lo).all() else None

    def _light(self, sun, box):
        """Orthographic light volume that covers the scene."""
        lo, hi = box if box else (np.full(3, -1.0), np.full(3, 1.0))
        centre, radius = (lo + hi) / 2, min(60.0, np.linalg.norm(hi - lo) / 2 + 0.1)
        z = np.array(sun) / np.linalg.norm(sun)
        x = np.cross((0, 0, 1), z)
        x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array((1.0, 0, 0))
        out = np.eye(4)
        out[:3, :3] = np.array((x, np.cross(z, x), -z)) / radius
        out[:3, 3] = -out[:3, :3] @ centre
        return out, z

    def render(self, target, size, camera, matrices, style, viewport=None):
        """Draw into `target`. `matrices` follows the asset's object order."""
        ctx = self.ctx
        self._resize(size)
        view, projection = camera.view(), camera.projection(size[0] / size[1])
        vp = (projection @ view).T.astype("f4").tobytes()
        models = [m.T.astype("f4").tobytes() for m in matrices]
        light, sun = self._light(style.sun[0], self.bounds(matrices, hidden=style.hidden))
        light_bytes = light.T.astype("f4").tobytes()
        drawn = list(self._visible(style))

        ctx.enable_only(moderngl.DEPTH_TEST)
        ctx.depth_func = "<="
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.shadow.use()
        self.shadow.clear(depth=1.0)
        if style.mode in (LIT, SOLID):
            self.depth["u_view_projection"].write(light_bytes)
            for i, _, mesh, material in drawn:
                if material.get("alpha_mode") != "blend":
                    self.depth["u_model"].write(models[i])
                    mesh.arrays["depth"].render()

        self.scene.use()
        background = (0, 0, 0, 0) if style.transparent else (*style.background, 1)
        self.scene.clear(*background)
        p = self.surface
        p["u_view_projection"].write(vp)
        p["u_light"].write(light_bytes)
        p["u_eye"], p["u_back"] = tuple(camera.eye), tuple(camera.back)
        p["u_ortho"], p["u_sun"], p["u_sun_colour"] = int(camera.ortho), tuple(sun), style.sun[1]
        p["u_mode"] = {LIT: 0, SOLID: 1, UNLIT: 2, WIRE: 2}[style.mode]
        points = style.points[:4]
        p["u_points"] = len(points)
        pad = ((0.0, 0.0, 0.0),) * (4 - len(points))
        p["u_point_at"] = tuple(tuple(a) for a, _ in points) + pad
        p["u_point_colour"] = tuple(tuple(c) for _, c in points) + pad
        for unit, name in enumerate(("u_base_map", "u_surface_map", "u_emissive_map", "u_shadow")):
            p[name] = unit
        self.shadow_map.use(3)
        ctx.wireframe = style.mode == WIRE
        eye = camera.eye
        solid = [d for d in drawn if d[3].get("alpha_mode") != "blend"]
        clear = [d for d in drawn if d[3].get("alpha_mode") == "blend"]
        clear.sort(key=lambda d: -np.linalg.norm(matrices[d[0]][:3, 3] - eye))
        for i, _, mesh, material in solid + clear:
            self._material(material)
            p["u_model"].write(models[i])
            p["u_normal"].write(np.linalg.inv(matrices[i][:3, :3]).astype("f4").tobytes())
            if material.get("alpha_mode") == "blend":
                ctx.enable(moderngl.BLEND)
            mesh.arrays["surface"].render()
        ctx.wireframe = False
        ctx.enable(moderngl.BLEND)
        self._lines(vp, camera, style)
        ctx.disable(moderngl.BLEND)
        ctx.copy_framebuffer(self.resolved, self.scene)

        ctx.disable(moderngl.DEPTH_TEST)
        self.outline.use()
        self.outline.clear()
        if style.selected:
            self.identity["u_view_projection"].write(vp)
            self._mask(drawn, models, style.selected, vp)

        target.use()
        if viewport:
            ctx.viewport = viewport
        c = self.composite
        for unit, (name, texture) in enumerate((("u_colour", self.colour), ("u_depth", self.depth_map),
                                                ("u_normals", self.normals), ("u_mask", self.mask))):
            texture.use(unit)
            c[name] = unit
        c["u_projection"].write(projection.T.astype("f4").tobytes())
        c["u_inverse"].write(np.linalg.inv(projection).T.astype("f4").tobytes())
        c["u_view"].write(view.T.astype("f4").tobytes())
        c["u_size"], c["u_accent"], c["u_line"] = size, style.accent, style.line_width
        c["u_occlusion"] = int(style.mode in (LIT, SOLID))
        c["u_clear"] = int(style.transparent)
        self.quad.render(moderngl.TRIANGLES)

    def _mask(self, drawn, models, selected, vp):
        if not hasattr(self, "white"):
            self.white = self.ctx.program(
                vertex_shader=FLAT,
                fragment_shader="#version 330 core\nout float f; void main() { f = 1.0; }",
            )
        self.white["u_view_projection"].write(vp)
        for i, oid, mesh, _ in drawn:
            if oid in selected:
                if "white" not in mesh.arrays:
                    mesh.arrays["white"] = self.ctx.vertex_array(
                        self.white, [(mesh.buffer, "3f 20x", "in_position")]
                    )
                self.white["u_model"].write(models[i])
                mesh.arrays["white"].render()

    def _material(self, material):
        p = self.surface
        p["u_base"] = tuple(material.get("base_color", (0.6, 0.62, 0.65, 1.0)))
        p["u_emissive"] = tuple(material.get("emissive", (0.0, 0.0, 0.0)))
        p["u_surface"] = (material.get("metallic", 0.0), material.get("roughness", 0.6))
        p["u_cutoff"] = material.get("alpha_cutoff", 0.5) if material.get("alpha_mode") == "mask" else -1.0
        textures = material.get("textures", {})
        maps = []
        for unit, slot in enumerate(("base_color", "metallic_roughness", "emissive")):
            spec = textures.get(slot)
            maps.append(int(spec is not None))
            if spec is not None:
                texture = self.textures[spec["key"]]
                texture.repeat_x = spec.get("wrap_u", "repeat") != "clamp"
                texture.repeat_y = spec.get("wrap_v", "repeat") != "clamp"
                texture.use(unit)
        p["u_maps"] = tuple(maps)

    def _lines(self, vp, camera, style):
        self.line["u_view_projection"].write(vp)
        self.line["u_centre"] = tuple(camera.target)
        if style.grid:
            step = 10 ** np.floor(np.log10(max(camera.distance, 0.1) / 4))
            half = 40
            origin = np.round(np.array(camera.target)[:2] / step / 10) * step * 10
            t = np.arange(-half, half + 1) * step
            reach = half * step
            z = style.level + 0.0005 * camera.distance
            rows = []
            for axis in (0, 1):
                a, b = np.zeros((len(t), 3)), np.zeros((len(t), 3))
                a[:, axis] = b[:, axis] = t + origin[axis]
                a[:, 1 - axis], b[:, 1 - axis] = origin[1 - axis] - reach, origin[1 - axis] + reach
                a[:, 2] = b[:, 2] = z
                rows.append(np.stack((a, b), 1))
            strong = np.tile(np.arange(-half, half + 1) % 10 == 0, 2)
            segments = np.concatenate(rows)
            colours = np.where(strong[:, None], (0.33, 0.36, 0.42, 0.55), (0.26, 0.29, 0.34, 0.28))
            self._segments(segments, colours, reach)
        if style.lines:
            self.ctx.disable(moderngl.DEPTH_TEST)
            for segments, colour in style.lines:
                self._segments(np.asarray(segments), np.tile(colour, (len(segments), 1)), 0.0)
            self.ctx.enable(moderngl.DEPTH_TEST)

    def _segments(self, segments, colours, fade):
        if not len(segments):
            return
        self.line["u_fade"] = float(fade)
        data = np.column_stack((segments.reshape(-1, 3), np.repeat(colours, 2, 0))).astype("f4")
        buffer = self.ctx.buffer(data.tobytes())
        array = self.ctx.vertex_array(self.line, [(buffer, "3f 4f", "in_position", "in_colour")])
        array.render(moderngl.LINES)
        array.release()
        buffer.release()

    def pick(self, camera, size, matrices, style, x, y, radius=2):
        """The object nearest to a pixel (from the top left), or None."""
        found = self._read(camera, size, matrices, style,
                           (int(x) - radius, size[1] - 1 - int(y) - radius, 2 * radius + 1, 2 * radius + 1))
        if found is None:
            return None
        rows, cols = np.nonzero(found >= 0)
        if not len(rows):
            return None
        best = np.argmin((rows - radius) ** 2 + (cols - radius) ** 2)
        return self.objects[found[rows[best], cols[best]]][0]

    def pick_box(self, camera, size, matrices, style, x0, y0, x1, y1):
        """Every object with a visible pixel in the rectangle."""
        x0, x1 = sorted((int(np.clip(x0, 0, size[0] - 1)), int(np.clip(x1, 0, size[0] - 1))))
        y0, y1 = sorted((int(np.clip(y0, 0, size[1] - 1)), int(np.clip(y1, 0, size[1] - 1))))
        found = self._read(camera, size, matrices, style,
                           (x0, size[1] - 1 - y1, x1 - x0 + 1, y1 - y0 + 1))
        return [self.objects[i][0] for i in np.unique(found) if i >= 0]

    def _read(self, camera, size, matrices, style, area):
        self._resize(size)
        ctx, p = self.ctx, self.identity
        self.picking.use()
        ctx.enable_only(moderngl.DEPTH_TEST)
        self.picking.clear(-1, depth=1.0)
        # Clearing an integer target through the float path is undefined, so draw over it.
        self.picking.depth_mask = True
        p["u_view_projection"].write((camera.projection(size[0] / size[1]) @ camera.view()).T.astype("f4").tobytes())
        for i, _, mesh, _ in self._visible(style):
            p["u_model"].write(matrices[i].T.astype("f4").tobytes())
            p["u_id"] = i + 1
            mesh.arrays["identity"].render()
        x, y, w, h = area
        raw = self.picking.read(viewport=area, components=1, dtype="i4", alignment=1)
        found = np.frombuffer(raw, "i4").reshape(h, w) - 1
        inside = np.ones((h, w), bool)
        inside[:, : max(0, -x)] = False
        inside[: max(0, -y)] = False
        if x + w > size[0]:
            inside[:, size[0] - x :] = False
        if y + h > size[1]:
            inside[size[1] - y :] = False
        return np.where(inside & (found < len(self.objects)), found, -1)

    def image(self, size, camera, matrices, style):
        """RGBA rows from the top, for thumbnails and captures."""
        texture = self.ctx.texture(size, 4)
        frame = self.ctx.framebuffer([texture])
        try:
            self.render(frame, size, camera, matrices, style)
            data = np.frombuffer(frame.read(components=4), np.uint8).reshape(size[1], size[0], 4)
            return data[::-1].copy()
        finally:
            frame.release()
            texture.release()

    def release(self):
        for mesh in self.meshes.values():
            self._release(mesh)
        for item in [*self.textures.values(), *self.targets, self.quad, self.quad_buffer, self.shadow,
                     self.shadow_map]:
            item.release()
        self.meshes, self.textures, self.targets, self.size = {}, {}, [], None
        for program in (self.surface, self.depth, self.identity, self.composite, self.line):
            program.release()
