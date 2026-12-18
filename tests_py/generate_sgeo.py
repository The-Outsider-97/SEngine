"""Run under the pinned SLAI worker in a disposable output directory."""

import json
import struct
import sys
import zlib
from pathlib import Path
from zipfile import ZipFile

from src.utils import sgeo
from src.utils.spatial_formats.common.helpers import canonical_json, digest
from src.utils.spatial_formats.container.reader import MIMES

root = Path(sys.argv[1])


def png(red=200):
    def chunk(name, data):
        return (
            struct.pack(">I", len(data))
            + name
            + data
            + struct.pack(">I", zlib.crc32(name + data))
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(bytes([0, red, 30, 30])))
        + chunk(b"IEND", b"")
    )


d = sgeo.new("Reference", unit="mm", metadata={"example:origin": "fixture"})
g = d.add_group("mount", position=(1000, 0, 2000))
mat = d.add_material(
    "oxide", base_color=[0.75, 0.2, 0.1, 1], metallic=0.2, roughness=0.4
)
d.set_texture(mat, "base_color", d.add_image(png()))
box = d.add_box(
    width=100,
    depth=200,
    height=300,
    parent=g,
    material=mat,
    transform=[-2, 0, 0, 250, 0, 1, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, 1],
    name="panel",
)
d.add_mesh([(0, 0, 0), (100, 0, 0), (0, 100, 0)], [[0, 1, 2]], position=(0, 500, 0))
d.instantiate(d.define_box_family("module", width=10, depth=20, height=20))
d.add_brep_box(width=100, depth=100, height=100)
d.add_nurbs_surface(
    [[(0, 0, 0), (0, 100, 0)], [(100, 0, 0), (100, 100, 10)]], degree_u=1, degree_v=1
)
d.add_sphere(100)
d.add_cylinder(20, 50)
d.save(root / "model.sgeo")
reference = {}
for oid in d.query_ids():
    if d.get(oid)["geometry"]:
        reference[oid] = dict(
            mesh=d.tessellate(oid, uvs=True),
            world=d.world_transform(oid),
            material=d.material_of(oid),
        )
(root / "reference.json").write_text(json.dumps(reference))

d = sgeo.new()
i = d.add_box(width=1, depth=2, height=3)


# Frozen-schema archives following SLAI's migration tests. Only fixtures use ZIP.
def archive(name, version, mutate=None):
    body = d.as_dict()
    if version != "0.3.0":
        body.pop("modifiers")
    if version == "0.1.0":
        body.pop("materials")
        body.pop("images")
    manifest = dict(
        d.manifest(), format_version=version, schema="slai.sgeo/" + version[:3]
    )
    if mutate:
        mutate(manifest, body)
    raw = canonical_json(body)
    manifest["parts"] = [dict(path="scene.json", size=len(raw), sha256=digest(raw))]
    with ZipFile(root / (name + ".sgeo"), "w") as z:
        z.writestr("mimetype", MIMES[d.FORMAT_ID])
        z.writestr("manifest.json", canonical_json(manifest))
        z.writestr("scene.json", raw)
        if name == "unsafe":
            z.writestr("../escape", b"x")


for version in ("0.1.0", "0.2.0"):
    archive(version, version)
archive("unsafe", "0.3.0")
archive("unknown", "0.3.0", lambda m, b: m["requires"].append("unknown"))
archive("duplicate", "0.3.0", lambda m, b: b["objects"].append(b["objects"][0]))
archive("missing", "0.3.0", lambda m, b: b["objects"][0].update(parent=d.document_id))
archive(
    "singular", "0.3.0", lambda m, b: b["objects"][0]["transform"].__setitem__(0, 0)
)
archive(
    "degenerate",
    "0.3.0",
    lambda m, b: b["objects"][0].update(
        geometry={
            "kind": "mesh",
            "vertices": [[0, 0, 0], [1, 1, 1], [2, 2, 2]],
            "faces": [[0, 1, 2]],
        }
    ),
)
d = sgeo.new()
i = d.add_box(width=1, depth=2, height=3)
d.set_animation(
    {
        "duration": 1,
        "tracks": [
            {
                "object_id": i,
                "property": "translation",
                "interpolation": "linear",
                "keyframes": [
                    {"time": 0, "value": [0, 0, 0]},
                    {"time": 1, "value": [1, 0, 0]},
                ],
            }
        ],
    }
)
d.save(root / "animated.sgeo")


# Identical document, revision, object and image IDs. Only texture bytes differ.
d = sgeo.new()
material = d.add_material("paint")
d.add_box(width=1, depth=1, height=1, material=material)
for red in (30, 220):
    variant = d.copy(fresh_id=False)
    image = variant.add_image(png(red), image_id="12ccec13-58c2-4406-9fa0-450d65301922")
    variant.set_texture(material, "base_color", image)
    variant.save(root / f"paint{red}.sgeo")
