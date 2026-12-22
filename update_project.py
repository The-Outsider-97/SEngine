"""Gives an existing Fluff Creature project flapping wings in its tasks. Earlier policies and rounds stay.

python update_project.py --project DIR --slai-root DIR --worker-python FILE --key-file FILE
"""

import argparse
import hashlib
from pathlib import Path

from build_project import Documents, Environments, Project, Animate, hover, load_settings, make_worker, put, tasks

SCENE = "Fluff Creature.sgeo"


def main():
    out = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag in ("project", "slai-root", "worker-python", "key-file"):
        out.add_argument("--" + flag, type=Path, required=True)
    args = out.parse_args()
    root = args.project.absolute()
    project = Project(root)
    try:
        rows = {d.name: d for d in Environments(root).list()[0]}
        old = [rows[n] for n in ("Fly to the target", "Take off, wave and wink")]
        handle = max((a for a in project.manifest.artifacts if a.reference.artifact_id == old[0].document),
                     key=lambda a: a.reference.revision)
        documents = Documents(make_worker(project, load_settings(project=root), args.slai_root, args.worker_python,
                                          None, args.key_file, edit_documents=True))
        try:
            info = documents.inspect(handle)
            ids = {o.name: o.id for o in info.objects if o.kind == "group"}
            if all(c.name != "Hover" for c in info.rig.clips):
                rig = info.rig.model_copy(update={"clips": (*info.rig.clips, hover(ids))})
                before = handle.reference.sha256
                handle = documents.edit(handle, [Animate(op="animate", value=rig)], approved=True)
                if hashlib.sha256((root / SCENE).read_bytes()).hexdigest() == before:  # else it has unsaved edits
                    documents.save(handle, SCENE, expected=before, approved=True)
            asset = documents.compile(handle)[0]
        finally:
            documents.close()
        made = [(new.model_copy(update={"id": was.id}), letters) for was, (new, letters) in zip(old, tasks(asset, ids))]
        put(root, project, asset, made)
    finally:
        project.close()


if __name__ == "__main__":
    main()
