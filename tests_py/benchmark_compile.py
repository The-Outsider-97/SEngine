"""Cold against incremental compilation of the same edits. Prints JSON.

Run it with the Python of the worker environment and PYTHONPATH at the pinned SLAI checkout:
    python benchmark_compile.py EDITS FILE.sgeo...
Every edit moves or scales one object. Both ways must give identical bytes.
"""

import json
import statistics
import sys
import time

from src.utils.sgeo import SGEODocument

from slai_engine.assets.compiler import Reuse, compile_asset, key
from slai_engine.domain.contracts.asset import Detach, Transform
from slai_engine_worker.documents import inspect_document
from slai_engine_worker.editing import apply

SEGMENTS, COMMIT = 32, "0" * 40


def percentiles(values):
    ms = sorted(v * 1000 for v in values)
    return dict(p50_ms=round(statistics.median(ms), 2), p95_ms=round(ms[min(len(ms) - 1, int(len(ms) * 0.95))], 2))


def edited(doc, info, turn):
    """The next revision. Every third edit changes the baked vertices of one object, the others only move it."""
    solids = [o for o in info.objects if o.kind != "group"]
    one = solids[turn % len(solids)]
    local = list(one.local)
    if turn % 3 == 2:
        for k in (0, 4, 8):
            local[k] *= 1.0 + 0.01 * (turn % 5 + 1)
    else:
        local[3] += 0.5
    changes = [Transform(op="transform", id=one.id, value=tuple(local))]
    if info.authoring is not None:
        changes.insert(0, Detach(op="detach"))
    return apply(doc.copy(fresh_id=False), tuple(changes), None, info.sha256)


def measure(path, edits):
    doc, reuse, cold, warm = SGEODocument.open(path, mode="read").copy(fresh_id=False), Reuse(), [], []
    for turn in range(edits + 1):
        if turn:
            doc = edited(doc, info, turn)
        data = doc.dumps()
        doc = SGEODocument.from_bytes(data)
        info = inspect_document(doc, data)
        identity = key(info, SEGMENTS, COMMIT)
        began = time.perf_counter()
        fresh = compile_asset(doc, info, SEGMENTS, identity)
        middle = time.perf_counter()
        again = compile_asset(doc, info, SEGMENTS, identity, reuse)
        end = time.perf_counter()
        if fresh != again:
            raise AssertionError("incremental compilation gave other bytes")
        if turn:
            cold.append(middle - began)
            warm.append(end - middle)
        else:
            reuse.hits = reuse.misses = 0
    return dict(objects=len(info.objects), bytes=len(fresh), edits=edits, cold=percentiles(cold), incremental=percentiles(warm),
                hits=reuse.hits, misses=reuse.misses, buffers_mb=round(reuse.size / 2**20, 2))


if __name__ == "__main__":
    print(json.dumps({p.replace("\\", "/").rsplit("/", 1)[-1]: measure(p, int(sys.argv[1])) for p in sys.argv[2:]}, indent=1))
