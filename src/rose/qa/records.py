from __future__ import annotations

import json
import math

from . import spatial_query as _spatial_query


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    with path.open("x") as file:
        json.dump(obj, file, allow_nan=False, indent=1)


def index(rows):
    result = {}
    for q in rows:
        if q["id"] in result:
            raise ValueError("Duplicate question")
        result[q["id"]] = q
    return result


def lines(path):
    return map(json.loads, path.read_bytes().splitlines())


def group(path, panel, expected=None):
    result = {}
    grids = {}
    for row in lines(path):
        clip = row["clip"]
        signature = tuple(
            row[x] for x in ("sha256", "tokens", "grid", "frames", "sampled")
        )
        if (
            clip in grids
            or row["frames"] < 1
            or len(row["grid"]) != 3
            or (row["grid"][0] != (row["frames"] + 1) // 2)
            or (min(row["grid"]) < 1)
            or (math.prod(row["grid"]) != 4 * row["tokens"])
            or (row["frames"] != min(32, row["sampled"]))
            or (expected is not None and expected[clip] != signature)
        ):
            raise ValueError("Stale or truncated video prefix")
        grids[clip] = signature
        for k, v in row["outputs"].items():
            if (
                k in result
                or panel[k]["clip"] != clip
                or panel[k]["sha256"] != row["sha256"]
            ):
                raise ValueError("Mismatched question")
            result[k] = v
    return (result, grids)


def static_rows(panel, archive):
    if len(archive) != len(panel):
        raise ValueError("Static coverage mismatch")
    result = {}
    for q, r in zip(panel, archive, strict=True):
        _spatial_query.check(q)
        if any(q[field] != r[field] for field in ("clip", "split", "question")):
            raise ValueError("Static questions changed")
        result[q["id"]] = r["answer"]
    return result
