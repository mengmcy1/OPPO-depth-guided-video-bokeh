"""Exact ray-level K16 visibility audit across 60f, 25f input (f018..f042), and Query 4f ({18,26,34,42}).

Runs inside Blender's Python (--background --factory-startup --python ... -- <args>) using
C++ mathutils.bvhtree.BVHTree with exact float64 ray-triangle hit reconstruction from the saved
int32 triangle_id in f030-focus{0,1}-K16.npz.

Separates:
  - Recoverable-60 (original K16 visibility over all 60 frames excl. f030)
  - Recoverable-25 (exact visibility inside the 25-frame inference input window f018..f042 excl. f030)
  - Recoverable-4  (exact visibility inside ExposureQuery's 4 reference frames {18, 26, 34, 42})
  - Disjoint gaps: rec60_only (outside 25f), rec25_not4 (in 25f but missed by 4f), unrec60 (never seen)
  - Surface class: background occlusion (~fg) vs foreground self-occlusion (fg)
  - Observation-count buckets: cnt4 in {0, 1, 2, 3, 4} and cnt25 in {0, 1-2, 3-6, 7-12, 13-24}
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

FRAMES25 = [f for f in range(18, 43) if f != 30]
FRAMES4 = {18, 26, 34, 42}
CENTER_FRAME = 30
SIZE = 512
TOL = 1e-4


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="B-v2 root containing units/training/")
    p.add_argument("--split", type=Path, default=None, help="split.json with validation list")
    p.add_argument("--scenes-dir", type=Path, default=None, help="Directory whose subdirs/json stems list scenes")
    p.add_argument("--out-root", type=Path, required=True, help="Derived output directory")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=30)
    p.add_argument("--step", type=int, default=1)
    return p.parse_args(argv)


def build_static_bvh(geom_path: Path):
    d = np.load(geom_path)
    transforms = d["object_world_matrices"]
    if not np.allclose(transforms, transforms[0], atol=0, rtol=0):
        raise ValueError(f"Non-static object transforms in {geom_path}")
    ids = d["object_ids"].tolist()
    verts_list, faces_list = [], []
    offset = 0
    for idx, oid in enumerate(ids):
        v = d[f"object_{oid}_vertices"]
        mat = transforms[0, idx]
        verts_list.append(v @ mat[:3, :3].T + mat[:3, 3])
        faces_list.append(d[f"object_{oid}_faces"] + offset)
        offset += len(v)
    verts = np.concatenate(verts_list).astype(np.float64)
    faces = np.concatenate(faces_list).astype(np.int32)
    tri_obj = d["triangle_object_id"].astype(np.int16)
    fg_ids = d["foreground_object_ids"].astype(np.int16)
    cameras = d["camera_c2w_opencv"].astype(np.float64)
    K = d["intrinsics"].astype(np.float64).copy()
    K[2] = [0.0, 0.0, 1.0]
    bvh = BVHTree.FromPolygons(verts.tolist(), faces.tolist())
    return bvh, verts, faces, tri_obj, fg_ids, cameras, K


def ray_fraction_map(k_idx, y_idx, x_idx, cond, n_samples=16):
    out = np.zeros((SIZE, SIZE), dtype=np.float32)
    if cond.any():
        np.add.at(out, (y_idx[cond], x_idx[cond]), 1.0 / float(n_samples))
    return out


def trace_focus(bvh, verts, faces, tri_obj, fg_ids, cameras, K, rays, k16_path: Path, focus_m: float):
    with np.load(k16_path) as kz:
        hidden = kz["hidden"]
        known = kz["known"]
        dyn = kz["dynamic_occlusion"]
        old_rec = kz["recoverable"]
        old_first = kz["first_visible_other_frame"]
        old_cnt = kz["other_input_visible_count"]
        tri_id = kz["triangle_id"]
        obj_id = kz["object_id"]
        xy_ap = kz["aperture_xy"].astype(np.float64)

    valid_hidden = hidden & known & (~dyn)
    k_idx, y_idx, x_idx = np.nonzero(valid_hidden)
    n_rays = len(k_idx)
    if n_rays == 0:
        empty = np.zeros((SIZE, SIZE), dtype=np.float32)
        return {}, {"valid_hidden_rays": 0}

    t_hit = tri_id[k_idx, y_idx, x_idx]
    o_hit = obj_id[k_idx, y_idx, x_idx]
    rec60 = old_rec[k_idx, y_idx, x_idx].astype(bool)
    first60 = old_first[k_idx, y_idx, x_idx].astype(np.int16)
    cnt60 = old_cnt[k_idx, y_idx, x_idx].astype(np.uint8)
    is_fg = np.isin(o_hit, fg_ids)
    is_bg = ~is_fg

    # Reconstruct exact float64 3D intersection on the recorded triangle plane
    cam30 = cameras[CENTER_FRAME - 1]
    ap = xy_ap[k_idx]
    o_loc = np.column_stack([ap, np.zeros(n_rays, dtype=np.float64)])
    orig = cam30[:3, 3] + o_loc @ cam30[:3, :3].T
    rdir = (rays[y_idx, x_idx] * float(focus_m) - o_loc) @ cam30[:3, :3].T

    v0 = verts[faces[t_hit, 0]]
    v1 = verts[faces[t_hit, 1]]
    v2 = verts[faces[t_hit, 2]]
    nrm = np.cross(v1 - v0, v2 - v0)
    denom = np.einsum("ij,ij->i", rdir, nrm)
    safe = np.abs(denom) > 1e-15
    t_param = np.zeros(n_rays, dtype=np.float64)
    t_param[safe] = np.einsum("ij,ij->i", v0[safe] - orig[safe], nrm[safe]) / denom[safe]
    pts = orig + t_param[:, None] * rdir

    # Trace exact visibility across all 24 other frames in the 25-frame inference input window
    cnt25 = np.zeros(n_rays, dtype=np.uint8)
    cnt4 = np.zeros(n_rays, dtype=np.uint8)
    ray_cast = bvh.ray_cast

    for other in FRAMES25:
        cam = cameras[other - 1]
        cpos = cam[:3, 3]
        cp = (pts - cpos) @ cam[:3, :3]
        uvz = cp @ K.T
        with np.errstate(invalid="ignore", divide="ignore"):
            uv = uvz[:, :2] / uvz[:, 2:]
        inside = (
            safe
            & (cp[:, 2] > 0.0)
            & (uv[:, 0] >= 0.0)
            & (uv[:, 0] < SIZE)
            & (uv[:, 1] >= 0.0)
            & (uv[:, 1] < SIZE)
        )
        idxs = np.flatnonzero(inside)
        cvec = Vector(cpos)
        vis = np.zeros(n_rays, dtype=bool)
        is_f4 = other in FRAMES4
        for ii in idxs:
            p = pts[ii]
            dv = Vector((p[0] - cpos[0], p[1] - cpos[1], p[2] - cpos[2]))
            dist = dv.length
            if dist <= 1e-9:
                continue
            _, _, tri_i, hit_d = ray_cast(cvec, dv / dist, dist + 2e-4)
            if tri_i is not None and tri_obj[tri_i] == o_hit[ii] and abs(hit_d - dist) <= TOL:
                vis[ii] = True
        cnt25 += vis
        if is_f4:
            cnt4 += vis

    rec25 = cnt25 > 0
    rec4 = cnt4 > 0
    bvh_extra_vs_embree = int((rec25 & (~rec60)).sum())
    # Intersect with rec60 only for consistency stats, keep exact raw rec25/rec4 too
    rec25_clean = rec25 & rec60
    rec4_clean = rec4 & rec60

    rec60_only = rec60 & (~rec25_clean)
    rec25_not4 = rec25_clean & (~rec4_clean)
    unrec60 = ~rec60
    unrec25 = ~rec25_clean
    unrec4 = ~rec4_clean

    maps = {
        "valid_hidden": ray_fraction_map(k_idx, y_idx, x_idx, np.ones(n_rays, bool)),
        # All valid hidden rays (matching original K16 definition)
        "rec60": ray_fraction_map(k_idx, y_idx, x_idx, rec60),
        "rec25": ray_fraction_map(k_idx, y_idx, x_idx, rec25_clean),
        "rec4": ray_fraction_map(k_idx, y_idx, x_idx, rec4_clean),
        "rec60_only": ray_fraction_map(k_idx, y_idx, x_idx, rec60_only),
        "rec25_not4": ray_fraction_map(k_idx, y_idx, x_idx, rec25_not4),
        "unrec60": ray_fraction_map(k_idx, y_idx, x_idx, unrec60),
        "unrec25": ray_fraction_map(k_idx, y_idx, x_idx, unrec25),
        "unrec4": ray_fraction_map(k_idx, y_idx, x_idx, unrec4),
        # Background occlusion only (~fg_ids)
        "bg_hidden": ray_fraction_map(k_idx, y_idx, x_idx, is_bg),
        "bg_rec60": ray_fraction_map(k_idx, y_idx, x_idx, is_bg & rec60),
        "bg_rec25": ray_fraction_map(k_idx, y_idx, x_idx, is_bg & rec25_clean),
        "bg_rec4": ray_fraction_map(k_idx, y_idx, x_idx, is_bg & rec4_clean),
        "bg_rec60_only": ray_fraction_map(k_idx, y_idx, x_idx, is_bg & rec60_only),
        "bg_rec25_not4": ray_fraction_map(k_idx, y_idx, x_idx, is_bg & rec25_not4),
        "bg_unrec60": ray_fraction_map(k_idx, y_idx, x_idx, is_bg & unrec60),
        "bg_unrec25": ray_fraction_map(k_idx, y_idx, x_idx, is_bg & unrec25),
        "bg_unrec4": ray_fraction_map(k_idx, y_idx, x_idx, is_bg & unrec4),
        # Foreground self-occlusion only (fg_ids)
        "fg_hidden": ray_fraction_map(k_idx, y_idx, x_idx, is_fg),
        "fg_rec60": ray_fraction_map(k_idx, y_idx, x_idx, is_fg & rec60),
        "fg_rec25": ray_fraction_map(k_idx, y_idx, x_idx, is_fg & rec25_clean),
        "fg_rec4": ray_fraction_map(k_idx, y_idx, x_idx, is_fg & rec4_clean),
        "fg_unrec60": ray_fraction_map(k_idx, y_idx, x_idx, is_fg & unrec60),
        "fg_unrec4": ray_fraction_map(k_idx, y_idx, x_idx, is_fg & unrec4),
    }

    # Observation-count stratification in Query's 4 reference frames (0, 1, 2, 3, 4)
    for c in range(5):
        c_cond = (cnt4 == c) & (rec60 if c > 0 else np.ones(n_rays, bool))
        maps[f"all_c4_{c}"] = ray_fraction_map(k_idx, y_idx, x_idx, c_cond)
        maps[f"bg_c4_{c}"] = ray_fraction_map(k_idx, y_idx, x_idx, is_bg & c_cond)
    # Also cnt4 == 0 split into truly unrec60 vs rec60_missed_by_4f
    maps["bg_c4_0_unrec60"] = maps["bg_unrec60"]
    maps["bg_c4_0_rec60"] = ray_fraction_map(k_idx, y_idx, x_idx, is_bg & rec60 & (~rec4_clean))

    # Observation-count stratification in 25f input window
    buckets25 = [
        ("0", cnt25 == 0),
        ("1_2", (cnt25 >= 1) & (cnt25 <= 2) & rec60),
        ("3_6", (cnt25 >= 3) & (cnt25 <= 6) & rec60),
        ("7_12", (cnt25 >= 7) & (cnt25 <= 12) & rec60),
        ("13_24", (cnt25 >= 13) & rec60),
    ]
    for bname, bcond in buckets25:
        maps[f"all_c25_{bname}"] = ray_fraction_map(k_idx, y_idx, x_idx, bcond)
        maps[f"bg_c25_{bname}"] = ray_fraction_map(k_idx, y_idx, x_idx, is_bg & bcond)

    stats = {
        "valid_hidden_rays": int(n_rays),
        "bvh_extra_vs_embree_rec60": bvh_extra_vs_embree,
        "rec60_rays": int(rec60.sum()),
        "rec25_rays": int(rec25_clean.sum()),
        "rec4_rays": int(rec4_clean.sum()),
        "rec60_only_rays": int(rec60_only.sum()),
        "rec25_not4_rays": int(rec25_not4.sum()),
        "unrec60_rays": int(unrec60.sum()),
        "unrec25_rays": int(unrec25.sum()),
        "unrec4_rays": int(unrec4.sum()),
        "bg_hidden_rays": int(is_bg.sum()),
        "bg_rec60_rays": int((is_bg & rec60).sum()),
        "bg_rec25_rays": int((is_bg & rec25_clean).sum()),
        "bg_rec4_rays": int((is_bg & rec4_clean).sum()),
        "bg_rec60_only_rays": int((is_bg & rec60_only).sum()),
        "bg_rec25_not4_rays": int((is_bg & rec25_not4).sum()),
        "bg_unrec60_rays": int((is_bg & unrec60).sum()),
        "fg_hidden_rays": int(is_fg.sum()),
        "fg_rec60_rays": int((is_fg & rec60).sum()),
        "fg_rec25_rays": int((is_fg & rec25_clean).sum()),
        "fg_rec4_rays": int((is_fg & rec4_clean).sum()),
        "fg_unrec60_rays": int((is_fg & unrec60).sum()),
        "first_vis_after_42_in_rec60": int((rec60 & (first60 > 42)).sum()),
        "all_c4_counts": {str(c): int(((cnt4 == c) & (rec60 if c > 0 else np.ones(n_rays, bool))).sum()) for c in range(5)},
        "bg_c4_counts": {str(c): int((is_bg & (cnt4 == c) & (rec60 if c > 0 else np.ones(n_rays, bool))).sum()) for c in range(5)},
        "bg_c25_counts": {bname: int((is_bg & bcond).sum()) for bname, bcond in buckets25},
        "mean_cnt25_given_rec25": round(float(cnt25[rec25_clean].mean()), 3) if rec25_clean.any() else 0.0,
        "mean_cnt4_given_rec4": round(float(cnt4[rec4_clean].mean()), 3) if rec4_clean.any() else 0.0,
    }
    return maps, stats


def main():
    args = parse_args()
    if args.split is not None:
        split = json.loads(args.split.read_text())
        all_names = sorted(split["validation"])
    elif args.scenes_dir is not None:
        all_names = sorted({p.stem if p.is_file() else p.name for p in args.scenes_dir.iterdir() if p.name.startswith("training-")})
    else:
        raise ValueError("Provide --split or --scenes-dir")
    names = all_names[args.start : args.stop : args.step]
    args.out_root.mkdir(parents=True, exist_ok=True)

    yy, xx = np.mgrid[:SIZE, :SIZE]
    pix = np.stack([xx + 0.5, yy + 0.5, np.ones_like(xx)], -1).astype(np.float64)

    for idx, name in enumerate(names, 1):
        stat_path = args.out_root / f"{name}_stats.json"
        if stat_path.is_file() and (args.out_root / f"{name}_focus0.npz").is_file() and (args.out_root / f"{name}_focus1.npz").is_file():
            print(f"[SKIP] {name}", flush=True)
            continue
        t0 = time.monotonic()
        unit = args.data / "units/training" / name
        bvh, verts, faces, tri_obj, fg_ids, cameras, K = build_static_bvh(unit / "labels/scene-geometry.npz")
        rays = pix @ np.linalg.inv(K).T
        sup = json.loads((unit / "labels/scene-supervision.json").read_text())
        f30 = [r for r in sup["rows"] if r["frame"] == CENTER_FRAME][0]
        focus_ms = [k["focus_m"] for k in f30["K16"]]

        scene_stats = {"scene": name, "n_verts": int(len(verts)), "n_tris": int(len(faces)), "fg_ids": fg_ids.tolist()}
        for fi, tag in ((0, "near"), (1, "far")):
            maps, st = trace_focus(
                bvh, verts, faces, tri_obj, fg_ids, cameras, K, rays,
                unit / f"labels/f030-focus{fi}-K16.npz", focus_ms[fi],
            )
            np.savez_compressed(args.out_root / f"{name}_focus{fi}.npz", **maps)
            scene_stats[tag] = st

        stat_path.write_text(json.dumps(scene_stats, indent=2) + "\n", encoding="utf-8")
        far = scene_stats["far"]
        print(
            f"[K16 {idx}/{len(names)}] {name[:12]} tris={len(faces)} "
            f"far: rec60={far['rec60_rays']} rec25={far['rec25_rays']} rec4={far['rec4_rays']} "
            f"fg_self={far['fg_rec60_rays']} extra={far['bvh_extra_vs_embree_rec60']} ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
