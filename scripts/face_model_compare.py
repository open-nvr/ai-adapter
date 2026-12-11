# Copyright (c) 2026 OpenNVR
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Compare the SFace adapter's models (YuNet + SFace) with InsightFace's
buffalo_l on the same pictures, the way a classroom camera uses them.

It needs things the adapters do not: the insightface package, the
buffalo_l pack and the LFW pictures (through scikit-learn). Run it in a
throwaway environment:

    uv run --no-project --python 3.11 \
        --with insightface --with onnxruntime --with scikit-learn \
        --with fastapi --with httpx --with python-multipart --with pillow \
        --with opencv-python-headless==4.10.0.84 --with "numpy<2" \
        python scripts/face_model_compare.py --sface-models <folder> \
        --lfw-dir <folder> --buffalo-dir <folder> --out report.json

buffalo_l is for non-commercial research; measuring it is that. LFW is a
research set of public figures, mostly adults photographed from the
front, so the result is a comparison of the two models, not a promise
for any one room.

What is measured, for each model, through its whole pipeline (find the
face, align it, make the template):

1. Verification on LFW's 6,000 standard pairs at full size: accuracy at
   the best threshold, and the share of true pairs accepted when 1 in
   1,000 false pairs is.
2. A room of 100 enrolled people. Each is enrolled from full-size
   photos. Their other photos, and photos of people who are not
   enrolled, are then shown with the face shrunk to 112, 64, 48, 32, 24
   and 16 pixels wide (the back rows), placed on a 1280 by 720 frame.
   Reported per size: faces found, people named correctly, people named
   wrongly, strangers named as somebody; at the adapter's own default
   threshold.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FACE_FRACTION = 0.44          # width of the face in an LFW picture (250 px), measured below per model
SIZES = (112, 64, 48, 32, 24, 16)
FRAME = (720, 1280)


# ── The two pipelines, one interface: picture (BGR) -> list of (bbox, score, template) ──


class SFace:
    name, threshold = "yunet-sface", 0.43

    def __init__(self, folder: str) -> None:
        from adapters.sface import engine
        yunet, sface = engine.ensure_models(folder, "", "")
        self.engine = engine.SFaceEngine.load(yunet, sface)

    def faces(self, image: np.ndarray, *, close_up: bool = False) -> list[tuple[list[int], float, np.ndarray]]:
        jpeg = cv2.imencode(".png", image)[1].tobytes()
        return [(f["bbox"], f["confidence"], np.asarray(f["embedding"], np.float32))
                for f in self.engine.run(jpeg) if "embedding" in f and f["confidence"] >= 0.6]


class Buffalo:
    name, threshold = "buffalo_l", 0.5

    def __init__(self, det_size: int, root: str) -> None:
        from insightface.app import FaceAnalysis
        self.app = FaceAnalysis(name="buffalo_l", root=root, allowed_modules=["detection", "recognition"],
                                providers=["CPUExecutionProvider"])
        self.app.prepare(ctx_id=-1, det_size=(det_size, det_size))
        self.name = f"buffalo_l@{det_size}"
        # A full-size portrait is read at the pack's own 640: stretched to
        # 1280 the face is larger than the detector finds.
        self.close_up = self.app
        if det_size != 640:
            self.close_up = FaceAnalysis(name="buffalo_l", root=root, allowed_modules=["detection", "recognition"],
                                         providers=["CPUExecutionProvider"])
            self.close_up.prepare(ctx_id=-1, det_size=(640, 640))

    def faces(self, image: np.ndarray, *, close_up: bool = False) -> list[tuple[list[int], float, np.ndarray]]:
        app = self.close_up if close_up else self.app
        return [([int(v) for v in f.bbox], float(f.det_score), np.asarray(f.normed_embedding, np.float32))
                for f in app.get(image) if f.det_score >= 0.5]


def centre_face(found, shape):
    """The face nearest the middle of the picture (LFW pictures are
    centred on their subject; others may stand behind)."""
    if not found:
        return None
    cy, cx = shape[0] / 2, shape[1] / 2
    return min(found, key=lambda f: ((f[0][0] + f[0][2]) / 2 - cx) ** 2 + ((f[0][1] + f[0][3]) / 2 - cy) ** 2)


# ── Data ────────────────────────────────────────────────────────────


def load_lfw(data_home: str):
    from sklearn.datasets import fetch_lfw_pairs, fetch_lfw_people
    people = fetch_lfw_people(data_home=data_home, color=True, resize=1.0, funneled=True, min_faces_per_person=1,
                              slice_=(slice(0, 250), slice(0, 250)))
    pairs = fetch_lfw_pairs(data_home=data_home, subset="10_folds", color=True, resize=1.0, funneled=True,
                            slice_=(slice(0, 250), slice(0, 250)))

    def bgr(a):
        a = np.asarray(a)
        if a.max() <= 1.0:
            a = a * 255.0
        return cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_RGB2BGR)

    return people, pairs, bgr


def on_frame(picture: np.ndarray, face_px: int, face_fraction: float) -> np.ndarray:
    """The picture shrunk so its face is ``face_px`` wide, on a grey
    1280 by 720 frame, as a camera would see a person further away."""
    scale = face_px / (picture.shape[1] * face_fraction)
    small = cv2.resize(picture, None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    frame = np.full((*FRAME, 3), 128, np.uint8)
    h, w = small.shape[:2]
    y, x = (FRAME[0] - h) // 2, (FRAME[1] - w) // 2
    frame[y:y + h, x:x + w] = small
    return frame


# ── Measurements ────────────────────────────────────────────────────


def verification(model, pairs, bgr, limit: int | None) -> dict:
    n = len(pairs.pairs) if limit is None else min(limit, len(pairs.pairs))
    # A limited run takes a random sample: the list is ordered in blocks
    # of same-person and different-person pairs.
    order = np.random.default_rng(0).permutation(len(pairs.pairs))[:n] if limit else range(n)
    scores, labels, missed = [], [], 0
    for i in order:
        a = centre_face(model.faces(bgr(pairs.pairs[i][0]), close_up=True), (250, 250))
        b = centre_face(model.faces(bgr(pairs.pairs[i][1]), close_up=True), (250, 250))
        if a is None or b is None:
            missed += 1
            scores.append(-1.0)           # a face not found cannot be verified: counted as a miss
        else:
            scores.append(float(a[2] @ b[2]))
        labels.append(int(pairs.target[i]))
    scores, labels = np.asarray(scores), np.asarray(labels)
    best_acc, best_t = max(((np.mean((scores >= t) == labels), t) for t in np.arange(0.0, 0.9, 0.005)))
    false = np.sort(scores[labels == 0])[::-1]
    t_far = float(false[max(0, int(len(false) * 0.001) - 1)]) + 1e-6
    return {"pairs": n, "face_not_found_pairs": missed,
            "accuracy_at_best_threshold": round(float(best_acc), 4), "best_threshold": round(float(best_t), 3),
            "accuracy_at_default_threshold": round(float(np.mean((scores >= model.threshold) == labels)), 4),
            "true_accept_at_far_0.1pct": round(float(np.mean(scores[labels == 1] >= t_far)), 4),
            "threshold_at_far_0.1pct": round(t_far, 3)}


def room(model, people, bgr, *, enrolled: int, enrol_photos: int, probes_each: int, strangers: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    by_person: dict[int, list[int]] = {}
    for idx, target in enumerate(people.target):
        by_person.setdefault(int(target), []).append(idx)
    rich = [p for p, idxs in by_person.items() if len(idxs) >= enrol_photos + probes_each]
    chosen = [int(p) for p in rng.choice(rich, size=enrolled, replace=False)]
    others = [p for p in by_person if p not in set(chosen)]
    stranger_idx = [by_person[int(p)][0] for p in rng.choice(others, size=strangers, replace=False)]

    # Enrol from full-size pictures; measure how wide this model's box is on them.
    gallery, owner, widths, not_enrolled = [], [], [], 0
    probes: list[tuple[int, int]] = []
    for person in chosen:
        idxs = [int(i) for i in rng.permutation(by_person[person])]
        got = 0
        for i in idxs[:enrol_photos]:
            face = centre_face(model.faces(bgr(people.images[i]), close_up=True), (250, 250))
            if face is not None:
                gallery.append(face[2]); owner.append(person); got += 1
                widths.append(face[0][2] - face[0][0])
        not_enrolled += got == 0
        probes += [(person, i) for i in idxs[enrol_photos:enrol_photos + probes_each]]
    gallery_m, owner_a = np.asarray(gallery), np.asarray(owner)
    fraction = float(np.median(widths)) / 250.0

    def name(template):
        sims = gallery_m @ template
        best = int(np.argmax(sims))
        return (int(owner_a[best]), float(sims[best]))

    out = {"enrolled_people": enrolled, "people_with_no_usable_enrolment_photo": int(not_enrolled),
           "probe_photos": len(probes), "stranger_photos": len(stranger_idx),
           "median_box_width_px_at_full_size": round(fraction * 250, 1), "by_face_width": {}}
    for size in SIZES:
        found = right = wrong = unnamed = 0
        elapsed = 0.0
        own: list[tuple[float, bool]] = []      # each found probe: its best score, and whether that was the right person
        stranger_scores: list[float] = []
        for person, i in probes:
            frame = on_frame(bgr(people.images[i]), size, FACE_FRACTION)
            t0 = time.perf_counter()
            face = centre_face(model.faces(frame), FRAME)
            elapsed += time.perf_counter() - t0
            if face is None:
                continue
            found += 1
            who, sim = name(face[2])
            own.append((sim, who == person))
            if sim < model.threshold:
                unnamed += 1
            elif who == person:
                right += 1
            else:
                wrong += 1
        s_found = s_named = 0
        for i in stranger_idx:
            face = centre_face(model.faces(on_frame(bgr(people.images[i]), size, FACE_FRACTION)), FRAME)
            if face is not None:
                s_found += 1
                stranger_scores.append(name(face[2])[1])
                s_named += stranger_scores[-1] >= model.threshold
        n = len(probes)
        out["by_face_width"][str(size)] = {
            "found_pct": round(100 * found / n, 1), "named_correctly_pct": round(100 * right / n, 1),
            "named_wrongly_pct": round(100 * wrong / n, 1), "found_but_not_named_pct": round(100 * unnamed / n, 1),
            "strangers_found": s_found, "strangers_named_as_somebody_pct": round(100 * s_named / max(1, len(stranger_idx)), 1),
            "ms_per_frame": round(1000 * elapsed / n, 1),
            **strict(own, stranger_scores, n),
            "scores_own": [[round(a, 3), bool(b)] for a, b in own],
            "scores_strangers": [round(a, 3) for a in stranger_scores]}
        print(f"  {model.name} {size:>3} px: found {found}/{n}, right {right}, wrong {wrong}, "
              f"strangers named {s_named}/{len(stranger_idx)}", flush=True)
    return out


def strict(own, stranger_scores, n: int) -> dict:
    """The same room at the lowest threshold that names at most 1 stranger
    in 100: what a register can use."""
    if not stranger_scores:
        return {}
    ranked = sorted(stranger_scores, reverse=True)
    allowed = int(len(ranked) * 0.01)
    t = ranked[allowed] + 1e-6 if allowed < len(ranked) else 0.0
    return {"strict_threshold": round(t, 3),
            "strict_named_correctly_pct": round(100 * sum(1 for sim, ok in own if ok and sim >= t) / n, 1),
            "strict_named_wrongly_pct": round(100 * sum(1 for sim, ok in own if not ok and sim >= t) / n, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sface-models", required=True, help="folder with the two OpenCV Zoo model files")
    ap.add_argument("--out", default="face_model_compare.json")
    ap.add_argument("--pairs", type=int, default=None, help="limit the verification pairs (default: all 6,000; 0 skips them)")
    ap.add_argument("--enrolled", type=int, default=100)
    ap.add_argument("--enrol-photos", type=int, default=3)
    ap.add_argument("--probes-each", type=int, default=3)
    ap.add_argument("--strangers", type=int, default=300)
    ap.add_argument("--buffalo-det-sizes", default="640,1280", help="buffalo_l detector sizes to run")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--skip-sface", action="store_true", help="run only the buffalo_l sizes")
    ap.add_argument("--lfw-dir", required=True, help="folder the LFW pictures are kept in (downloaded on first use)")
    ap.add_argument("--buffalo-dir", required=True, help="folder the buffalo_l pack is kept in (downloaded on first use)")
    args = ap.parse_args()

    people, pairs, bgr = load_lfw(args.lfw_dir)
    print(f"LFW: {len(people.images)} pictures of {len(people.target_names)} people; {len(pairs.pairs)} pairs", flush=True)
    models = ([] if args.skip_sface else [SFace(args.sface_models)]) + [Buffalo(int(d), args.buffalo_dir) for d in args.buffalo_det_sizes.split(",") if d]
    report = {"dataset": "LFW (funneled), scikit-learn", "frame": list(FRAME), "models": {}}
    for model in models:
        print(model.name, flush=True)
        report["models"][model.name] = {
            "default_threshold": model.threshold,
            "verification": verification(model, pairs, bgr, args.pairs) if args.pairs != 0 else None,
            "room": room(model, people, bgr, enrolled=args.enrolled, enrol_photos=args.enrol_photos,
                         probes_each=args.probes_each, strangers=args.strangers, seed=args.seed)}
        print(json.dumps(report["models"][model.name]["verification"]), flush=True)
        print({k: (v["strict_threshold"], v["strict_named_correctly_pct"], v["strict_named_wrongly_pct"])
               for k, v in report["models"][model.name]["room"]["by_face_width"].items()}, flush=True)
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
    print("written", args.out)


if __name__ == "__main__":
    main()
