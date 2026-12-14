"""Real-video evaluation set: "A Multi-View Raw Video Dataset of Seven Fitness Exercises with
Good/Bad Form Labels" (Mendeley Data, DOI 10.17632/kgbb3yn47p.3, CC BY 4.0; 26 subjects; front,
side and diagonal phone video; one good/bad label per clip).

    python -m onset.datasets.fitness7 ~/Downloads/"Dataset Subject-wise.zip" --out data/fitness7

Videos are read straight out of the zip one at a time (no full extraction: the zip is ~3 GB) and
only landmarks are kept. Only the exercises the app coaches are processed: squat, push-up and
shoulder press. Labels come from the folder/file names; anything that can't be parsed is listed
and skipped, never guessed.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

from onset.export import export_landmarks

VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".m4v")


@dataclass(frozen=True)
class ClipLabel:
    subject: str
    exercise: str  # onset exercise id
    quality: str  # good | bad
    view: str  # front | side | diagonal


def parse_label(path: str) -> ClipLabel | None:
    low = path.lower().replace("\\", "/")
    words = re.sub(r"[^a-z0-9]+", " ", low)
    if "squat" in words:
        exercise = "squat"
    elif "push" in words:
        exercise = "pushup"
    elif "shoulder" in words and "press" in words:
        exercise = "press"
    else:
        return None  # an exercise the app doesn't coach (curl, row, side bend, triceps)
    q = re.findall(r"\b(good|bad|correct|incorrect|wrong|proper|improper)\b", words)
    qs = {"good" if w in ("good", "correct", "proper") else "bad" for w in q}
    if len(qs) != 1:
        return None
    v = re.findall(r"\b(front|side|diagonal|diag|angle|oblique)\b", words)
    vs = {"front" if w == "front" else "side" if w == "side" else "diagonal" for w in v}
    if len(vs) != 1:
        return None
    m = re.search(r"\b(?:subject|sub|participant|person|s|p)\s*0*(\d{1,3})\b", words)
    if not m:
        return None
    return ClipLabel(f"S{int(m.group(1)):02d}", exercise, qs.pop(), vs.pop())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("zip", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/fitness7"))
    ap.add_argument("--limit", type=int, default=0, help="process at most N clips (smoke test)")
    ap.add_argument("--list", action="store_true", help="only parse labels and print a summary")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(a.zip) as z:
        vids = [i for i in z.infolist()
                if i.filename.lower().endswith(VIDEO_EXT) and not i.is_dir()]
        parsed = [(i, parse_label(i.filename)) for i in vids]
        keep = [(i, lab) for i, lab in parsed if lab]
        skipped = [i.filename for i, lab in parsed if lab is None]
        relevant_skips = [f for f in skipped if re.search(r"squat|push|shoulder", f, re.I)]
        print(f"{len(vids)} videos in zip; {len(keep)} labelled clips of squat/push-up/press; "
              f"{len(relevant_skips)} relevant clips with unparseable labels")
        for f in relevant_skips[:15]:
            print("  could not parse:", f)
        counts: dict[tuple[str, str, str], int] = {}
        for _, lab in keep:
            k = (lab.exercise, lab.quality, lab.view)
            counts[k] = counts.get(k, 0) + 1
        for k in sorted(counts):
            print("  ", *k, counts[k])
        print("  subjects:", len({lab.subject for _, lab in keep}))
        if a.list:
            return

        done = 0
        with tempfile.TemporaryDirectory() as tmp:
            for info, lab in keep:
                if a.limit and done >= a.limit:
                    break
                stem = re.sub(r"[^A-Za-z0-9]+", "_", Path(info.filename).stem)[:60]
                out = a.out / f"{lab.subject}_{lab.exercise}_{lab.quality}_{lab.view}_{stem}.json"
                if out.exists():
                    done += 1
                    continue
                vid = Path(tmp) / f"clip{Path(info.filename).suffix.lower()}"
                with z.open(info) as src, vid.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                data = export_landmarks(vid)
                data.update(subject=lab.subject, exercise=lab.exercise, quality=lab.quality,
                            view=lab.view, source=info.filename, labels={})
                out.write_text(json.dumps(data, separators=(",", ":")))
                vid.unlink()
                done += 1
                print(f"[{done}/{len(keep)}] {out.name}  frames={len(data['frames'])}", flush=True)


if __name__ == "__main__":
    main()
