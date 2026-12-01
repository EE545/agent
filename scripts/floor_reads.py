#!/usr/bin/env python3
"""Read photo sets many times with your READ_PROMPT and score every read.

Usage:
  rosrun agent floor_reads.py --repeats 3                 # the floor set
  rosrun agent floor_reads.py floor lab --repeats 3       # both shipped sets
  rosrun agent floor_reads.py ~/my_photos --prompt try.txt --out reads.json

A set is "floor" or "lab" (photos/floor, photos/lab in this package) or any
folder with a manifest.jsonl (see photos/README.md). Each photo's true sign
text and cone colour come from the manifest: a photo with no card, or only
background text, must read null. The settings match look() on the car: the
loop's temperature (0.3) and a different seed for each repeat.
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.dirname(
    _os.path.abspath(__file__))), "src"))

import argparse
import collections
import json
import os
from concurrent.futures import ThreadPoolExecutor

from agent import cards
from agent import loop

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def folder_of(name):
    return cards.PHOTO_SETS.get(name, os.path.expanduser(name))


def report(entries, reads):
    """Print one line per photo, then the totals. reads: {path: [read, ...]}.
    Returns (wrong texts, text reads, wrong colours, colour reads)."""
    bad_text = n_text = bad_color = n_color = 0
    print("{:44s} {:34s} {:>7s} {:>7s}  reads".format("photo", "true text", "text",
                                                      "colour"))
    for e in entries:
        rs = reads[e["path"]]
        scores = [cards.score(r, e) for r in rs]
        t_ok = sum(t for t, _ in scores)
        c = [ok for _, ok in scores if ok is not None]
        bad_text += len(rs) - t_ok
        n_text += len(rs)
        bad_color += len(c) - sum(c)
        n_color += len(c)
        seen = collections.Counter(
            (cards.norm(r.get("sign_text")), cards.norm(r.get("object_color"))) for r in rs)
        want = e.get("sign_text") or "(none: must read null)"
        if e.get("object_color"):
            want += " + " + e["object_color"]
        print("{:44s} {:34s} {:>7s} {:>7s}  {}".format(
            e["image"][-44:], want[:34], "{}/{}".format(t_ok, len(rs)),
            "{}/{}".format(sum(c), len(c)) if c else "-",
            "; ".join("{}{} x{}".format(t, " + " + col if col else "", k)
                      for (t, col), k in seen.most_common())))
    print("wrong text: {}/{}   wrong colour: {}/{}".format(
        bad_text, n_text, bad_color, n_color))
    return bad_text, n_text, bad_color, n_color


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sets", nargs="*", default=["floor"],
                    help='"floor", "lab", or folders with a manifest.jsonl (default: floor)')
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--prompt", default=None, help="file with a READ_PROMPT to try")
    ap.add_argument("--out", default=None,
                    help="save every read as JSON; a bare file name goes in results/")
    a = ap.parse_args()
    if a.prompt:
        loop.READ_PROMPT = open(a.prompt).read().strip()

    entries = []
    for name in a.sets:
        folder = folder_of(name)
        if not os.path.isfile(os.path.join(folder, "manifest.jsonl")):
            ap.error("{} has no manifest.jsonl (see photos/README.md)".format(folder))
        entries += cards.load_photo_set(folder)
    jobs = [(e["path"], s) for e in entries for s in range(a.repeats)]

    def one(job):
        path, seed = job
        return path, loop.read_photo(path, loop.HttpModel(a.temperature, seed))

    reads = collections.defaultdict(list)
    with ThreadPoolExecutor(a.workers) as ex:
        for path, r in ex.map(one, jobs):
            reads[path].append(r)
    report(entries, reads)
    if a.out:
        out = a.out if os.path.dirname(a.out) else os.path.join(PKG, "results", a.out)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w") as f:
            json.dump({"prompt": loop.READ_PROMPT, "temperature": a.temperature,
                       "sets": a.sets,
                       "reads": {os.path.relpath(p, PKG): rs for p, rs in reads.items()}},
                      f, indent=1)
        print("reads saved to", out)


if __name__ == "__main__":
    main()
