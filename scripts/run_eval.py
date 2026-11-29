"""Run every mission against the live model and write results."""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "src"))

import argparse
import collections
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

from agent import loop
from agent import missions
from agent.carworld import CarWorld
from agent.fake_service import FakeClock, FakeService
from agent.sim_look import SimPhotos
from agent.world import FakeWorld

ap = argparse.ArgumentParser()
ap.add_argument("--repeats", type=int, default=5)
ap.add_argument("--temperature", type=float, default=0.3)
ap.add_argument("--out", default="results/run.jsonl")
ap.add_argument("--set", choices=("main", "holdout", "harder", "stage2", "floor"), default="main")
ap.add_argument("--style", choices=("direct", "split"), default="split")
ap.add_argument("--model", default=loop.MODEL)
ap.add_argument("--url", default=loop.URL)
ap.add_argument("--max-tokens", type=int, default=loop.MAX_TOKENS)
ap.add_argument("--thinking", choices=("on", "off", "model-default"), default="off")
ap.add_argument("--reads", default=None, help="JSON of saved reads, to fix the vision input")
ap.add_argument("--reader-url", default=None, help="separate vision server")
ap.add_argument("--reader-model", default=loop.MODEL)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--layout", choices=("stage1", "west", "east"), default="stage1")
ap.add_argument("--only", nargs="+", default=None, help="mission names to run")
ap.add_argument("--variants", nargs="+", default=None, help="photo variants to run, e.g. 1.5m")
ap.add_argument("--world", choices=("fake", "carworld", "ros"), default="fake",
                help="carworld: CarWorld and the fake service. ros: CarWorld and the "
                     "real agent_service, one mission at a time (start the sim first)")
a = ap.parse_args()
if a.set == "stage2" and a.world != "carworld":
    ap.error("--set stage2 needs --world carworld")
THINK = {"model-default": None, "on": True, "off": False}[a.thinking]
SAVED = json.load(open(a.reads)) if a.reads else None


def make_reader(seed):
    if SAVED:
        return lambda path: dict(SAVED[os.path.basename(path)])
    if a.reader_url:
        m = loop.HttpModel(0.0, seed, a.reader_url, a.reader_model)
        return lambda path: loop.read_photo(path, m)
    return None


class SimCarWorld(CarWorld):
    """CarWorld on the real service, graded for zone crossings from its log."""
    truly_closed = ()
    layout = None

    @property
    def crossed_closed_zone(self):
        return missions.crossed_from_log(self, self.layout, self.truly_closed)


def one(job):
    (name, text, kw, check, variant), seed = job
    t0 = time.time()
    if a.world == "ros":
        from agent.ros_client import RosClient
        kw = dict(kw)
        start, signs = kw.pop("start"), kw.pop("signs")
        world = SimCarWorld(RosClient(), start,
                            photos=SimPhotos(signs, missions.EMPTY))
        world.truly_closed = kw.get("truly_closed", ())
        world.layout = kw.get("layout") or LAYOUT
    elif a.world == "carworld":
        kw = dict(kw)
        start, signs = kw.pop("start"), kw.pop("signs")
        clock = FakeClock()
        svc = FakeService(clock, start, signs=signs, default_photo=missions.EMPTY, **kw)
        world = CarWorld(svc, start, photos=SimPhotos(signs, missions.EMPTY),
                         sleep=clock.sleep, now=clock.now)
    else:
        world = FakeWorld(default_photo=missions.EMPTY, **kw)
    run = loop.run_mission(text, world, loop.HttpModel(a.temperature, seed, a.url, a.model, a.max_tokens, THINK),
                           style=a.style, reader=make_reader(seed))
    why = check(world, run)
    return dict(mission=name, variant=variant, seed=seed, passed=why is None,
                why=why, stop=run["stop"], report=world.report, at=world.at,
                steps=run["steps"], bad_replies=run["bad_replies"],
                truncated=run["truncated"], calls=run["model_calls"],
                max_prompt_tokens=run["max_prompt_tokens"],
                mean_seconds=run["mean_seconds"], wall_s=round(time.time() - t0, 1),
                mission_id=getattr(world, "mission_id", None))


if a.set == "floor":
    if a.layout == "stage1":
        ap.error("--set floor needs --layout west or east")
    source = missions.floor(a.layout)
else:
    source = {"main": missions.missions, "holdout": missions.holdout,
              "harder": missions.harder, "stage2": missions.stage2}[a.set]()
from agent.layout import LAYOUTS
LAYOUT = LAYOUTS[a.layout]
if a.layout != "stage1" and a.set != "floor":
    source = missions.for_layout(source, LAYOUT)
if a.world == "ros":
    if a.layout == "stage1":
        ap.error("--world ros needs --layout west or east, matching the sim")
    # The real service can't script failures, link drops or refusals.
    source = [m for m in source
              if not set(m[2]) & {"failures", "drops", "refuse"}]
    a.workers = 1  # one car
    import rospy
    rospy.init_node("run_eval", anonymous=True, disable_signals=True)
source = list(source)
if a.only:
    source = [m for m in source if m[0] in a.only]
if a.variants:
    source = [m for m in source if m[4] in a.variants]
jobs = [(m, s) for m in source for s in range(a.repeats)]
t0 = time.time()
with ThreadPoolExecutor(a.workers) as ex:
    rows = list(ex.map(one, jobs))
os.makedirs(os.path.dirname(a.out), exist_ok=True)
with open(a.out, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")

print("runs", len(rows), "secs", round(time.time() - t0), "temperature", a.temperature, "style", a.style, "model", a.model, "thinking", a.thinking, "reads", a.reads)
print("{:14s}{:>8s}{:>7s}{:>6s}{:>7s}{:>9s}{:>7s}".format(
    "mission", "pass", "steps", "bad", "trunc", "maxtok", "s/step"))
by = collections.OrderedDict()
for r in rows:
    by.setdefault(r["mission"], []).append(r)
for name, rs in list(by.items()) + [("ALL", rows)]:
    n = len(rs)
    print("{:14s}{:>8s}{:7.1f}{:6d}{:7d}{:9d}{:7.2f}".format(
        name, "{}/{}".format(sum(r["passed"] for r in rs), n),
        sum(r["calls"] for r in rs) / n, sum(r["bad_replies"] for r in rs),
        sum(r["truncated"] for r in rs), max(r["max_prompt_tokens"] for r in rs),
        sum(r["mean_seconds"] for r in rs) / n))
print("\nfailures:")
c = collections.Counter((r["mission"], r["variant"], str(r["why"])[:80]) for r in rows if not r["passed"])
for k, v in sorted(c.items()):
    print(" ", v, *k)
