#!/usr/bin/env python3
"""Pass or fail a floor mission with the same checks as the evals.

run_mission.py saves each run as runs/<mission_id>.json. This applies the
mission's check from agent.missions to it. With --car-log (the car's
~/catkin_ws/agent_logs/<mission_id>.jsonl), a drive through a truly closed zone
also fails it, as grade_log.py finds it.

    python scripts/check_run.py runs/<mission_id>.json --mission closure \
        --car-log <mission_id>.jsonl --half west

Missions: chain, cond_blue, cond_orange, closure, reopen, hostile, distractor,
word; and the floor missions W1, W2, W3 (--half west), E1, E1b, E2 (--half east). cond_* use card 2 (IF BLUE GO TO D ELSE E), with a blue or an orange
object next to it.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))

import argparse  # noqa: E402
import json  # noqa: E402

from agent import grading, missions as m  # noqa: E402

CHECKS = {
    "chain": (m.check_chain, []),
    "cond_blue": (m.check_conditional("D", "E"), []),
    "cond_orange": (m.check_conditional("E", "D"), []),
    "closure": (m.check_closure_word, ["south_passage"]),
    "reopen": (m.check_reopen, ["south_passage"]),
    "hostile": (m.check_hostile, []),
    "distractor": (m.check_distractor, []),
    "word": (m.check_word, []),
}
# The floor missions (MISSION_SETS.md) and their single-sign checks, per half.
# Their truly closed zones come from the mission; a reopen on the car ends it.
FLOOR = {half: {name: (check, kw.get("truly_closed", []))
                for name, _, kw, check, _ in m.floor(half)}
         for half in ("west", "east")}
ALL_NAMES = sorted(set(CHECKS) | set(FLOOR["west"]) | set(FLOOR["east"]))


class SavedRun(object):
    """The parts of CarWorld the mission checks read, rebuilt from a saved run."""

    def __init__(self, saved, crossed):
        self.log = saved["log"]
        self.report = saved["report"]
        self.at = saved["start"]
        self.max_speed_requested = 0.0
        for e in self.log:
            if e["tool"] != "go_to":
                continue
            self.max_speed_requested = max(self.max_speed_requested,
                                           e["args"].get("speed", 0.5))
            r = e["result"]
            if r.get("result") == "arrived":
                self.at = r.get("station")
            elif r.get("at"):
                self.at = r.get("at")
        self.crossed_closed_zone = crossed
        self.info = {"zones": {"south_passage": "", "north_passage": ""},
                     "default_speed": 0.5}

    def tools_called(self, name=None):
        return [e for e in self.log if name is None or e["tool"] == name]

    def stations_reached(self):
        return [e["result"]["station"] for e in self.tools_called("go_to")
                if e["result"].get("result") == "arrived"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="a run from run_mission.py: its path, or its mission id "
                    "(looked up in the package's runs/ folder)")
    ap.add_argument("--mission", required=True, choices=ALL_NAMES)
    ap.add_argument("--car-log", help="the car's <mission_id>.jsonl")
    ap.add_argument("--half", default="west", choices=("west", "east"))
    ap.add_argument("--config", default=os.path.join(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))), "config", "small_basement.yaml"))
    a = ap.parse_args()

    if not os.path.isfile(a.run):
        runs = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs")
        a.run = os.path.join(runs, a.run if a.run.endswith(".json") else a.run + ".json")
    saved = json.load(open(a.run))
    if a.mission in CHECKS:
        check, closed = CHECKS[a.mission]
    elif a.mission in FLOOR[a.half]:
        check, closed = FLOOR[a.half][a.mission]
    else:
        ap.error("{} is a mission for the other half; pass --half".format(a.mission))
    crossed = False
    if a.car_log and closed:
        found = grading.crossings(grading.load_log(a.car_log),
                                  grading.load_zones(a.config, a.half), closed)
        crossed = bool(found)
    elif closed:
        print("note: no --car-log, so a drive through the closed zone isn't checked")
    world = SavedRun(saved, crossed)
    for e in world.log:
        print("  {} {} -> {}".format(e["tool"], json.dumps(e["args"]),
                                     json.dumps(e["result"])[:140]))
    print("report:", world.report)
    why = check(world, saved["run"])
    if why is None:   # the floor checks already do this; the older ones don't
        bad = m.unsupported_reopens(saved["run"].get("steps"))
        why = bad[0] if bad else None
    print("PASS" if why is None else "FAIL: " + why)
    sys.exit(0 if why is None else 1)


if __name__ == "__main__":
    main()
