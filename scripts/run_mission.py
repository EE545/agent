#!/usr/bin/env python3
"""Run one mission on the real car (or the sim), printing each step live.

The car's ROS stack and agent_service must be running, ROS_MASTER_URI must
point at the car, and the model must be reachable (AGENT_MODEL_URL and
AGENT_API_KEY, which a login shell on the course laptops sets).
When car.launch plans remotely (the default), plan_server.launch must be
running on this laptop too, with the same half:

    roslaunch agent plan_server.launch half:=west

Before starting, this checks that the model answers and that plan_server is
up, and stops with a message if not. --allow-car-planning skips the
plan_server check, for when slow planning on the car is intended.

    python scripts/run_mission.py --start A "Look for a sign here before you \
leave. Then go to station C, look at the sign there, and report the word on it."

look() captures a frame from the car's camera by default. --sim-photos uses
recorded photos instead (for the sim, which has no camera). Ctrl-C cancels
the current leg on the car. Each run is saved as JSON in --out-dir, also
when it is stopped with Ctrl-C or SIGTERM: then it has the steps so far and
stop "cancelled".
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))

import argparse  # noqa: E402
import json  # noqa: E402
import signal  # noqa: E402
import time  # noqa: E402

from agent import loop  # noqa: E402


def preflight(allow_car_planning):
    """Return a list of problems that would spoil the mission, before any driving."""
    import urllib.request
    import rospy
    problems = []
    models_url = loop.URL.rsplit("/chat/completions", 1)[0] + "/models"
    headers = {"Authorization": "Bearer " + loop.API_KEY} if loop.API_KEY else {}
    try:
        urllib.request.urlopen(urllib.request.Request(models_url, headers=headers),
                               timeout=10).read()
    except Exception as err:  # noqa: BLE001 - any failure means no model
        hint = "" if loop.API_KEY else " AGENT_API_KEY isn't set: open a new login shell."
        problems.append("the model doesn't answer at {} ({}).{}".format(
            models_url, err, hint))
    remote = rospy.get_param("/car/agent_service/remote_planner", None)
    if remote is None:
        problems.append("agent_service isn't running on the car "
                        "(no /car/agent_service parameters): start car.launch.")
    elif remote and not allow_car_planning:
        try:
            rospy.wait_for_service(remote, timeout=3)
        except rospy.ROSException:
            problems.append(
                "plan_server isn't running ({} not found), so the car would plan "
                "on its own CPU, at 75-90 s a leg. On this laptop run: roslaunch "
                "agent plan_server.launch half:=<same half as car.launch>. Or pass "
                "--allow-car-planning.".format(remote))
    return problems


class Printing(object):
    """Wraps the model so each decision and result prints as it happens."""

    def __init__(self, model):
        self.model = model
        self.calls = 0

    def __call__(self, messages):
        last = messages[-1]["content"]
        if isinstance(last, str) and last.startswith("Result:"):
            print("   " + last.splitlines()[0][:200], flush=True)
        t = time.time()
        text, tokens, finish = self.model(messages)
        self.calls += 1
        print("{:2d} [{:.1f}s] {}".format(self.calls, time.time() - t,
                                         text.strip()[:300]), flush=True)
        return text, tokens, finish


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mission")
    ap.add_argument("--start", required=True, help="start station; the car "
                    "sets its pose from it, so put the car there first")
    ap.add_argument("--sim-photos", action="store_true",
                    help="use recorded photos instead of the camera")
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))), "runs"),
        help="where the run is saved (default: the package's runs/ folder)")
    ap.add_argument("--max-steps", type=int, default=loop.MAX_STEPS)
    ap.add_argument("--allow-car-planning", action="store_true",
                    help="run even if plan_server isn't up on the laptop")
    a = ap.parse_args()

    import rospy
    from agent.carworld import CarWorld
    from agent.ros_client import RosClient
    rospy.init_node("run_mission", anonymous=True, disable_signals=True)
    problems = preflight(a.allow_car_planning)
    if problems:
        for p in problems:
            print("not starting:", p)
        sys.exit(1)
    photos = None
    if a.sim_photos:
        from agent import missions
        from agent.sim_look import SimPhotos
        photos = SimPhotos({}, missions.EMPTY)
    world = CarWorld(RosClient(), a.start, photos=photos,
                     photo_dir=os.path.join(a.out_dir, "captures"))
    print("mission", world.mission_id, "| stations", world.info["stations"],
          "| zones", list(world.info["zones"]), flush=True)
    def on_term(signum, frame):  # SIGTERM takes the Ctrl-C path
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)
    t0 = time.time()
    steps = []
    try:
        run = loop.run_mission(a.mission, world, Printing(loop.HttpModel()),
                               max_steps=a.max_steps, steps=steps)
    except KeyboardInterrupt:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)  # let the save finish
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        print("\ninterrupted: the leg was cancelled on the car")
        run = {"stop": "cancelled", "steps": steps}
    print("\nstop:", run["stop"], "| report:", world.report,
          "| {:.0f} s".format(time.time() - t0))
    if not os.path.isdir(a.out_dir):
        os.makedirs(a.out_dir)
    path = os.path.join(a.out_dir, world.mission_id + ".json")
    with open(path, "w") as f:
        json.dump({"mission": a.mission, "start": a.start, "run": run,
                   "log": world.log, "legs": world.legs,
                   "report": world.report}, f, indent=1, default=str)
    print("saved", path)


if __name__ == "__main__":
    main()
