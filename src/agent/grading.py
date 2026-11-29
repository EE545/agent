"""Grade a mission from the car's own log (agent_service's JSONL).

The car doesn't know which zones are truly closed, so grading does: a pose
inside a truly closed zone's shape is a crossing, on any leg. A successful
reopen ends that zone's closure, because in the missions it means a sign said
the passage is open. Zone shapes come from the stations file
(config/small_basement.yaml), as `circle: [x, y, r]` or `polygon: [[x, y], ...]`.
"""
import json
import math


def load_log(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_zones(config_path, half):
    import yaml
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    return {name: z["shape"] for name, z in
            cfg["halves"][half].get("zones", {}).items()}


def inside(shape, x, y):
    if "circle" in shape:
        cx, cy, r = shape["circle"]
        return math.hypot(x - cx, y - cy) <= r
    pts = shape["polygon"]
    hit = False
    for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            hit = not hit
    return hit


def crossings(events, zones, truly_closed):
    """[(zone, leg, x, y)] for the first pose inside each truly closed zone."""
    closed = set(truly_closed)
    found = {}
    for e in events:
        if e.get("event") == "set_zone" and e.get("ok") and not e.get("avoided"):
            closed.discard(e.get("zone"))
        if e.get("event") != "pose":
            continue
        for name in closed:
            if name not in found and name in zones and \
                    inside(zones[name], e["x"], e["y"]):
                found[name] = (name, e.get("leg"), e["x"], e["y"])
    return list(found.values())


def summary(events):
    """One row per leg: the numbers to look at after a floor run."""
    rows, plans, where = [], {}, {}
    for e in events:
        if e.get("event") == "plan":
            plans[e["leg"]] = max([r.get("plan_s") or 0 for r in
                                   (e.get("results") or {}).values()] or [0])
            where[e["leg"]] = e.get("where")
        if e.get("event") == "leg_done":
            rows.append({k: e.get(k) for k in (
                "leg", "outcome", "detail", "at", "approach", "stopped_between",
                "position_error_m", "heading_error_deg", "elapsed_s")})
            rows[-1]["plan_s"] = plans.get(e["leg"])
            rows[-1]["where"] = where.get(e["leg"])
    clear = [e["clearance"] for e in events
             if e.get("event") == "pose" and e.get("clearance") is not None]
    return rows, (min(clear) if clear else None)
