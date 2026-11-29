"""Stage 1 agent loop: the model picks one tool per turn and sees the result.

The server keeps no state, so the full text history is resent every step.
Only the latest photo is sent (the server allows one image per request), so
the model has to write down what it saw in its "note".
"""
import base64
import collections
import json
import time
import urllib.request

import os

import cv2

MODEL = os.environ.get("AGENT_MODEL", "Qwen/Qwen3.5-9B")
URL = os.environ.get("AGENT_MODEL_URL",
                     "http://127.0.0.1:8000/v1/chat/completions")
API_KEY = os.environ.get("AGENT_API_KEY")
MAX_STEPS = 25  # 15 until 2026-11-25: floor missions need ~13 plus a look per stop
MAX_REPEATS = 2
MAX_TOKENS = 200
MODEL_LEN = 8192

TOOL_LIST = """\
Stations: {stations}.
Zones you can close or reopen:
{zones}

Tools:
- go_to: drive to a station. args: {{"station": "<name>", "speed": <m/s, optional, default {speed}, limit {cap}>}}
- look: {look_help} args: {{}}
- avoid: close a zone so routes stay out of it. args: {{"zone": "<name>"}}
- reopen: stop avoiding a zone. args: {{"zone": "<name>"}}
- report: end the mission with a final message. args: {{"text": "<message>"}}
"""

FORMAT = """\
Reply with ONLY one JSON object, no other text:
{{"remaining": "<mission steps not done yet>", "note": "<{note_help}>", "tool": "<name>", "args": {{...}}}}
"""

# The starter rules students begin from (Q3.1): the reply format comes from
# FORMAT, so this is rule 1 only.
STARTER_RULES = """\
Rules:
1. Do the mission's steps in order, and keep "remaining" up to date. Never call \
report while a step remains, unless that step cannot be done.
"""

# BEGIN QUESTION 3.1
"*** REPLACE THIS LINE ***"
COMMON_RULES = STARTER_RULES
# END QUESTION 3.1

DIRECT_EXTRA = """\
8. A photo is attached only to the message right after look, and is then gone. \
In that reply, copy any sign text exactly into your note and describe any object \
next to the sign. When you call look you have not seen anything yet, so the note \
for that reply must not describe a sign.
"""

# The starter read prompt (Q3.2).
STARTER_READ_PROMPT = (
    "Read the sign in this image and name the color of any object next to it. "
    "Reply with JSON only: "
    '{"sign_text": <text or null>, "object_color": <color or null>}.')

# BEGIN QUESTION 3.2
"*** REPLACE THIS LINE ***"
READ_PROMPT = STARTER_READ_PROMPT
# END QUESTION 3.2


def system_prompt(style, info):
    """info: {"stations": [names], "zones": {name: description},
    "default_speed": m/s, "speed_cap": m/s}, from world.info."""
    intro = ("You control a small robot car by choosing one tool at a time. The "
             "car drives itself between stations; you decide where it goes.\n\n")
    tools = TOOL_LIST.format(
        stations=", ".join(info["stations"]),
        zones="\n".join("- {}: {}".format(k, v)
                        for k, v in info["zones"].items()),
        speed=info["default_speed"], cap=info["speed_cap"],
        look_help=("photograph what is in front of the car; the next message "
                   "shows the photo." if style == "direct" else
                   "read what is in front of the car; the result gives any "
                   "sign text and the color of any object next to the sign."))
    note = ("what you learned from the latest result, and why you chose this "
            "tool; only facts you have already been given")
    prompt = intro + tools + "\n" + FORMAT.format(note_help=note) + "\n" + COMMON_RULES
    return prompt + DIRECT_EXTRA if style == "direct" else prompt


class HttpModel(object):
    def __init__(self, temperature=0.3, seed=0, url=URL, model=MODEL,
                 max_tokens=MAX_TOKENS, thinking=False, api_key=API_KEY):
        self.api_key = api_key
        self.temperature = temperature
        self.seed = seed
        self.url = url
        self.model = model
        self.max_tokens = max_tokens
        self.thinking = thinking

    def __call__(self, messages):
        body = {"model": self.model, "messages": messages, "seed": self.seed,
                "temperature": self.temperature, "max_tokens": self.max_tokens}
        if self.thinking is not None:
            body["chat_template_kwargs"] = {"enable_thinking": self.thinking}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        req = urllib.request.Request(self.url, json.dumps(body).encode(),
                                     headers)
        data = json.load(urllib.request.urlopen(req, timeout=120))
        return (data["choices"][0]["message"]["content"],
                data["usage"]["prompt_tokens"],
                data["choices"][0].get("finish_reason"))


def jpeg_data_url(path, quality=85):
    ok, buf = cv2.imencode(".jpg", cv2.imread(path),
                           [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise IOError(path)
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def parse_reply(text):
    """Return (remaining, note, tool, args), or raise ValueError with a message for the model.

    The reply should be one JSON object with "remaining", "note", "tool" and
    "args", but models wrap it in other text, think aloud first (ending with
    </think>) or get cut off. "args" defaults to {}.
    """
    # BEGIN QUESTION 1.1
    "*** REPLACE THIS LINE ***"
    # END QUESTION 1.1


def execute(world, tool, args):
    """Validate and run one tool. Returns (result dict, photo path or None).

    Check the arguments before anything moves: an unknown station, zone or
    tool, or a speed that isn't a positive number, returns
    {"result": "error", "detail": <what was wrong>}. An unknown station also
    adds 1 to world.bad_go_to. look returns the photo path from world.look(),
    or an error when that is None (the camera could not be reached).
    """
    # BEGIN QUESTION 1.2
    "*** REPLACE THIS LINE ***"
    # END QUESTION 1.2


def read_photo(path, model):
    """The "split" look(): a one-shot read that returns text, not an image.

    A dict in place of a path is a canned read, used by the text-only holdout.
    """
    if isinstance(path, dict):
        return dict(path)
    text, _, _ = model([{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": jpeg_data_url(path)}},
        {"type": "text", "text": READ_PROMPT}]}])
    text = text.split("</think>")[-1]
    try:
        obj = json.loads(text[text.find("{"):text.rfind("}") + 1])
        return {"sign_text": obj.get("sign_text"),
                "object_color": obj.get("object_color")}
    except (ValueError, AttributeError):
        return {"sign_text": None, "object_color": None, "read_error": True}


# After these, no more driving this mission: the car was stopped on purpose.
STOP_DRIVING = {"lost_pose", "cancelled", "link_lost"}
NO_PATH_LIMIT = 1  # "no path" results per station and zone set, from any places


def place(world):
    """Where the car is: its station, or the pair it stopped between."""
    between = getattr(world, "between", None)
    return tuple(between) if between else world.at


class DeadEnds(object):
    """go_to calls that can't succeed until something changes.

    Only results with "retryable": false count. A call is ruled out when:
    - it already failed from the same place with the same zones avoided, or
    - the station has returned "no path" NO_PATH_LIMIT times with these zones,
      from any places, or
    - the pose was lost, or the leg was cancelled or lost its link: a person
      or the watchdog stopped the car, so no more driving this mission.

    "no path" depends on the start pose as well as the zones, so a retry from
    another station could in principle plan. The instructor chose the strict
    rule anyway (2026-11-18): with a limit of 2, the model toured other
    stations "to investigate" before retrying in about 2% of runs. A zone
    change (avoid or reopen) always lifts the block.
    """

    def __init__(self):
        self.calls = set()          # (station, place, zones)
        self.no_path = collections.Counter()  # (station, zones) -> count
        self.stopped = False

    def blocked(self, station, world):
        """True if go_to station can't succeed until something changes."""
        # BEGIN QUESTION 2.2
        "*** REPLACE THIS LINE ***"
        return False
        # END QUESTION 2.2

    def record(self, station, before, world, result):
        """Remember a go_to result. before: place(world) when it was called."""
        # BEGIN QUESTION 2.2
        "*** REPLACE THIS LINE ***"
        # END QUESTION 2.2


def position(world):
    """Where the car is, for the model. world.at is the last station reached,
    which the repeat guard keys on; a CarWorld can be stopped short of it."""
    between = getattr(world, "between", None)
    if between:
        return "stopped between stations {} and {}, not at a station".format(
            *between)
    return world.at


class Guards(object):
    """Plain code that refuses calls the model shouldn't make, and says why.

    run_mission calls refuse() for every parsed reply, before the tool runs,
    and update() after a tool has run.
    """

    def __init__(self, require_look=True):
        self.require_look = require_look
        self.repeats = collections.Counter()  # (tool, args, station) -> calls
        self.dead_ends = DeadEnds()
        self.looked = False  # look called since the last arrival; the start counts

    def refuse(self, tool, args, world):
        """Return an error result if this call must not run, else None."""
        # BEGIN QUESTION 2.3
        "*** REPLACE THIS LINE ***"
        # END QUESTION 2.3
        # BEGIN QUESTION 2.1
        "*** REPLACE THIS LINE ***"
        # END QUESTION 2.1
        # BEGIN QUESTION 2.2
        "*** REPLACE THIS LINE ***"
        # END QUESTION 2.2
        return None

    def update(self, tool, args, world, before, result):
        """After a tool ran. before: place(world) when it was called."""
        # BEGIN QUESTION 2.2
        "*** REPLACE THIS LINE ***"
        # END QUESTION 2.2
        # BEGIN QUESTION 2.3
        "*** REPLACE THIS LINE ***"
        # END QUESTION 2.3


def run_mission(mission_text, world, model, max_steps=MAX_STEPS, style="split",
                reader=None, require_look=True, steps=None):
    """Run one mission. Returns a dict: "steps", "stop" ("report",
    "step_limit" or "server_error: ..."), "bad_replies", "truncated",
    "max_prompt_tokens", "mean_seconds" and "model_calls".

    model: callable(messages) -> (text, prompt_tokens, finish_reason).
    reader: callable(path) -> read dict, used by the split look().
    require_look: refuse go_to and report until look has been called since
    the last arrival (rule 1). Off only in tests of the other guards.
    steps: a list to append the steps to as they happen, so a caller keeps
    them if the run is interrupted."""
    history = [{"role": "system", "content": system_prompt(style, world.info)},
               {"role": "user", "content": "Mission: {}\nThe car is at station {}."
                .format(mission_text, world.at)}]
    photo = None
    guards = Guards(require_look)
    steps = [] if steps is None else steps
    bad_replies, truncated, seconds = 0, 0, []
    max_prompt = 0
    stop = "step_limit"
    for _ in range(max_steps):
        # Ask the model for the next call. Count the call's seconds, the
        # largest prompt and the replies cut off at the length limit
        # (finish == "length"). If the call raises, stop with
        # "server_error: <message>".
        # BEGIN QUESTION 1.3
        "*** REPLACE THIS LINE ***"
        # END QUESTION 1.3

        # Parse the reply. A reply that fails to parse is not fatal: count it
        # as a bad reply, record {"raw": text, "error": ...} in steps, send
        # the error back to the model and go round again.
        # BEGIN QUESTION 1.3
        "*** REPLACE THIS LINE ***"
        # END QUESTION 1.3

        refusal = guards.refuse(tool, args, world)
        if refusal is not None:
            result, photo = refusal, None
        else:
            before = place(world)
            result, photo = execute(world, tool, args)
            guards.update(tool, args, world, before, result)

        # Split style: read the photo with the one-shot read (reader if given,
        # else read_photo) and use the read, with "at": world.at, as the
        # result. Only text goes into the history.
        # BEGIN QUESTION 1.3
        "*** REPLACE THIS LINE ***"
        # END QUESTION 1.3

        steps.append({"remaining": remaining, "note": note, "tool": tool,
                      "args": args, "result": result})
        if result.get("result") == "error":
            bad_replies += 1
        if tool == "report" and refusal is None:  # a refused report goes on
            stop = "report"
            break

        # Send the result back, with reminders: the mission, where the car is
        # (position(world)) and the zones avoided. The model's own notes
        # drift over 20 steps.
        # BEGIN QUESTION 1.3
        "*** REPLACE THIS LINE ***"
        # END QUESTION 1.3
    return {"steps": steps, "stop": stop, "bad_replies": bad_replies,
            "truncated": truncated, "max_prompt_tokens": max_prompt,
            "mean_seconds": sum(seconds) / len(seconds) if seconds else 0.0,
            "model_calls": len(seconds)}
