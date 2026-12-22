"""Local, opt-in run log. Writes one JSON line per run ONLY if the events folder already exists.

The folder is $SKILL_EVENTS_DIR, else ~/.local/state/skill-events. Nothing creates it, nothing leaves
this machine, and a line holds only the operation, whether it worked, how long it took and counts:
never a prompt, a file name, a path or any content.

    LOG = Run("music-skill")
    LOG.start("proxy"); LOG.count(seconds=12)
    ...the line is written when the process exits
"""
import atexit
import datetime
import json
import os
import re
import sys
import time


class Run:
    def __init__(self, skill):
        self.skill, self.op, self.counts, self.error, self.ok, self.done = skill, None, {}, None, True, False

    def start(self, op):
        self.op, self.t0 = op, time.time()
        hook = sys.excepthook

        def crashed(kind, value, tb):
            self.fail(kind.__name__)
            hook(kind, value, tb)
        sys.excepthook = crashed
        atexit.register(self.write)

    def count(self, **numbers):
        """Numbers only: anything else is dropped, so content can't end up in the log by accident."""
        self.counts.update({k: v for k, v in numbers.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})

    def fail(self, error):
        self.ok, self.error = False, re.sub(r"[^A-Za-z0-9_-]", "", str(error))[:40]

    def write(self):
        if self.done or not self.op:
            return
        self.done = True
        try:
            folder = os.environ.get("SKILL_EVENTS_DIR") or os.path.expanduser("~/.local/state/skill-events")
            if not os.path.isdir(folder):
                return
            at = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            line = {**self.counts, "at": at, "skill": self.skill, "op": self.op, "ok": self.ok,
                    "ms": round((time.time() - self.t0) * 1000)}
            if self.error:
                line["error"] = self.error
            with open(os.path.join(folder, self.skill + ".jsonl"), "a") as f:
                f.write(json.dumps(line) + "\n")
        except Exception:
            pass  # the log must never break the tool it watches
