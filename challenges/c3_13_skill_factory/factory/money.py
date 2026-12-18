"""The spending ledger. A call is written down at its worst-case cost BEFORE it is sent and corrected after the answer; a call that never got
its correction (crash, broken connection) stays at the worst case. The ledger is one file for all runs, so the totals survive a restart."""
import json
import os
import time

class Limit(Exception):
    pass


class Ledger:
    def __init__(self, path, limit_total, limits):
        self.path, self.limit_total, self.limits = path, limit_total, limits
        self.rows = [json.loads(v) for v in open(path)] if os.path.exists(path) else []

    def _add(self, row):
        row["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.rows.append(row)

    def spent(self, skill=None, run=None):
        last = {}
        for r in self.rows:
            if (skill is None or r["skill"] == skill) and (run is None or r["run"] == run):
                last[r["id"]] = r["usd"]                # the correction replaces the worst case
        return sum(last.values())

    def reserve(self, skill, run, worst):
        for name, now, limit in (("this skill", self.spent(skill), self.limits[skill]), ("all runs", self.spent(), self.limit_total)):
            if now + worst > limit:
                raise Limit("money limit for %s: spent %.2f + worst case of the next call %.2f > %.2f dollars" % (name, now, worst, limit))
        i = len({r["id"] for r in self.rows}) + 1
        self._add(dict(id=i, kind="worst case", skill=skill, run=run, usd=round(worst, 6)))
        return i

    def settle(self, i, skill, run, usd, **more):
        self._add(dict(id=i, kind="real", skill=skill, run=run, usd=round(usd, 6), **more))
