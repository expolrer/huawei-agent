"""Isolated upright simulation comparison, never used to generate commands."""
import hashlib
import json
from math import hypot, isfinite
from pathlib import Path

BASELINES = {
    "ColaZeroCan": ("65e8252c1b4bdcc1f4a0cf844456386a320eebf3ff261ebededec56bb6f86b45", .3790717423),
    "WheatBeerCan": ("cc363a0a908b2a5906a4afc61636d2dde69340e31796f653eb83f2a4188c1e56", .5088561773),
}


def reference(path, case, *, edge_probe=False):
    from audit_can_support import upright_reference
    raw = Path(path).read_bytes()
    digest, mass = BASELINES[case]
    if edge_probe:
        if case!="WheatBeerCan":
            raise ValueError("unsupported shelf edge fixture")
        digest="fa6bfb70b256f666de72c46cfd6fae0bdd18f3cf67c9d2745463305800b3793e"
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("wrong standing reference")
    data = json.loads(raw)
    if data["case"] != case or abs(data["mass"]-mass)>1e-7:
        raise ValueError("standing case mismatch")
    return dict(upright_reference(data), sha256=digest, mass=mass)


def check_deck_points(row):
    """Shelf actor names alone cannot distinguish vertical support from edge contacts."""
    for name,v,*geometry in row["points"]:
        if name!="deck":
            continue
        if not geometry or not abs(geometry[0])<=.0004 or not v[2]>=.98*hypot(*v):
            raise ValueError("ambiguous shelf support direction or separation")


def loads(row):
    groups = {}
    for name, v, *_ in row["points"]:
        j = hypot(*v)
        if len(v)!=3 or not isfinite(j):
            raise ValueError("invalid impulse")
        total, peak = groups.get(name,(0.,0.))
        groups[name] = (total+j,max(peak,j))
    return groups


class Comparison:
    def __init__(self, baseline, history, report):
        if len(history)!=5 or any(r["phase"]!="lower" for r in history):
            raise ValueError("missing settled history")
        self.ref = baseline
        self.report = report
        report.update(reference=baseline, diagnostic_only=True, samples=0,
                      legacy_pad_ticks=0, legacy_deck_ticks=0)
        self.deck = []
        for row in history:
            self.check_identity(row)
            self.previous = loads(row)
            check_deck_points(row)
            total, peak = self.previous.get("deck",(0.,0.))
            if not 0<peak<=.015:
                raise ValueError("not already supported")
            self.deck.append((total,peak))
        self.low = self.previous.copy()

    def check_identity(self,row):
        if not (row["hz"]==100 and abs(row["mass"]-self.ref["mass"])<1e-6 and
                abs(row["gravity"]+9.81)<1e-5):
            raise ValueError("support comparison scene mismatch")

    def inspect(self,row):
        self.check_identity(row)
        data = loads(row)
        total, peak = data.get("deck",(0.,0.))
        event = dict(deck_total_ns=total,deck_peak_ns=peak,legacy_deck=peak>.015,pads={})
        row["comparison"] = event
        self.report["samples"] += 1
        self.report["legacy_deck_ticks"] += int(peak>.015)
        if not peak>1e-5:
            raise ValueError("lost deck support")
        check_deck_points(row)
        # Credit only load sustained in all five preceding ticks; do not credit a fresh impact.
        floor = min(x[0] for x in self.deck)
        credit = min(self.ref["peak_point_ns"],self.ref["peak_fraction"]*floor)
        event["credit_ns"] = credit
        if not (peak-credit<=.015 and peak-self.deck[-1][1]<=.015 and
                total<=self.ref["static_ns"]+.015 and total-floor<=.015 and
                (peak<=.015 or abs(row["velocity"][2])<=.003)):
            raise ValueError("excess deck impact or speed")
        over = False
        for key in ("l_gripper_finger_link","r_gripper_finger_link"):
            if key not in data:
                continue
            if key not in self.previous or key not in self.low:
                raise ValueError("pad recontact")
            value, point = data[key]
            old, minimum = self.low[key]
            legacy = point>minimum+.004
            over |= legacy
            event["pads"][key] = dict(total_ns=value,peak_ns=point,legacy=legacy)
            if not (value<=old+.004 and value*row["hz"]<=50 and point<=self.previous[key][1]+.004):
                raise ValueError("pad total or transient rose")
            self.low[key] = (min(value,old),min(point,minimum))
        self.report["legacy_pad_ticks"] += int(over)
        self.previous = data
        self.deck = self.deck[1:]+[(total,peak)]
        event["accepted"] = True
        return event
