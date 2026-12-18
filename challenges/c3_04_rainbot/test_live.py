"""Offline test of live.py: no robot, no portal, answers typed by this program.     python test_live.py

The last part sends real photos through the filter (the network that never saw the colour) and needs the organisers' repository and results/false_alarms.json."""
import json
import os
import tempfile

import numpy as np
from PIL import Image

import live

COLOUR = np.array([84.0, 165.0, 9.0])


def person(*answers):
    """Types the answers one after the other; asking for more than was prepared is an error (it would be a question without end)."""
    left = list(answers)

    def ask(text):
        assert left, "asked too often: " + text
        return left.pop(0)
    ask.left = left
    return ask


def alarms(*spoiled):
    """A reader whose filter raises the alarm or not, photo by photo."""
    left = list(spoiled)
    return lambda file, well: (COLOUR, left.pop(0))


quiet = lambda *a: None

ask = person("a.jpg C5", "b.jpg C5", "no")                              # the false alarm that never ends
assert (live.reading(ask, alarms(True, True), quiet) == COLOUR).all() and not ask.left
assert live.reading(person("a.jpg C5", "b.jpg C5", "perhaps", "yes"), alarms(True, True), quiet) == "bad"
assert (live.reading(person("a.jpg C5", "b.jpg C5"), alarms(True, False), quiet) == COLOUR).all()      # a hand that went away
assert live.reading(person("a.jpg C5", "stop"), alarms(True), quiet) == "stop"
assert (live.reading(person("", "84 165", "84 165 9"), None, quiet) == COLOUR).all()                  # typing errors
assert (live.reading(person("nan 165 9", "84 1650 9", "84 165 9"), None, quiet) == COLOUR).all()        # not a colour
assert live.reading(person("bad"), None, quiet) == "bad"
assert live.reading(person("a.jpg C5", "b.jpg C6", "c.jpg C6", "yes"), alarms(True, True, True), quiet) == "bad"      # two photos of one well, not of two
outside = live.photo_reader({"wells": {"A1": [900, 900]}, "radius": {"A1": 20}}, lambda image, info: (image, []))     # a photo smaller than the grid
Image.new("RGB", (100, 100)).save(small := os.path.join(tempfile.mkdtemp(), "small.png"))
assert live.reading(person(f"{small} A1", f"{small} Z9", "none.jpg A1", small, "stop"), outside, quiet) == "stop"
print("one well: at most", live.PHOTOS, "flagged photos, then the person decides: ok")

st, filled = live.run(np.array([90.0, 170.0, 11.0]), person(*["bad"] * 24), say=quiet)
assert filled == 24 and not st["i"]
st, filled = live.run(np.array([90.0, 170.0, 11.0]), person(*["bad", "200 40 30"] * 12), say=quiet)
assert filled == 24 and len(st["i"]) == 12
answers, said = ["200 40 30", "bad", "90 100 60", "70 160 40", "120 90 20", "60 150 30", "stop"], ([], [])
for s in said:
    live.run(np.array([90.0, 170.0, 11.0]), person(*answers), say=s.append)
assert said[0] == said[1]                                               # a run started again proposes the same recipes
said = []
st, filled = live.run(np.array([90.0, 170.0, 11.0]), person(*["bad"] * 23, "90 170 11"), say=said.append)
assert filled == 24 and any("No well is left" in s for s in said)
print("whole run: stops after 24 filled wells, spoiled ones counted; started again, it repeats itself: ok")

from common import DATA, HERE, PHOTOS, scoring  # noqa: E402
import false_alarms  # noqa: E402
always = json.load(open(os.path.join(HERE, "results", "false_alarms.json")))["trials_new_well_flagged_in_every_photo"]
for name in always:
    shots, well = [p for p in PHOTOS if p["id"] == name], name.split("-")[-1]
    false_alarms.F.PAR = false_alarms.NETS[name.split("/")[0].split("_")[1]]
    read = live.photo_reader(scoring.info_for(shots[0], false_alarms.INDEX["plastic_rgb"]), false_alarms.F.correct)
    said = []
    rgb = live.reading(person(*[f"{os.path.join(DATA, p['file'])} {well}" for p in shots[:live.PHOTOS]], "no"), read, said.append)
    print(name, "real photos:", "; ".join(said), "-> used", np.round(rgb))
