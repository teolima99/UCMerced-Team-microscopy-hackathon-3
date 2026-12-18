"""Plan a live run: proposes the next recipe, takes the reading, repeats. Nothing is sent to the robot; a person types and approves.

    python live.py 90 170 11                       target colour (R G B); answer each proposal with the reading, e.g. 84 165 9
    python live.py 90 170 11 --photo GRID.json     answer with "photo.jpg B6" instead: the photo goes through our filter first
GRID.json holds {"wells": {"A1": [x, y], ...}, "radius": {"A1": r, ...}, "plastic": [226, 222, 216]}, the dictionary every filter receives.

The filter calls a clean well "spoiled" too easily when the colour is new to it (false_alarms.py). It may therefore ask for one more photo, not for ever:
after PHOTOS flagged photos the person looks at the well and decides. Every well that was filled counts as a trial, also a spoiled one.

Nothing is saved. After a wrong answer, or if the window was closed, start again and give the same answers: the proposals are then the same.
"""
import json
import sys

import numpy as np

LIMIT = 24       # wells that may be filled
PHOTOS = 2       # flagged photos of one well before the person decides
TOLERANCE = 2.0  # below the spread of the reference wells (1.3 to 2.3) another trial cannot tell better from lucky


def photo_reader(info, correct=None):
    """(file, well) -> colour of the well after our filter, and whether the filter calls the well spoiled."""
    from PIL import Image
    from common import our_filter, scoring
    correct = correct or our_filter().correct

    def read(file, well):
        image, flags = correct(np.asarray(Image.open(file).convert("RGB")), info)
        return scoring.read_wells(image, {well: info["wells"][well]}, int(info["radius"][well]))[well], well in flags
    return read


def reading(ask, read=None, say=print):
    """One well: its colour, or "bad" (spoiled, not used) or "stop". `ask` is input(); `read` comes from photo_reader, None if colours are typed."""
    flagged = []
    while True:
        answer = ask("photo and well, e.g. photo.jpg B6 (or 'stop', or 'bad' for a spoiled well): " if read else "reading, e.g. 84 165 9 (or 'stop', or 'bad' for a spoiled well): ").split()
        if answer in (["stop"], ["bad"]):
            return answer[0]
        try:
            if read is None:
                r, g, b = (float(v) for v in answer)
                rgb, spoiled = np.array([r, g, b]), False
            else:
                rgb, spoiled = read(*answer)
            if not all(0 <= v <= 255 for v in rgb):           # also stops "nan", which a well outside the photo gives
                raise ValueError("three numbers from 0 to 255 needed; for a photo, check that its size fits GRID.json")
        except (ValueError, TypeError, KeyError, IndexError, OSError) as e:
            say(f"Not understood ({e}). Try again.")
            continue
        if not spoiled:
            return rgb
        if flagged and answer[1] != well:                     # another well than in the photo before: count from the start
            flagged = []
        well = answer[1]
        flagged.append(rgb)
        if len(flagged) < PHOTOS:
            say(f"The filter calls {answer[1]} spoiled (glare, shadow, hand). Take one more photo.")
            continue
        say(f"The filter calls {answer[1]} spoiled in {len(flagged)} photos; it read {' and '.join(' '.join(f'{v:.0f}' for v in c) for c in flagged)}. On a new colour this alarm is usually wrong. Look at the well.")
        while True:
            see = ask("Does anything cover the well or lie in it? (yes = do not use it, no = use the last reading): ").strip().lower()
            if see in ("yes", "y", "no", "n"):
                return "bad" if see[0] == "y" else rgb


def run(target, ask=input, read=None, say=print):
    from search import GRID, Physical, X, Y, fast_de
    plan, rng = Physical((X, Y)), np.random.default_rng(0)
    st, filled = {"i": [], "y": [], "e": [], "target": target}, 0
    while filled < LIMIT:
        i = plan(st, rng)
        guess = np.median(plan.predictions(st), axis=0)
        if st["reach"] > 5:
            say(f"Warning: the closest colour these dyes can make is expected {st['reach']:.0f} dE00 away from the target.")
        say(f"Trial {filled + 1}: R Y B W = {' '.join(str(int(v)) for v in GRID[i])}   expected reading {' '.join(f'{v:.0f}' for v in guess[i])}, dE00 {float(fast_de(guess[i], target)):.1f}")
        rgb = reading(ask, read, say)
        if isinstance(rgb, str) and rgb == "stop":
            break
        filled += 1
        if isinstance(rgb, str):
            say("Not used. The next proposal goes in another well.")
            continue
        st["i"].append(i); st["y"].append(rgb); st["e"].append(float(fast_de(rgb, target)))
        say(f"   read {' '.join(f'{v:.0f}' for v in rgb)}: dE00 {st['e'][-1]:.2f}")
        if st["e"][-1] <= TOLERANCE:
            say("Within the spread of identical wells. " + ("Make this recipe once more to confirm, then stop." if filled < LIMIT else "No well is left to confirm it."))
            break
    if st["i"]:
        k = int(np.argmin(st["e"]))
        say(f"Best: R Y B W = {' '.join(str(int(v)) for v in GRID[st['i'][k]])}, dE00 {st['e'][k]:.2f}, {filled} wells filled, {len(st['i'])} used")
    return st, filled


if __name__ == "__main__":
    run(np.array([float(v) for v in sys.argv[1:4]]), read=photo_reader(json.load(open(sys.argv[5]))) if "--photo" in sys.argv else None)
