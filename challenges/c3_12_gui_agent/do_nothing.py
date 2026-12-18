"""Baseline: a solution that touches nothing. What it passes is passed by the starting state, not by an agent.
    sh run_scored.sh LEVEL SEED do_nothing.py
"""


def parse_gui(screen, info):
    return []


def _nothing(screen, info, arg=None):
    screen.wait(3.0)


open_gun_valve = acquire_image = find_feature = change_magnification = change_beam_diameter = _nothing
maximize_focus = store_image = run_api_sequence = _nothing
