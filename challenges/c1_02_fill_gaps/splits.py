"""Split by recording session (calendar day of a live-cell SICM time series), never by single frame.
Fixed here before any result was looked at, except LEAK. Undated files (NNN.gwy*.tiff; 8 / 16 bit, 200x300 or 256x256) have no
session information: they are used for training only, not for validation or test."""
import re


def frames_of(names):
    out = []
    for n in names:
        m = re.match(r"\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d__(\d+)", n)
        out.append(int(m.group(1)) if m else None)
    return out


LEAK = ["sicm_2020-06-11"]        # first a test day; it continues without a pause the recording of June 9-10, which is in training: used for nothing
TEST = ["sicm_2020-06-17", "sicm_2022-04-14", "sicm_2022-04-20", "sicm_2022-04-22"]
VAL = ["sicm_2020-06-16", "sicm_2022-03-11", "sicm_2022-04-19"]


def split_series(ser):
    keys = sorted(ser)
    test = [k for k in keys if k in TEST]
    val = [k for k in keys if k in VAL]
    train = [k for k in keys if k not in TEST + VAL + LEAK]
    return dict(train=train, val=val, test=test)
