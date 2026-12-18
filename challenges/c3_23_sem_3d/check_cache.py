"""Is the specimen drawn once (acquire.render_once) the same as the kit's? No: heights differ by 40 nm (balls) and 1.6 um (paper) RMS, because
the kit's drawing depends on the size of the field drawn. This is why the results are recorded with `plain`."""
import tempfile

import numpy as np
from acquire import render_once
from mlm3.sem import grab, last_truth, open_session

for task, mag in (("S2-a", 40000.0), ("S2-c", 5000.0)):
    r = []
    for cached in (False, True):
        s = open_session(task, 5, prefer="harness")
        if cached:
            render_once(s.sem.specimen)
        s.twin.Set("AP_MAG", mag)
        for wd in (1e-6, -2e-6):
            s.twin.Set("AP_WD", s.twin.Get("AP_WD")[1] + wd)
            im = grab(s.twin, tempfile.mktemp(suffix=".tif"))
        r.append((im.astype(float), last_truth(s.twin, ("wd_true_m",))["wd_true_m"]))
    print(task, "image: largest difference %.0f grey levels, rms %.3f; height: rms %.2f nm"
          % (np.abs(r[0][0] - r[1][0]).max(), np.std(r[0][0] - r[1][0]), np.std(r[0][1] - r[1][1]) * 1e9))
