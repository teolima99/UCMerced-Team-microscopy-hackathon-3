"""the first version's network on faults made by a physical model instead of the filters it was trained on. Held-out session: Diana."""
import os, sys
import numpy as np
import torch
FIRST = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'first_version')
sys.path.insert(0, FIRST)
from train_artifact_cnn import CNN, LABELS, plane
from degrade import d, pair

net = CNN()
net.load_state_dict(torch.load(sys.argv[1], map_location='cpu', weights_only=True)['state_dict'])
net.eval()


def classes(z):
    z = plane(z).astype(np.float32); out = []
    for y in range(0, 437, 62):
        for x in range(0, 437, 62):
            c = z[y:y + 64, x:x + 64]; c = c - np.median(c)
            out.append(np.clip(c / max(c.std(), .02), -7, 7)[None])
    with torch.no_grad():
        return np.bincount(net(torch.tensor(np.array(out))).argmax(1).numpy(), minlength=5) / len(out)


scans = [i for i, p in enumerate(d['probe']) if p == 'Diana']
print('share of patches per class:', LABELS)
print('real scan          ', np.round(np.mean([classes(d['zf'][i]) for i in scans], 0), 2))
for name, kw in [('simulated, no fault', {}), ('noise x2', dict(noise=2)), ('noise x3', dict(noise=3)), ('tip +20 nm', dict(radius=20)), ('tip +40 nm', dict(radius=40)), ('tip +80 nm', dict(radius=80)),
                 ('double tip, 0.2 nm', dict(drop=0.2)), ('double tip, equal', dict(drop=0.0)), ('delay 4 nm', dict(tau=4))]:
    print('%-19s' % name, np.round(np.mean([classes(pair(i, **kw)[0]) for i in scans], 0), 2))
