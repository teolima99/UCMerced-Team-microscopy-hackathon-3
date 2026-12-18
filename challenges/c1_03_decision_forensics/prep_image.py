"""Convert the AFM .ibw to image.npy (channels x rows x cols). Needs `pip install igor2`."""
import sys, numpy as np
from igor2 import binarywave
src, dst = sys.argv[1], sys.argv[2]
d = np.moveaxis(np.array(binarywave.load(src)["wave"]["wData"]), -1, 0)
np.save(dst, d.astype(np.float32)); print(d.shape)
