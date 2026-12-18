"""Real STEM images for the sparse-scan test: download, crop, noise model, planted half vacancies.
Source: STEM-Bank-26, G. G. Hollyer and E. A. Stach, arXiv:2610.36086, CC BY 4.0. image_list.py names the files.
python images.py DATA_FOLDER   downloads the table of the data set (12 MB) and the files (about 6 MB each)"""
import csv, os, sys, urllib.parse, urllib.request
import numpy as np
from scipy import ndimage as ndi

from image_list import LIST

HERE = os.path.dirname(os.path.abspath(__file__))
URL = "https://huggingface.co/buckets/ghollyer/STEM-Bank-26/resolve/"
DATA = os.environ.get("STEM_DATA", os.path.join(HERE, "../../../data/1.02_stem/cand"))
SIZE = 512


def listing(split=None):
    keys = "id split kind session px_pm dwell_us image".split()
    return [dict(zip(keys, x)) for x in LIST if split in (None, x[1])]


def path(x):
    return os.path.join(DATA, f"{x['image']}.dm4")


def download():
    os.makedirs(DATA, exist_ok=True)
    table = os.path.join(DATA, "image_magnification.csv")
    if not os.path.exists(table):
        urllib.request.urlretrieve(URL + "_archive_inventory/metric_csvs/image_magnification.csv", table)
    name = {r["image_id"]: r["path"] for r in csv.DictReader(open(table, encoding="utf-8"))}
    for x in listing():
        if not os.path.exists(path(x)):
            urllib.request.urlretrieve(URL + "data/" + urllib.parse.quote(name[str(x["image"])]), path(x) + ".part")
            os.rename(path(x) + ".part", path(x))


def lattice_score(a, px):
    """Height of the strongest periodic peak between 100 and 400 pm over the median at the same frequency."""
    n = a.shape[0]
    w = np.outer(np.hanning(n), np.hanning(n))
    p = np.abs(np.fft.fft2((a - ndi.gaussian_filter(a, 400 / px)) * w)) ** 2
    k = np.hypot(*np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n))) / px
    s = (k > 1 / 400) & (k < 1 / 100)
    return p[s].max() / np.median(p[s])


def load(x):
    """512 x 512 crop with the clearest lattice (middle crop for isolated atoms), scaled so that 1 = the 1-99 % range.
    Returns image, pixel size in pm, noise variance as a function of brightness (slope, offset)."""
    from rsciio.digitalmicrograph import file_reader
    d = file_reader(path(x))[0]
    a = d["data"].astype(np.float64)
    px = d["axes"][0]["scale"] * 1000
    assert "nm" in str(d["axes"][0]["units"])
    n = a.shape[0]
    pos = [(i, j) for i in range(0, n - SIZE + 1, 128) for j in range(0, a.shape[1] - SIZE + 1, 128)]
    pos = [p for p in pos if (np.ptp(a[p[0]:p[0] + SIZE, p[1]:p[1] + SIZE], axis=1) > 0).all()]     # whole lines were recorded
    if x["kind"] == "atoms":
        p = pos[len(pos) // 2]
    else:
        p = max(pos, key=lambda p: lattice_score(a[p[0]:p[0] + SIZE, p[1]:p[1] + SIZE], px))
    a = a[p[0]:p[0] + SIZE, p[1]:p[1] + SIZE]
    lo, hi = np.percentile(a, [1, 99])
    a = (a - lo) / (hi - lo)
    return a, px, noise_model(a, px)


def noise_model(a, px):
    """Noise variance against brightness, from the detail finer than 55 pm (below what the lens can show)."""
    k = np.hypot(*np.meshgrid(np.fft.fftfreq(a.shape[1]), np.fft.fftfreq(a.shape[0]))) / px
    keep = k > 1 / 55
    if keep.mean() < 0.03:
        keep = k > 0.45 / px
    h = np.fft.ifft2(np.fft.fft2(a) * keep).real
    v = ndi.gaussian_filter(h ** 2, 12) / keep.mean()
    m = ndi.gaussian_filter(a, 12)
    A = np.stack([m.ravel(), np.ones(m.size)], 1)
    s, o = np.linalg.lstsq(A, v.ravel(), rcond=None)[0]
    if s < 0 or (s * m + o).min() <= 0:
        s, o = 0.0, v.mean()
    return float(s), float(o)


def thin(a, noise, f, rng):
    """The scan that the same electrons give when every pixel gets only a share f of the dwell time (counting noise),
    rescaled to the brightness of the full scan. A share f of the original noise stays, as in a real subset of the electrons."""
    v = np.clip(noise[0] * ndi.gaussian_filter(a, 1.5) + noise[1], 1e-9, None)
    return a + np.sqrt(v * (1 - f) / f) * rng.standard_normal(a.shape)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        DATA = sys.argv[1]
    download()
