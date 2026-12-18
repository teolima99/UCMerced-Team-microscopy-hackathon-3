"""Download the raw files of challenge 1.24 from the organisers' open Box folder (no login).

python download.py OUT_DIR [--images]      about 0.75 GB of .ibw files; --images adds the reference pictures
"""
import argparse, json, re, time, urllib.request
from http.cookiejar import CookieJar
from pathlib import Path

SHARE = "spb7ag52o64ahdscqbahuyvs6evp7nsm"
ROOT = f"https://ucmerced.app.box.com/s/{SHARE}"
GET = f"https://ucmerced.app.box.com/index.php?rm=box_download_shared_file&shared_name={SHARE}&file_id=f_%d"
opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar()))
opener.addheaders = [("User-Agent", "Mozilla/5.0")]


def fetch(url):
    for attempt in range(4):
        try:
            return opener.open(url, timeout=120).read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))


def listing(folder=None):
    page, items = 1, []
    while True:
        url = ROOT + (f"/folder/{folder}" if folder else "") + f"?page={page}"
        text = fetch(url).decode("utf-8", "replace")
        data = json.loads(re.search(r"Box\.postStreamData = (\{.*?\});</script>", text, re.S).group(1))
        data = data["/app-api/enduserapp/shared-folder"]
        items += data["items"]
        if page >= data.get("pageCount", 1):
            return items
        page += 1


def walk(folder, out, images):
    for item in listing(folder):
        name = Path(item["name"]).name
        if item["type"] == "folder":
            if name != "Images" or images:
                walk(item["id"], out / name, images)
            continue
        target = out / name
        if target.exists() and target.stat().st_size == item["itemSize"]:
            continue
        out.mkdir(parents=True, exist_ok=True)
        blob = fetch(GET % item["id"])
        if len(blob) != item["itemSize"]:
            raise RuntimeError(f"{target}: {len(blob)} bytes, expected {item['itemSize']}")
        target.write_bytes(blob)
        print(target, len(blob), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--images", action="store_true")
    a = ap.parse_args()
    walk(None, a.out, a.images)
