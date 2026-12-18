#!/usr/bin/env python3
"""Fetch DOI dataset directly with checksum verification. Default skips huge raw files."""
import argparse, hashlib, json, pathlib, shutil, urllib.request
from concurrent.futures import ThreadPoolExecutor
RECORD='https://zenodo.org/api/records/24968106'
HELPER='https://raw.githubusercontent.com/rajgiriUW/Hackathon2026_Support/main/PL_brightness_label_coords.csv'
def checksum(p):
    m=hashlib.md5()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):m.update(chunk)
    return m.hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=pathlib.Path,default=pathlib.Path('data'));ap.add_argument('--full-temporal',action='store_true',help='Download 1.31 GB processed 4 ms instantaneous-frequency array');a=ap.parse_args()
    a.data.mkdir(parents=True,exist_ok=True)
    z=json.load(urllib.request.urlopen(RECORD,timeout=60));(a.data/'zenodo_record.json').write_text(json.dumps(z,indent=2))
    def fetch(f):
        p=a.data/f['key'];want=f['checksum'].split(':')[-1]
        if p.exists() and checksum(p)==want:
            print('verified existing',p.name,flush=True);return
        tmp=p.with_suffix(p.suffix+'.part')
        with urllib.request.urlopen(f['links']['self'],timeout=120) as r,tmp.open('wb') as w:shutil.copyfileobj(r,w,2**20)
        if checksum(tmp)!=want:raise RuntimeError(f'Checksum failed for {p.name}')
        tmp.replace(p);print('downloaded and verified',p.name,flush=True)
    small=[f for f in z['files'] if f['size']<2e6]
    with ThreadPoolExecutor(max_workers=5) as p:list(p.map(fetch,small))
    urllib.request.urlretrieve(HELPER,a.data/'PL_brightness_label_coords.csv')
    if a.full_temporal:fetch(next(f for f in z['files'] if f['key']=='instfreq.npy'))
if __name__=='__main__':main()
