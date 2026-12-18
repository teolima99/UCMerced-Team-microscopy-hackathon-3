#!/bin/bash
# Makes submission/rainbot_filter.zip (filter.py + params.npz), the file to upload.
cd "$(dirname "$0")/submission" && python3 -c "
import zipfile
with zipfile.ZipFile('rainbot_filter.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in ('filter.py', 'params.npz'): z.write(f)
print('rainbot_filter.zip written')"
