# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Wonder Lantern Z30 contributors
# https://github.com/WonderLantern/wonder-lantern-z30
"""Replay the parts of a built EG that its report lists outside `edits`.

The QEMU machine boots the stock EG only, so the tools write a build over it: the report's
`edits`, the tail, and these two. Without them the guest runs a mix of both images:

- `reclaimed_writes`: code and data the builder places over stock fonts and language tables.
  Hooks jump there; stock bytes in their place stop the guest (T02, "Checkpoint not reached").
- `zeroed_ranges`: the rest of the stock data the build gives up. Left as stock bytes, text that
  still uses a dropped font looks right in QEMU and is missing on the camera.
"""
import hashlib

BASE = 0x10020000


def write_unlisted(write, image, report):
    """write(address, data) both kinds of ranges from `image`, before the guest first runs.

    Raises ValueError when `image` is not the build `report` describes. A report without
    them (stock-sized research builds) writes nothing. Returns the number of bytes written.
    """
    total = 0
    for region in report.get('reclaimed_writes', []):
        offset = int(region['offset'], 16)
        data = image[offset:offset + region['size']]
        if hashlib.sha256(data).hexdigest() != region['replacement_sha256']:
            raise ValueError(f"{region['name']} at {region['offset']}: the image does not match its report")
        write(BASE + offset, data)
        total += len(data)
    for region in report.get('zeroed_ranges', []):
        offset = int(region['offset'], 16)
        data = image[offset:offset + region['size']]
        if data != bytes(region['size']):
            raise ValueError(f"{region['name']} at {region['offset']}: the image is not zero there")
        write(BASE + offset, data)
        total += len(data)
    return total
