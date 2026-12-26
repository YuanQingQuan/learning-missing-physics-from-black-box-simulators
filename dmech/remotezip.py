"""Minimal remote-ZIP reader: fetch only the entries we need via HTTP ranges.

Used to pull a single CAMELS basin out of the 3.4 GB official archive without
downloading the whole file.
"""
from __future__ import annotations

import io
import struct
import urllib.request
import zlib

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


class RemoteZip:
    def __init__(self, url, timeout=120):
        self.url = url
        self.timeout = timeout
        self.size = self._head_size()
        self.entries = self._read_central_directory()

    def _req(self, start=None, end=None):
        h = dict(UA)
        if start is not None:
            h["Range"] = f"bytes={start}-{end}"
        return urllib.request.Request(self.url, headers=h)

    def _get(self, start=None, end=None):
        r = urllib.request.urlopen(self._req(start, end), timeout=self.timeout)
        return r.read()

    def _head_size(self):
        req = urllib.request.Request(self.url, headers=UA, method="HEAD")
        r = urllib.request.urlopen(req, timeout=self.timeout)
        return int(r.headers["Content-Length"])

    def _read_central_directory(self):
        tail = self._get(max(0, self.size - 66000), self.size - 1)
        i = tail.rfind(b"PK\x05\x06")
        if i < 0:
            raise RuntimeError("EOCD not found")
        cd_size, cd_off = struct.unpack("<II", tail[i + 12:i + 20])
        n = struct.unpack("<H", tail[i + 10:i + 12])[0]
        if cd_off == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:
            j = tail.rfind(b"PK\x06\x06")
            cd_size, cd_off = struct.unpack("<QQ", tail[j + 40:j + 56])
            n = struct.unpack("<Q", tail[j + 32:j + 40])[0]
        cd = self._get(cd_off, cd_off + cd_size - 1)
        entries, p = {}, 0
        for _ in range(n):
            if cd[p:p + 4] != b"PK\x01\x02":
                break
            (csize, usize) = struct.unpack("<II", cd[p + 20:p + 28])
            nlen, elen, clen = struct.unpack("<HHH", cd[p + 28:p + 34])
            lho = struct.unpack("<I", cd[p + 42:p + 46])[0]
            name = cd[p + 46:p + 46 + nlen].decode("utf8", "replace")
            entries[name] = dict(csize=csize, usize=usize, off=lho)
            p += 46 + nlen + elen + clen
        return entries

    def read(self, name):
        e = self.entries[name]
        head = self._get(e["off"], e["off"] + 29)
        nlen, elen = struct.unpack("<HH", head[26:30])
        start = e["off"] + 30 + nlen + elen
        raw = self._get(start, start + e["csize"] - 1)
        return zlib.decompress(raw, -15) if e["csize"] != e["usize"] else raw


if __name__ == "__main__":
    import sys
    url = "https://zenodo.org/records/15529996/files/basin_timeseries_v1p2_metForcing_obsFlow.zip?download=1"
    z = RemoteZip(url)
    print("entries", len(z.entries))
    hits = [k for k in z.entries if "01031500" in k]
    for h in hits:
        print(h, z.entries[h]["usize"])
