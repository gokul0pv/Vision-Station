"""Read members of a zip over HTTP range requests.
python remotezip.py list <url> [filter]
python remotezip.py get <url> <out dir> <filter>      (members whose name contains filter)"""
import io, os, sys, time, zipfile, urllib.request

UA = {"User-Agent": "Mozilla/5.0"}


def fetch(url, a, b, tries=6):
    for t in range(tries):
        try:
            r = urllib.request.Request(url, headers=dict(UA, Range="bytes=%d-%d" % (a, b)))
            with urllib.request.urlopen(r, timeout=120) as f:
                return f.read()
        except Exception as e:
            if t == tries - 1:
                raise
            time.sleep(2 + 3 * t)


class RangeFile(io.RawIOBase):
    def __init__(self, url):
        r = urllib.request.Request(url, method="HEAD", headers=UA)
        with urllib.request.urlopen(r, timeout=60) as f:
            self.size = int(f.headers["Content-Length"])
        self.url, self.pos, self.cache = url, 0, {}
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos
    def read(self, n=-1):
        if n < 0: n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0: return b""
        d = fetch(self.url, self.pos, self.pos + n - 1)
        self.pos += len(d)
        return d
    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)


def main():
    cmd, url = sys.argv[1], sys.argv[2]
    rf = RangeFile(url)
    z = zipfile.ZipFile(io.BufferedReader(rf, buffer_size=1 << 20))
    if cmd == "list":
        flt = sys.argv[3] if len(sys.argv) > 3 else ""
        tot = 0
        for i in z.infolist():
            if flt in i.filename and not i.is_dir():
                tot += i.compress_size
                print("%12d %s" % (i.compress_size, i.filename))
        print("total %.1f MB of %.1f MB" % (tot / 1e6, rf.size / 1e6))
    else:
        out, flt = sys.argv[3], sys.argv[4]
        for i in z.infolist():
            if flt in i.filename and not i.is_dir():
                dst = os.path.join(out, i.filename)
                if os.path.isfile(dst) and os.path.getsize(dst) == i.file_size:
                    continue
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                # one big ranged read for the member, then decompress locally
                # macOS Archive Utility writes offsets past 4 GB without the
                # high bits, and zipfile then shifts every offset by the
                # central directory's error: try +-k*4 GB until the local
                # header names this file
                name = i.orig_filename.encode("utf-8")
                for k in sorted(range(-4, 8), key=abs):
                    off = i.header_offset + k * (1 << 32)
                    if off < 0 or off >= rf.size:
                        continue
                    rf.seek(off)
                    hdr = rf.read(30 + len(name))
                    n, m = int.from_bytes(hdr[26:28], "little"), int.from_bytes(hdr[28:30], "little")
                    if hdr[:4] == b"PK\x03\x04" and hdr[30:30 + n] == name:
                        break
                else:
                    raise ValueError("local header of %s not found" % i.filename)
                start = off + 30 + n + m
                raw = fetch(url, start, start + i.compress_size - 1) if i.compress_size else b""
                data = raw if i.compress_type == 0 else __import__("zlib").decompress(raw, -15)
                with open(dst + ".part", "wb") as f:
                    f.write(data)
                os.replace(dst + ".part", dst)
                print("got %s %.1f MB" % (i.filename, len(data) / 1e6), flush=True)

if __name__ == "__main__":
    main()
