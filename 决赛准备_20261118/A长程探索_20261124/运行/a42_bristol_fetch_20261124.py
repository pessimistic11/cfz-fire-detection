"""A42: fetch a small, deterministic sample from one Bristol streetlight zip.

The archives are 8-12 GB each and the link measured ~23 KB/s, so the whole file is
out of reach. A ZIP stores a central directory at the end; range requests can read
the directory, then only the chosen members. Each member is fetched by its local
header offset, inflated, CRC-checked and written as a JPEG.

Sampling rule (frozen before any image is seen):
  * entries in the archive are in capture order (verified: the first member is the
    CSV's first row for this node);
  * take `count` entries at evenly spaced ranks over the whole archive, fixed seed
    is irrelevant because the ranks are deterministic;
  * every fetched frame is kept, day or night; night is decided later from pixels.
"""
import argparse
import hashlib
import json
import struct
import sys
import time
import urllib.request
import zlib
from pathlib import Path

BLOCK = 1 << 20
TAIL = 1 << 16


def http_range(url, start, end, attempts=4):
    last = None
    for attempt in range(attempts):
        request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                data = response.read()
            if len(data) != end - start + 1:
                raise IOError(f"short read {len(data)} of {end - start + 1}")
            return data
        except Exception as error:  # noqa: BLE001 - retried, then raised
            last = error
            time.sleep(2 + 2 * attempt)
    raise SystemExit(f"range {start}-{end} failed after {attempts}: {last}")


def content_length(url):
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=120) as response:
        return int(response.headers["Content-Length"])


def central_directory(url, size):
    tail_start = max(0, size - TAIL)
    tail = http_range(url, tail_start, size - 1)
    position = tail.rfind(b"PK\x05\x06")
    if position < 0:
        raise SystemExit("no EOCD in the tail")
    (_, disk, cd_disk, count_disk, count, cd_size, cd_offset,
     comment_len) = struct.unpack("<IHHHHIIH", tail[position:position + 22])
    if count == 0xFFFF or cd_offset == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:
        locator = tail.rfind(b"PK\x06\x07")
        if locator < 0:
            raise SystemExit("zip64 locator missing")
        zip64_eocd_offset = struct.unpack("<Q", tail[locator + 8:locator + 16])[0]
        absolute = zip64_eocd_offset - tail_start
        record = tail[absolute:absolute + 56]
        if record[:4] != b"PK\x06\x06":
            raise SystemExit("bad zip64 EOCD")
        count, cd_size, cd_offset = struct.unpack("<QQQ", record[32:56])
    return count, cd_size, cd_offset


def parse_directory(blob):
    entries = []
    position = 0
    while position + 46 <= len(blob) and blob[position:position + 4] == b"PK\x01\x02":
        fields = struct.unpack("<IHHHHHHIIIHHHHHII", blob[position:position + 46])
        method, crc, csize, usize = fields[4], fields[7], fields[8], fields[9]
        nlen, elen, clen = fields[10], fields[11], fields[12]
        offset = fields[16]
        name = blob[position + 46:position + 46 + nlen].decode("utf-8", "replace")
        extra = blob[position + 46 + nlen:position + 46 + nlen + elen]
        if 0xFFFFFFFF in (csize, usize, offset):
            cursor = 0
            values = []
            while cursor + 4 <= len(extra):
                header_id, header_len = struct.unpack("<HH", extra[cursor:cursor + 4])
                payload = extra[cursor + 4:cursor + 4 + header_len]
                if header_id == 0x0001:
                    values = list(struct.unpack(f"<{len(payload) // 8}Q",
                                                payload[:len(payload) // 8 * 8]))
                    break
                cursor += 4 + header_len
            order = []
            if usize == 0xFFFFFFFF:
                order.append("usize")
            if csize == 0xFFFFFFFF:
                order.append("csize")
            if offset == 0xFFFFFFFF:
                order.append("offset")
            resolved = dict(zip(order, values))
            usize = resolved.get("usize", usize)
            csize = resolved.get("csize", csize)
            offset = resolved.get("offset", offset)
        entries.append({"name": name, "method": method, "crc": crc,
                        "csize": csize, "usize": usize, "offset": offset})
        position += 46 + nlen + elen + clen
    return entries


def fetch_member(url, entry):
    header = http_range(url, entry["offset"], entry["offset"] + 29)
    if header[:4] != b"PK\x03\x04":
        raise SystemExit("bad local header")
    _, _, _, method, _, _, _, _, _, nlen, elen = struct.unpack("<IHHHHHIIIHH", header)
    start = entry["offset"] + 30 + nlen + elen
    raw = http_range(url, start, start + entry["csize"] - 1)
    body = raw if method == 0 else zlib.decompress(raw, -15)
    if len(body) != entry["usize"] or zlib.crc32(body) != entry["crc"]:
        raise SystemExit(f"integrity failure on {entry['name']}")
    return body


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--node", required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--out", required=True)
    parser.add_argument("--index-file", default=None,
                        help="reuse a previously parsed directory instead of refetching")
    parser.add_argument("--names-file", default=None,
                        help="one image_name per line; fetch exactly these instead of even ranks")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index_path = Path(args.index_file) if args.index_file else out / f"{args.node}_index.json"
    started = time.perf_counter()

    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        size = index["size"]
        entries = index["entries"]
        print(f"reused index: {len(entries)} entries", flush=True)
    else:
        size = content_length(args.url)
        count, cd_size, cd_offset = central_directory(args.url, size)
        blob = b""
        step = 1 << 22
        position = cd_offset
        while position < cd_offset + cd_size:
            end = min(cd_offset + cd_size - 1, position + step - 1)
            blob += http_range(args.url, position, end)
            position = end + 1
        entries = [entry for entry in parse_directory(blob) if entry["name"].endswith(".jpg")]
        if len(entries) < count:
            raise SystemExit(f"only {len(entries)} jpeg entries")
        index_path.write_text(json.dumps({"size": size, "entries": entries},
                                         ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"parsed {len(entries)} jpeg entries of {count} total", flush=True)

    n = len(entries)
    if args.names_file:
        wanted = [line.strip() for line in
                  Path(args.names_file).read_text(encoding="utf-8").splitlines()
                  if line.strip()]
        by_name = {entry["name"]: entry for entry in entries}
        missing = [name for name in wanted if name not in by_name]
        if missing:
            raise SystemExit(f"{len(missing)} names absent from the directory: {missing[:3]}")
        chosen = [by_name[name] for name in wanted]
        ranks = [entries.index(entry) for entry in chosen]
        sampling_rule = "explicit night frames chosen from the CSV daynight column"
    else:
        ranks = sorted({round(i * (n - 1) / max(1, args.count - 1))
                        for i in range(args.count)})
        chosen = [entries[rank] for rank in ranks]
        sampling_rule = "evenly spaced ranks over capture-ordered archive entries"
    records = []
    for order, entry in enumerate(chosen):
        target = out / entry["name"]
        if target.exists():
            body_sha = hashlib.file_digest(target.open("rb"), "sha256").hexdigest()
            records.append({"name": entry["name"], "bytes": target.stat().st_size,
                            "sha256": body_sha, "rank": ranks[order],
                            "cached": True})
            continue
        body = fetch_member(args.url, entry)
        target.write_bytes(body)
        records.append({"name": entry["name"], "bytes": len(body),
                        "sha256": hashlib.sha256(body).hexdigest(),
                        "rank": ranks[order], "cached": False})
        print(f"  [{order + 1}/{len(chosen)}] {entry['name']} {len(body)} B", flush=True)

    receipt = {
        "script": "a42_bristol_fetch_20261124.py",
        "node": args.node, "url": args.url, "archive_bytes": size,
        "entries_total": n, "sample_count": len(chosen), "ranks": ranks,
        "sampling_rule": sampling_rule,
        "seconds": round(time.perf_counter() - started, 3),
        "members": records,
        "members_sha256": hashlib.sha256(
            json.dumps(records, ensure_ascii=False).encode("utf-8")).hexdigest(),
    }
    receipt_path = out / f"{args.node}_fetch_receipt.json"
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    print(json.dumps({"node": args.node, "fetched": len(chosen),
                      "seconds": receipt["seconds"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
