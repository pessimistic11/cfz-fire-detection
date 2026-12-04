"""Bind A's completed runtime receipt to its final cache and source journal."""
import argparse
from pathlib import Path

from b_multiscale_eval import HERE, bind, index, read_json, read_jsonl, write
from multiscale_rule import N_VIEWS, T0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", required=True, type=Path)
    parser.add_argument("--journal", required=True, type=Path)
    parser.add_argument("--a-receipt", required=True, type=Path)
    parser.add_argument("--a-checksums", type=Path)
    args = parser.parse_args()
    receipt = read_json(args.a_receipt)
    if args.a_checksums:
        published_hashes = dict(line.split("  ", 1)[::-1] for line in
                                args.a_checksums.read_text(encoding="utf-8-sig").splitlines() if line.strip())
        for name, digest in published_hashes.items():
            if bind(args.a_checksums.parent / name)["sha256"] != digest:
                raise ValueError(f"A checksum mismatch: {name}")
        for path in (args.scores, args.a_receipt):
            if published_hashes.get(path.name) != bind(path)["sha256"]:
                raise ValueError(f"A checksums do not bind the supplied artifact: {path}")
    if receipt["threshold"] != T0 or receipt["views_per_image"] != N_VIEWS or receipt["images"] != 1200:
        raise ValueError("A's runtime receipt must attest a completed 1,200-image run")
    published = index(read_jsonl(args.scores))
    journal = index(read_jsonl(args.journal))
    if len(published) != 1200 or published != journal or receipt["predicted_fire_at_t0"] != sum(
            row["prediction_at_t0"] for row in published.values()):
        raise ValueError("A's final cache differs from its 1,200-row journal or runtime receipt")
    path = HERE / "B_A缓存与运行回执绑定_20261124.json"
    result = {"cache": bind(args.scores), "a_journal": bind(args.journal),
              "a_runtime_receipt": bind(args.a_receipt), "a_runtime_metadata": receipt,
              "a_handoff_checksums": bind(args.a_checksums) if args.a_checksums else None,
              "row_identity_and_content_matches": len(published), "binding_script": bind(Path(__file__))}
    if path.exists() and read_json(path) != result:
        raise ValueError("Preserve the original cache binding")
    write(path, result)
    print(bind(path))


if __name__ == "__main__":
    main()

