from __future__ import annotations
import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, help="Existing team results.json")
    parser.add_argument("--patch", default="results_member2.json")
    parser.add_argument("--output", default="results.json")
    args = parser.parse_args()
    base = json.loads(Path(args.base).read_text(encoding="utf-8"))
    patch = json.loads(Path(args.patch).read_text(encoding="utf-8"))
    base.update(patch)
    Path(args.output).write_text(json.dumps(base, indent=2), encoding="utf-8")
    print(f"Merged {', '.join(patch.keys())} into {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
