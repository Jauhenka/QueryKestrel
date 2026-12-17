"""Command-line interface for one question."""

import argparse
import json
import sys
from pathlib import Path

from querykestrel import QueryKestrel


def main():
    parser = argparse.ArgumentParser(
        prog="querykestrel", description="Answer a question using tools and an optional local file."
    )
    parser.add_argument("-q", "--question", required=True)
    parser.add_argument("-f", "--file", type=Path, help="Local attachment, up to 10 MiB")
    parser.add_argument("--json", action="store_true", help="Include evidence and execution diagnostics")
    args = parser.parse_args()
    try:
        result = QueryKestrel().ask(args.question, args.file)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif result.get("final_answer"):
        print(result["final_answer"])
    if result.get("error") or not result.get("final_answer"):
        print(
            "QueryKestrel could not answer (%s)." % (result.get("error") or "no answer"), file=sys.stderr
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
