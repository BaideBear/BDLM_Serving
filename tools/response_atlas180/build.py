"""Embed the derived report data and plotting script in a standalone HTML file."""
import argparse
import json
from pathlib import Path
import re


def render(data):
    source = Path(__file__).parent
    report = json.dumps(
        data, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).replace("<", r"\u003c")
    template = (source / "report.html.in").read_text(encoding="utf-8")
    values = {"DATA": report, "SCRIPT": (source / "report.js").read_text(encoding="utf-8")}
    return re.sub(r"@@(DATA|SCRIPT)@@", lambda match: values[match[1]], template)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_data", type=Path)
    parser.add_argument("html", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    html = render(json.loads(args.report_data.read_text(encoding="utf-8")))
    if args.check:
        if html != args.html.read_text(encoding="utf-8"):
            parser.exit(1, f"{args.html}: differs from the generated report\n")
    else:
        args.html.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
