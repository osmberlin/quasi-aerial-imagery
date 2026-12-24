"""Link the source photos of one section into a folder. Usage: stage_photos.py <source root> <table.csv> <section> <out>.

Two cameras, or one camera on two days, can use the same file name; the link name then gets the end of the serial
number and, if that is not enough, the camera folder.
"""
import csv
import os
import sys


def main() -> int:
    root, table, sec, stage = sys.argv[1:]
    os.makedirs(stage, exist_ok=True)
    want = {}
    with open(table) as f:
        for r in csv.DictReader(f):
            if r["section_id"] != sec:
                continue
            src = os.path.join(root, r["source_path"].removeprefix("./"))
            name = r["serial"][-4:] + "_" + os.path.basename(src)
            if name in want:
                name = r["serial"][-4:] + "_" + os.path.basename(os.path.dirname(src)) + "_" + os.path.basename(src)
            want[name] = src
    for name in os.listdir(stage):
        link = os.path.join(stage, name)
        if os.path.islink(link) and os.readlink(link) != want.get(name):
            os.unlink(link)
    for name, src in want.items():
        if not os.path.lexists(os.path.join(stage, name)):
            os.symlink(src, os.path.join(stage, name))
    print(f"{len(want)} photos staged")
    return 0 if want else 1


if __name__ == "__main__":
    raise SystemExit(main())
