"""Regenerate the synthetic demo shelf: python -m tools.make_demo"""

import argparse

import cv2

from app.config import ROOT
from app.demo import make_demo_shelf


def main() -> None:
    argparse.ArgumentParser(description="Regenerate samples/demo_shelf.jpg and its ground-truth titles.").parse_args()
    img, titles = make_demo_shelf()
    out = ROOT / "samples" / "demo_shelf.jpg"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    (out.with_suffix(".txt")).write_text("\n".join(titles) + "\n")
    print(f"wrote {out} and its ground-truth titles ({len(titles)})")


if __name__ == "__main__":
    main()
