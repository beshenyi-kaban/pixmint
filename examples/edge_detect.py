"""Demo: read a PPM, run a Sobel edge detector, write the result.

Usage::

    python examples/edge_detect.py input.ppm edges.pgm
"""

import sys

from pixmint import io, color, filter as flt


def main(in_path: str, out_path: str) -> None:
    img = io.read_pnm(in_path)
    if img.ndim == 3:
        img = color.rgb_to_luma(img)
    edges = flt.sobel(img)
    io.write_pnm(out_path, edges)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
