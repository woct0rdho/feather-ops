"""Shared shape-selection arguments for the matmul benchmarks."""

from bench.cells import cells

SQUARE_SIZES = (512, 1024, 2048, 4096, 8192)


def add_shape_args(parser) -> None:
    parser.add_argument("--cells", default=None, help="M,N,K;M,N,K override")
    parser.add_argument("--groups", default="", help="comma separated grid groups (bench/cells.py)")
    parser.add_argument("--square", action="store_true", help="run the N^3 sweep instead of the real cells")


def resolve_shapes(args) -> list[tuple[str, int, int, int]]:
    if args.square:
        return [("square", n, n, n) for n in SQUARE_SIZES]
    if args.cells:
        shapes = []
        for chunk in args.cells.split(";"):
            m, n, k = (int(value) for value in chunk.split(","))
            shapes.append(("custom", m, n, k))
        return shapes
    groups = {value.strip() for value in args.groups.split(",") if value} or None
    return list(cells(groups))
