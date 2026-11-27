"""Shared tile-argument parsing for the kernel benchmarks."""

from collections.abc import Sequence
from typing import TypeVar, cast

TileT = TypeVar("TileT", bound=tuple[int, ...])


def parse_tiles(text: str | None, table: Sequence[TileT]) -> list[TileT]:
    """`None` means no explicit tiles. An empty string means every tile in `table`."""
    if text is None:
        return []
    if text == "":
        return list(table)
    arity = len(table[0])
    tiles = []
    for chunk in text.split(";"):
        values = [int(value) for value in chunk.split(",")]
        assert len(values) == arity, f"a tile has {arity} ints, got {chunk!r}"
        tile = cast(TileT, tuple(values))
        assert tile in table, f"not instantiated: {tile}"
        tiles.append(tile)
    return tiles


def add_tile_arg(parser, name: str = "--tiles", help: str = "explicit tiles. No value means every tile") -> None:
    parser.add_argument(name, nargs="?", const="", default=None, help=help)
