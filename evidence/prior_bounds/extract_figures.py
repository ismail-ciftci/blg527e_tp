"""Read the plotted values of Figures 1 to 4 from the vector graphics of the paper's PDF.

Usage: extract_figures.py PAPER.pdf OUTPUT.csv
"""

import csv
import math
import sys
from dataclasses import dataclass

import pymupdf

SIGMAS = (2, 1, 0.8, 0.7, 0.5, 0.3, 0.2, 0.15, 0.1, 0.05, 0.02)
SIZES = (25, 30, 40, 50, 75, 100, 150, 250)
METHOD_BY_COLOR = {
    (0.0, 0.0, 1.0): "PCV-MMSE",
    (0.0, 0.5, 0.0): "ML-MMSE",
    (1.0, 0.0, 0.0): "PCV-MAP",
    (0.0, 0.75, 0.75): "ML-MAP",
}
X_TOLERANCE = 0.03  # relative error allowed between a plotted x and its expected value


class FigureReadError(Exception):
    """A curve or axis of a figure could not be read as expected."""


@dataclass(frozen=True)
class Axis:
    """A logarithmic axis fixed by two ticks: (page coordinate, value)."""

    first: tuple[float, float]
    second: tuple[float, float]

    def value(self, coordinate: float) -> float:
        (c0, v0), (c1, v1) = self.first, self.second
        slope = (math.log10(v1) - math.log10(v0)) / (c1 - c0)
        return 10 ** (math.log10(v0) + slope * (coordinate - c0))


@dataclass(frozen=True)
class Figure:
    name: str
    page: int
    box: tuple[float, float, float, float]
    x_axis: Axis
    y_axis: Axis
    settings: tuple[float, ...]
    is_snr: bool


# Tick positions are those of the major ticks drawn in the PDF, in points.
FIGURES = (
    Figure("figure_1_distance", 2, (342.42, 400.65, 541.62, 553.22),
           Axis((389.85, 1.0), (484.70, 100.0)), Axis((437.63, 1e-1), (530.08, 1e-3)), SIGMAS, True),
    Figure("figure_2_mse", 3, (79.40, 66.80, 278.60, 219.33),
           Axis((129.20, 1.0), (219.74, 100.0)), Axis((101.11, 1.0), (215.51, 1e-3)), SIGMAS, True),
    Figure("figure_3_distance", 3, (79.40, 313.13, 278.60, 468.45),
           Axis((95.66, 25.0), (261.66, 250.0)), Axis((321.27, 1e-2), (403.05, 1e-3)), SIZES, False),
    Figure("figure_4_mse", 3, (342.38, 66.80, 541.62, 222.13),
           Axis((349.04, 25.0), (523.75, 250.0)), Axis((105.62, 1e-2), (207.13, 3e-3)), SIZES, False),
)


def read_curves(page: pymupdf.Page, figure: Figure) -> dict[str, list[tuple[float, float]]]:
    x0, y0, x1, y1 = figure.box
    curves: dict[str, list[tuple[float, float]]] = {}
    for drawing in page.get_drawings():
        items = drawing["items"]
        if drawing["type"] != "s" or len(items) < 6 or any(item[0] != "l" for item in items):
            continue
        method = METHOD_BY_COLOR.get(tuple(round(c, 2) for c in drawing["color"]))
        points = [items[0][1]] + [item[2] for item in items]
        if method is None or not (x0 <= points[0].x <= x1 and y0 <= points[0].y <= y1):
            continue
        curves[method] = [(figure.x_axis.value(p.x), figure.y_axis.value(p.y)) for p in points]
    if set(curves) != set(METHOD_BY_COLOR.values()):
        raise FigureReadError(f"{figure.name}: found curves {sorted(curves)}")
    return curves


def rows_for(figure: Figure, curves: dict[str, list[tuple[float, float]]]) -> list[dict[str, object]]:
    rows = []
    for method, points in curves.items():
        for x, y in points:
            expected = {s: (0.5 / s**2 if figure.is_snr else s) for s in figure.settings}
            setting = min(expected, key=lambda s: abs(math.log(expected[s] / x)))
            if abs(expected[setting] / x - 1) > X_TOLERANCE:
                raise FigureReadError(f"{figure.name}, {method}: x = {x:.4g} matches no expected setting")
            rows.append({"figure": figure.name, "method": method,
                         "sigma": setting if figure.is_snr else 0.05, "n": 50 if figure.is_snr else setting,
                         "x_read": f"{x:.4g}", "x_expected": f"{expected[setting]:.4g}", "value": f"{y:.4g}"})
    return rows


def main(pdf_path: str, csv_path: str) -> None:
    with pymupdf.open(pdf_path) as document:
        rows = [row for figure in FIGURES for row in rows_for(figure, read_curves(document[figure.page], figure))]
    with open(csv_path, "w", newline="\n", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} values written to {csv_path}")


if __name__ == "__main__":
    main(*sys.argv[1:])
