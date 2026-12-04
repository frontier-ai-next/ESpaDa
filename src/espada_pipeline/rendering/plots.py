"""Renders optional notebook-stage visual checks."""

from __future__ import annotations

from pathlib import Path
import textwrap

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
import numpy as np
from PIL import Image


POINT_COLOR = "lime"
FIGURE_WIDTH_INCHES = 10.0


def _image_figure(
    image: np.ndarray,
    rows: int = 1,
    columns: int = 1,
) -> tuple[Figure, np.ndarray]:
    """Creates an edge-to-edge subplot grid matching the image aspect ratio."""

    image_height, image_width = image.shape[:2]
    subplot_height = FIGURE_WIDTH_INCHES * image_height / image_width
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(FIGURE_WIDTH_INCHES * columns, subplot_height * rows),
        squeeze=False,
    )
    figure.subplots_adjust(
        left=0.0,
        right=1.0,
        bottom=0.0,
        top=1.0,
        wspace=0.0,
        hspace=0.0,
    )
    return figure, axes


def _fit_overlay_text(axis: Axes, text: str, fontsize: float) -> str:
    """Wraps and truncates overlay text to fit inside one image axis."""

    axis.figure.canvas.draw()
    renderer = axis.figure.canvas.get_renderer()
    axis_box = axis.get_window_extent(renderer)
    font = FontProperties(size=fontsize)
    character_width, line_height, _ = renderer.get_text_width_height_descent(
        "W",
        font,
        ismath=False,
    )
    characters_per_line = max(
        1,
        int(axis_box.width * 0.88 / character_width),
    )
    max_lines = max(
        1,
        int(axis_box.height * 0.88 / (line_height * 1.5)),
    )
    lines = []
    for paragraph in text.splitlines() or [""]:
        lines.extend(
            textwrap.wrap(
                paragraph,
                width=characters_per_line,
                break_long_words=True,
                break_on_hyphens=False,
            )
            or [""]
        )
    if len(lines) <= max_lines:
        return "\n".join(lines)
    visible_lines = lines[:max_lines]
    final_line = visible_lines[-1].rstrip()
    visible_lines[-1] = (
        f"{final_line[:characters_per_line - 1].rstrip()}…"
        if characters_per_line > 1
        else "…"
    )
    return "\n".join(visible_lines)


def _add_text_overlay(axis: Axes, text: str, fontsize: float) -> None:
    """Adds clipped black text on a translucent gray in-image overlay."""

    axis.text(
        0.03,
        0.97,
        _fit_overlay_text(axis, text, fontsize),
        transform=axis.transAxes,
        va="top",
        ha="left",
        fontsize=fontsize,
        color="black",
        clip_on=True,
        bbox={
            "boxstyle": "round,pad=0.5",
            "facecolor": "lightgray",
            "edgecolor": "none",
            "alpha": 0.82,
        },
    )


def _add_qa_figure(
    image: np.ndarray,
    records: list[dict[str, object]],
    columns: int,
) -> None:
    """Adds one fully populated edge-to-edge QA figure."""

    rows = len(records) // columns
    _, axes = _image_figure(image, rows, columns)
    for axis, record in zip(axes.flat, records):
        axis.imshow(image)
        _add_text_overlay(
            axis,
            f"Q: {record['question']}\nA: {record['answer']}",
            fontsize=10,
        )
        axis.axis("off")


def show_grounding(image_path: Path, record: dict[str, object]) -> None:
    """Displays one image with all filtered bounding boxes and labels."""

    image = np.asarray(Image.open(image_path).convert("RGB"))
    _, axes = _image_figure(image)
    axis = axes[0, 0]
    axis.imshow(image)
    for answer in record["answer"]:
        x1, y1, x2, y2 = answer["bbox_2d"]
        axis.add_patch(
            plt.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                fill=False,
                edgecolor="lime",
                linewidth=2,
            )
        )
        axis.text(x1, y1 - 4, answer["label"], color="lime")
    axis.axis("off")
    plt.show()


def show_pointing(image_path: Path, record: dict[str, object]) -> None:
    """Displays one image with every saved pointing annotation."""

    image = np.asarray(Image.open(image_path).convert("RGB"))
    _, axes = _image_figure(image)
    axis = axes[0, 0]
    axis.imshow(image)
    for answer in record["answer"]:
        x, y = answer["point_2d"]
        axis.scatter(x, y, s=50, color=POINT_COLOR)
        axis.text(x + 4, y - 4, answer["label"], color=POINT_COLOR)
    axis.axis("off")
    plt.show()


def show_captioning(image_path: Path, record: dict[str, object]) -> None:
    """Displays one image with its caption on a translucent top overlay."""

    image = np.asarray(Image.open(image_path).convert("RGB"))
    _, axes = _image_figure(image)
    axis = axes[0, 0]
    axis.imshow(image)
    _add_text_overlay(axis, str(record["answer"]), fontsize=12)
    axis.axis("off")
    plt.show()


def show_qa(
    image_path: Path,
    records: list[dict[str, object]],
    columns: int = 2,
) -> None:
    """Displays QA records in fully populated edge-to-edge image figures."""

    image = np.asarray(Image.open(image_path).convert("RGB"))
    full_row_count = len(records) // columns
    full_grid_count = full_row_count * columns
    if full_grid_count:
        _add_qa_figure(
            image,
            records[:full_grid_count],
            columns,
        )
    remaining_records = records[full_grid_count:]
    if remaining_records:
        _add_qa_figure(
            image,
            remaining_records,
            len(remaining_records),
        )
    plt.show()
