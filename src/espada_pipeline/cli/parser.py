"""Argument parser for the ESpaDa command-line interface."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..pipeline.spec import REGENERATION_SCOPES


def build_parser() -> argparse.ArgumentParser:
    """Builds the public command-line argument parser."""

    parser = argparse.ArgumentParser(
        prog="espada",
        description="Run the production ESpaDa annotation pipeline.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser(
        "run",
        help="run or resume the configured production pipeline",
    )
    run_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/pipeline.json"),
        help="path to the pipeline JSON configuration",
    )
    run_parser.add_argument(
        "--data-config",
        type=Path,
        default=Path("configs/data.json"),
        help="path to the data layout JSON configuration",
    )
    run_parser.add_argument(
        "--devices",
        metavar="auto|cuda:0,...",
        help=(
            "override execution.devices with auto or a comma-separated "
            "CUDA device list"
        ),
    )
    run_parser.add_argument(
        "--api-type",
        choices=("local", "openrouter", "routerai"),
        default="local",
        help=(
            "select the reasoning-disable format for all VLM requests, "
            "including Judge (default: local); URLs, keys, and models "
            "still come from the environment"
        ),
    )
    run_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate configuration and print the DAG without loading models",
    )
    run_parser.add_argument(
        "--regenerate",
        choices=tuple(REGENERATION_SCOPES),
        help="invalidate only this scope and its downstream stages",
    )
    run_parser.add_argument('--profile', default='full', help='named execution recipe')
    run_parser.add_argument('--outputs', help='comma-separated requested recipe outputs')
    from .scene_cli import register_scene

    from .action import register_action

    register_scene(subparsers)
    register_action(subparsers)
    from .video_cli import add_video_parser

    add_video_parser(subparsers)
    dataset = subparsers.add_parser('dataset', help='assemble a dataset from saved revisions')
    dataset.add_argument('snapshot', type=Path)
    dataset.add_argument('recipe', type=Path)
    dataset.add_argument('output', type=Path)
    query = subparsers.add_parser('query', help='execute queries against a saved scene')
    query.add_argument('snapshot', type=Path)
    query.add_argument('queries', type=Path)
    query.add_argument('output', type=Path)
    refine = subparsers.add_parser('refine', help='prepare a bounded review suggestion')
    refine.add_argument('snapshot', type=Path)
    refine.add_argument('object_id')
    refine.add_argument('output', type=Path)
    refine.add_argument('--policy', type=Path, default=Path('configs/refinement.json'))
    refine.add_argument('--anchor')
    refine.add_argument('--predicate')
    return parser
