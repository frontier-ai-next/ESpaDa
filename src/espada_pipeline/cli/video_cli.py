"""Command line entry point for tracking a video clip."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..configuration.loader import load_json_config


def add_video_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("video", help="track visible regions in a short video")
    parser.add_argument("video_path", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--episode-id", required=True)
    parser.add_argument("--config", type=Path, help="override video policy defaults")
    parser.add_argument("--cut", type=int, action="append", default=[], help="first decoded frame index after a cut")
    parser.add_argument("--observations", type=Path, help="per-frame detector observations (JSON)")
    parser.add_argument("--robot-state", type=Path, help="external timestamped actions/state (JSON)")
    parser.set_defaults(video_handler=run_video)


def run_video(options: argparse.Namespace) -> int:
    from ..scene.video import VideoPolicy, process_video

    config = load_json_config(options.config) if options.config else {}
    output = process_video(
        options.video_path,
        options.output_dir,
        video_id=options.video_id,
        episode_id=options.episode_id,
        settings=VideoPolicy(**config),
        cuts=tuple(options.cut),
        observations_path=options.observations,
        robot_state=options.robot_state,
    )
    print(output)
    return 0
