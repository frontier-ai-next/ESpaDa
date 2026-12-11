"""Commands for grounding a part or a placement in a saved scene revision."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


def register_action(subparsers: argparse._SubParsersAction) -> None:
    action = subparsers.add_parser("action", help="ground object parts and visual placement candidates")
    modes = action.add_subparsers(dest="action_mode", required=True)
    part = modes.add_parser("part", help="localize a visible part of one object")
    placement = modes.add_parser("placement", help="find candidate centers on a visible surface")
    for mode in (part, placement):
        mode.add_argument("snapshot", type=Path, help="published scene revision JSON")
        mode.add_argument("--asset-root", type=Path, help="root of relative image and mask references")
        mode.add_argument("--output", type=Path, required=True, help="new directory for the action result")
        mode.add_argument("--config", type=Path, default=Path("configs/action_grounding.json"))
    part.add_argument("--object", required=True, help="object ID in the snapshot")
    part.add_argument("--query", required=True, help="functional part or instruction")
    part.add_argument('--backend', choices=('vlm', 'florence'), default='vlm')
    part.add_argument('--model-path', type=Path, help='local Florence checkpoint directory')
    placement.add_argument("--surface", required=True, help="support surface object ID")
    placement.add_argument(
        "--relative", nargs=2, action="append", required=True, metavar=("RELATION", "ANCHOR"),
        help="conjunctive image-plane constraint, for example --relative 'left of' anchor_0",
    )
    sizes = placement.add_mutually_exclusive_group()
    sizes.add_argument("--footprint-px", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"))
    sizes.add_argument("--size-mm", type=float, nargs=2, metavar=("WIDTH", "HEIGHT"))
    placement.add_argument("--mm-per-pixel", type=float, help="known isotropic scale on the support plane")


def run_action(args: argparse.Namespace) -> int:
    from ..configuration.loader import load_json_config, load_project_environment


    scene_id = str(args.snapshot)
    backend = args.backend if args.action_mode == 'part' else 'image_plane_occupancy'
    try:
        from ..scene.actions import (
            ActionPolicy, SceneView, VlmPartGrounder, export_action, localize_part, placement_regions,
        )

        from ..scene.store import load_snapshot

        snapshot = load_snapshot(args.snapshot)
        scene_id = snapshot["scene_id"]
        scene = SceneView(snapshot, args.asset_root or args.snapshot.resolve().parent)
        config = load_json_config(args.config)
        policy = ActionPolicy(**config["policy"])
        if args.action_mode == "part":
            if args.backend == 'florence':
                from ..scene.florence import FlorencePartGrounder

                values = config["florence"]
                backend = f"florence/{values['model_id']}"
                grounder = FlorencePartGrounder(values, args.model_path)
            else:
                from ..annotations.vlm_client import VlmClient, vlm_client_config_from_environment

                if args.model_path is not None:
                    raise ValueError("--model-path requires --backend florence")
                load_project_environment()
                values = config["vlm"]
                client_config = vlm_client_config_from_environment(values, "ESPADA_ACTION_VLM")
                backend = f"vlm/{client_config.model_names[0]}"
                prompt = (args.config.parent / values["prompt"]).read_text(encoding="utf-8")
                grounder = VlmPartGrounder(VlmClient(client_config), prompt, values.get("revision"))
            result, overlay = localize_part(scene, args.object, args.query, grounder, policy)
            path = export_action(args.output, result, overlay)
        else:
            result, overlay, masks = placement_regions(
                scene, args.surface, [tuple(constraint) for constraint in args.relative],
                footprint_px=args.footprint_px, size_mm=args.size_mm,
                mm_per_pixel=args.mm_per_pixel, policy=policy,
            )
            path = export_action(args.output, result, overlay, masks)
    except ImportError as error:
        print(
            f'scene={scene_id} stage=action.{args.action_mode} backend={backend} '
            f'ImportError: {error}. Install the dependencies for the selected action backend to retry.',
            file=sys.stderr,
        )
        return 2
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        print(
            f"scene={scene_id} stage=action.{args.action_mode} backend={backend} "
            f"{type(error).__name__}: {error}. Retry after correcting the input or backend.",
            file=sys.stderr,
        )
        return 2
    print(path)
    return 0
