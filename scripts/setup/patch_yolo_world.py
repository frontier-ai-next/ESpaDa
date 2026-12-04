"""Applies validated compatibility repairs to the YOLO-World checkout."""

from __future__ import annotations

import sys
from pathlib import Path


BROKEN_REPARAMETERIZE = (
    "        self.text_feats, None = self.backbone.forward_text(texts)"
)
FIXED_REPARAMETERIZE = (
    "        self.text_feats, _ = self.backbone.forward_text(texts)"
)


def patch_yolo_world_source(path: Path) -> bool:
    """Repairs the known invalid reparameterize assignment and validates syntax."""

    content = path.read_text(encoding="utf-8")
    broken_count = content.count(BROKEN_REPARAMETERIZE)
    fixed_count = content.count(FIXED_REPARAMETERIZE)
    if broken_count == 1 and fixed_count == 0:
        updated = content.replace(BROKEN_REPARAMETERIZE, FIXED_REPARAMETERIZE)
        changed = True
    elif broken_count == 0 and fixed_count == 1:
        updated = content
        changed = False
    else:
        raise RuntimeError(
            "YOLO-World source does not contain exactly one known broken or "
            "fixed reparameterize assignment"
        )

    compile(updated, path.as_posix(), "exec")
    if changed:
        path.write_text(updated, encoding="utf-8")
    return changed


def main(arguments: list[str] | None = None) -> int:
    """Applies the YOLO-World source repair from the command line."""

    values = sys.argv[1:] if arguments is None else arguments
    if len(values) != 1:
        raise ValueError("expected one YOLO-World source path")
    changed = patch_yolo_world_source(Path(values[0]))
    print("YOLO-World source patched." if changed else "YOLO-World source already patched.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
