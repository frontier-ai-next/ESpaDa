# Executable scene queries

Provide the path returned by `scene head`, a list of QuerySpec objects, and a
destination. The export can be repeated after an edit using the new revision.

```sh
python -m espada_pipeline query data/state/scenes/REVISION.json queries.json strict.json
```

A query file can contain:

```json
[
  {
    "operator": "localize",
    "scope": {"kind": "objects", "object_ids": ["cup_0"]},
    "targets": ["cup_0"],
    "requires": ["box"],
    "formats": ["box", "point", "mask"]
  },
  {
    "operator": "relation",
    "scope": {"kind": "objects", "object_ids": ["cup_0", "bowl_0"]},
    "targets": ["cup_0"],
    "predicate": "left_of",
    "anchor": "bowl_0",
    "frame": "image"
  }
]
```

Operators include `localize`, `attribute` (with `key`), `relation`,
`compare` (with two compatible scalar `fact_ids`), `select`,
`select_unique`, and `count`. Select and count use either an attribute
condition (`key`, `expected`) or a relation (`predicate`, `anchor`, optional
`frame`). A pixel region is a half-open rectangle `[x1,y1,x2,y2]` applied to
candidate centers. Exact count and uniqueness over a frame or region require
an explicit coverage basis. A potentially matching object with unknown
position leaves the region result unresolved. A relation's anchor identifies
the reference object. Selection and counting exclude it from the candidate
set even when the scope includes it.

For a comparison, the two fact IDs identify its operands. For a relation or
attribute, supplied fact IDs verify that the evidence belongs to the query.
The executor also considers matching conflicting evidence. Inverting the
object order for a known directional predicate uses its inverse relation.
An attribute marked unknown or contradicted cannot establish a positive
answer. A more recent explicit review replaces the prior reviewed value.

The generated examples include evidence and a revision. Refusals include
reasons, including when none of the requested answer formats are available.
Localization geometry identifies the image frame and pixel units. Strict
language is rendered from the query itself. Free-language VLM and judge
outputs are archived separately.

Queries read the head revision supplied by the caller. A label, attribute,
box, or relation correction appears in a new export from that head. Historical
exports retain their revision. A relationship correction with status opposite
to an existing observation results in a conflict, visible in the evidence.
