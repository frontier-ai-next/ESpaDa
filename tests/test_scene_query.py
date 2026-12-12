from dataclasses import asdict, replace
from pathlib import Path
import tempfile
import unittest

from espada_pipeline.scene.inventory import Evidence, QueryScope, Status, build_inventory
from espada_pipeline.scene.query import QuerySpec, execute, export_queries
from espada_pipeline.scene.store import SceneStore


def scene_objects(ids=("a", "b", "c")):
    inventory = build_inventory([100, 100], [
        {"object_id": ident, "label": "cup", "bbox_xyxy": [n*20, 0, n*20 + 5, 5]}
        for n, ident in enumerate(ids)
    ], {}, {}, source="fixture", version="a")
    first, second, _ = inventory["objects"]
    first["attributes"]["color"] = "blue"
    second["attributes"]["color"] = "red"
    return {"inventory": inventory, "facts": []}


class QueryTests(unittest.TestCase):
    def test_unknown_competes_and_verified_negative_excludes(self):
        scene = scene_objects()
        query = QuerySpec("select_unique", QueryScope("objects", ("a", "b", "c")),
                          key="color", expected="blue")
        self.assertEqual(execute(scene, query).status, "unknown")
        scene["inventory"]["objects"][2]["attributes"]["color"] = "green"
        result = execute(scene, query)
        self.assertEqual(result.status, "supported")
        self.assertEqual(result.object_ids, ("a",))
        self.assertEqual({n["object_id"] for n in result.negative_options}, {"b", "c"})
        scene["inventory"]["objects"][2]["attributes"]["color"] = "blue"
        self.assertEqual(execute(scene, query).status, "ambiguous")

    def test_order_and_id_do_not_change_semantics(self):
        base = scene_objects()
        renamed = scene_objects(("p", "m", "n"))
        renamed["inventory"]["objects"].reverse()
        first = QuerySpec("select_unique", QueryScope("objects", ("a", "b")),
                          key="color", expected="blue")
        second = replace(first, scope=QueryScope("objects", ("m", "p")))
        self.assertEqual(execute(base, first).value, execute(renamed, second).value)

    def test_compares_compatible_units_without_converting_relative_depth(self):
        scene = scene_objects()
        first = Evidence('f1', ('a', 'b'), 'distance', 'camera_opencv', 'm',
                         'fixture', '1', 'calibrated', Status.SUPPORTED, 0.1)
        second = replace(first, id='f2', object_ids=('b', 'c'), units='cm', value=10)
        scene['facts'] = [asdict(first), asdict(second)]
        query = QuerySpec('compare', QueryScope('objects', ('a', 'b', 'c')),
                          fact_ids=('f1', 'f2'))
        self.assertEqual(execute(scene, query).value, 'equal')
        scene['facts'][1] = asdict(replace(second, frame='camera_relative', units='rank'))
        with self.assertRaisesRegex(ValueError, 'incompatible'):
            execute(scene, query)

    def test_pinned_relation_keeps_conflicting_and_inverse_evidence(self):
        scene = scene_objects()
        direct = Evidence("direct", ("a", "b"), "left_of", "image", "unitless",
                          "geometry", "1", "visible centers", Status.SUPPORTED)
        inverse = replace(direct, id="inverse", object_ids=("b", "a"), predicate="right_of")
        conflict = replace(inverse, id="conflict", status=Status.CONTRADICTED, source="review")
        wrong_pair = replace(direct, id="wrong_pair", object_ids=("a", "c"))
        query = QuerySpec("relation", QueryScope("objects", ("a", "b")),
                          targets=("a",), anchor="b", predicate="left_of",
                          frame="image", fact_ids=("inverse",))
        scene["facts"] = [asdict(inverse)]
        self.assertEqual(execute(scene, query).value, True)
        scene["facts"] = [asdict(fact) for fact in (direct, inverse, conflict, wrong_pair)]
        result = execute(scene, query)
        self.assertEqual(result.status, "ambiguous")
        self.assertEqual({fact["id"] for fact in result.evidence}, {"direct", "inverse", "conflict"})
        with self.assertRaisesRegex(ValueError, "does not match"):
            execute(scene, replace(query, fact_ids=("wrong_pair",)))

    def test_attribute_status_and_review_precedence(self):
        scene = scene_objects()
        fact = Evidence("f", ("a",), "attribute:color", "semantic", "unitless",
                        "annotation", "1", "recorded color", Status.UNKNOWN, "blue")
        query = QuerySpec("attribute", QueryScope("objects", ("a",)), targets=("a",),
                          key="color")
        scene["facts"] = [asdict(fact)]
        self.assertEqual(execute(scene, query).status, "unknown")
        scene["facts"] = [asdict(replace(fact, status=Status.CONTRADICTED))]
        self.assertEqual(execute(scene, query).status, "unknown")
        blue = replace(fact, status=Status.SUPPORTED)
        red = replace(blue, id="f2", value="red")
        scene["facts"] = [asdict(blue), asdict(red)]
        self.assertEqual(execute(scene, query).status, "ambiguous")
        review = replace(blue, id="review", source="review", value="green")
        scene["facts"] += [asdict(review)]
        self.assertEqual(execute(scene, query).value, "green")
        scene["facts"] += [asdict(replace(review, id="review2", value=" Unknown "))]
        self.assertEqual(execute(scene, query).status, "unknown")
        scene["facts"] += [asdict(review)]
        self.assertEqual(execute(scene, query).value, "green")

    def test_region_count_refuses_matching_candidate_without_position(self):
        scene = scene_objects()
        scene["inventory"]["objects"][2]["bbox"] = None
        query = QuerySpec(
            "count", QueryScope("region", region=(0, 0, 10, 10), complete=True,
                                basis="region reviewed"),
            key="label", expected="cup",
        )
        self.assertEqual(execute(scene, query).status, "unknown")
        scene["inventory"]["objects"][2]["label"] = "bowl"
        self.assertEqual(execute(scene, query).value, 1)

    def test_compare_refuses_conflicting_measurements_of_the_same_quantity(self):
        scene = scene_objects()
        left = Evidence("left", ("a", "b"), "distance", "camera_opencv", "m",
                        "measurement", "1", "calibrated", Status.SUPPORTED, 0.1)
        right = replace(left, id="right", object_ids=("b", "c"), value=0.2)
        conflict = replace(left, id="other", units="cm", value=12)
        scene["facts"] = [asdict(fact) for fact in (left, right, conflict)]
        query = QuerySpec("compare", QueryScope("objects", ("a", "b", "c")),
                          fact_ids=("left", "right"))
        result = execute(scene, query)
        self.assertEqual(result.status, "ambiguous")
        self.assertIn("other", {fact["id"] for fact in result.evidence})

    def test_export_binds_pixel_evidence_and_reports_unavailable_format(self):
        scene = scene_objects()
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            image = root / "input.png"
            image.write_bytes(b"fixture")
            snapshot = SceneStore(root / "store").publish(
                "scene", image, scene["inventory"], root,
            )
            scope = QueryScope("objects", ("a",))
            localization = QuerySpec("localize", scope, targets=("a",), formats=("box",))
            missing_mask = replace(localization, formats=("mask",))
            label = QuerySpec("attribute", scope, targets=("a",), key="label", formats=("text",))
            output = export_queries(snapshot, [localization, missing_mask, label], root / "export.json")
        bbox, label = output["examples"]
        self.assertEqual(bbox["answer"][0]["bbox_2d"], [0, 0, 5, 5])
        fact = bbox["execution"]["evidence"][0]
        self.assertEqual((fact["frame"], fact["units"]), ("image", "px"))
        self.assertEqual(label["answer"], "cup")
        self.assertNotIn("cup", label["question"])
        self.assertEqual(output["refused"][0]["result"]["status"], "unknown")
        self.assertIn("formats are unavailable", output["refused"][0]["result"]["reason"])

    def test_coverage_duplicate_identity_and_stale_references(self):
        scene = scene_objects()
        count = QuerySpec("count", QueryScope("objects", ("a", "b")),
                          key="label", expected="cup")
        self.assertEqual(execute(scene, count).value, 2)
        self.assertEqual(execute(scene, replace(count, scope=QueryScope("frame"))).status, "unknown")
        scene["inventory"]["objects"][0]["possible_duplicates"] = ["b"]
        self.assertEqual(execute(scene, count).status, "ambiguous")
        with self.assertRaisesRegex(ValueError, "superseded"):
            execute(scene, replace(count, fact_ids=("removed",)))
        no_contact = QuerySpec("relation", count.scope, targets=("a",),
                               anchor="b", predicate="touching")
        self.assertEqual(execute(scene, no_contact).status, "unknown")
