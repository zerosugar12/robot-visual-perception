#!/usr/bin/env python3
"""Build a query-level visual-grounding annotation file from captured Gazebo frames."""
import argparse
import json
from pathlib import Path

# (frame id, target query, query type, expected object model)
QUERY_PLAN = [
    ("coffee_table_near", "can", "category", "coke_can"),
    ("coffee_table_near", "red can", "attribute", "coke_can"),
    ("coffee_table_near", "remote control", "category", "tv_remote"),
    ("coffee_table_near", "apple", "negative", "green_apple"),
    ("coffee_table_far", "can", "category", "coke_can"),
    ("coffee_table_far", "remote control", "category", "tv_remote"),
    ("coffee_table_far", "blue can", "negative", "blue_can"),
    ("coffee_table_oblique", "red can", "attribute", "coke_can"),
    ("coffee_table_oblique", "remote control", "category", "tv_remote"),
    ("coffee_table_oblique", "banana", "negative", "banana"),
    ("dining_table_near", "apple", "category", "green_apple"),
    ("dining_table_near", "green apple", "attribute", "green_apple"),
    ("dining_table_near", "yellow mug", "attribute", "yellow_mug"),
    ("dining_table_near", "remote control", "negative", "tv_remote"),
    ("dining_table_far", "apple", "category", "green_apple"),
    ("dining_table_far", "mug", "category", "yellow_mug"),
    ("dining_table_far", "book", "negative", "purple_book"),
    ("dining_table_oblique", "green apple", "attribute", "green_apple"),
    ("dining_table_oblique", "yellow mug", "attribute", "yellow_mug"),
    ("dining_table_oblique", "laptop", "negative", "laptop"),
    ("kitchen_counter_near", "bottle", "category", "water_bottle"),
    ("kitchen_counter_near", "water bottle", "attribute", "water_bottle"),
    ("kitchen_counter_near", "blue can", "attribute", "blue_can"),
    ("kitchen_counter_near", "red can", "negative", "coke_can"),
    ("kitchen_counter_far", "bottle", "category", "water_bottle"),
    ("kitchen_counter_far", "can", "category", "blue_can"),
    ("kitchen_counter_far", "apple", "negative", "green_apple"),
    ("counter_left", "water bottle", "attribute", "water_bottle"),
    ("counter_left", "blue can", "attribute", "blue_can"),
    ("counter_left", "red can", "negative", "coke_can"),
    ("desk_near", "book", "category", "purple_book"),
    ("desk_near", "purple book", "attribute", "purple_book"),
    ("desk_near", "tissue box", "category", "tissue_box"),
    ("desk_near", "can", "negative", "coke_can"),
    ("desk_far", "book", "category", "purple_book"),
    ("desk_far", "tissue box", "category", "tissue_box"),
    ("desk_far", "mug", "negative", "yellow_mug"),
    ("desk_oblique", "purple book", "attribute", "purple_book"),
    ("desk_oblique", "tissue box", "category", "tissue_box"),
    ("desk_oblique", "banana", "negative", "banana"),
    ("shelves", "can", "negative", "blue_can"),
    ("armchairs", "apple", "negative", "green_apple"),
    ("bed", "mug", "negative", "yellow_mug"),
    ("cabinet", "book", "negative", "purple_book"),
    # Spatial-relation queries test the full grounding pipeline, not just target detection.
    ("coffee_table_near", "can next to the remote control", "category", "coke_can"),
    ("dining_table_near", "mug next to the apple", "category", "yellow_mug"),
    ("kitchen_counter_near", "bottle next to the can", "category", "water_bottle"),
    ("desk_near", "book beside the tissue box", "category", "purple_book"),
]
RELATIONS = {
    "can next to the remote control": ("can", ["remote control"], "next to", "coke_can"),
    "mug next to the apple": ("mug", ["apple"], "next to", "yellow_mug"),
    "bottle next to the can": ("bottle", ["can"], "next to", "water_bottle"),
    "book beside the tissue box": ("book", ["tissue box"], "beside", "purple_book"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    capture = json.loads((args.dataset / "capture.json").read_text())
    objects = {v["object"]: v for v in capture["objects"].values()}
    frames = {f["id"]: f for f in capture["frames"]}
    queries = []
    for index, (frame_id, text, query_type, expected_object) in enumerate(QUERY_PLAN, 1):
        frame = frames[frame_id]
        visible = {b["object"]: b for b in frame["gt_boxes"]}
        if text in RELATIONS:
            target, references, relation, expected_object = RELATIONS[text]
            query_type = "relation"
        else:
            target, references, relation = text, [], ""
        box = visible.get(expected_object)
        # Ignore tiny background objects as positive targets; they are too small for stable evaluation.
        if box and (box["bbox"][2] - box["bbox"][0]) * (box["bbox"][3] - box["bbox"][1]) < 120:
            box = None
        expected = box is not None and query_type != "negative"
        entry = {
            "id": f"q{index:03d}",
            "frame": frame_id,
            "query": text,
            "target": target,
            "references": references,
            "relation": relation,
            "selector": "",
            "query_type": query_type,
            "expected": expected,
            "expected_object": expected_object if expected else None,
        }
        if expected:
            entry["gt_bbox"] = [round(v, 3) for v in box["bbox"]]
            entry["gt_point"] = objects[expected_object]["position"]
        queries.append(entry)
    annotations = {
        "dataset": capture["name"],
        "description": capture["description"],
        "frames": capture["frames"],
        "objects": capture["objects"],
        "queries": queries,
    }
    out = args.dataset / "annotations.json"
    out.write_text(json.dumps(annotations, indent=2))
    positives = sum(1 for q in queries if q["expected"])
    print(f"Wrote {out} with {len(queries)} queries ({positives} positive, {len(queries)-positives} negative)")
    from collections import Counter
    print(Counter(q["query_type"] for q in queries))


if __name__ == "__main__":
    main()
