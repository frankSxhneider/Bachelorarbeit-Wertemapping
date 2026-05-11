"""
Model conversion — transforms the PySpark MLlib GBT model (Parquet/Spark ML
format) into a self-contained JSON artefact for pure-Python inference without
a JVM dependency (Sec. 4.3).

Reads the VectorAssembler metadata, tree weights, node structure, and MLflow
metadata from the Spark ML model directory and writes a single JSON file
containing all information needed for inference.
"""

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE / "resources" / "model" / "sparkml"
OUT_FILE = BASE / "resources" / "model.json"

try:
    import pandas as pd
except ImportError:
    sys.exit("Install dependencies first:  pip install pyarrow pandas pyyaml")

try:
    import yaml
except ImportError:
    sys.exit("Install pyyaml:  pip install pyyaml")


# ── 1. VectorAssembler metadata → feature column order ──────────────────

stages_dir = MODEL_DIR / "stages"
va_stage_dirs = sorted(stages_dir.glob("0_VectorAssembler_*"))
gbt_stage_dirs = sorted(stages_dir.glob("1_GBTClassifier_*"))

if not va_stage_dirs:
    sys.exit(f"No VectorAssembler stage directory found in {stages_dir}")
if not gbt_stage_dirs:
    sys.exit(f"No GBTClassifier stage directory found in {stages_dir}")

va_stage_dir = va_stage_dirs[0]
gbt_stage_dir = gbt_stage_dirs[0]
print(f"VectorAssembler stage: {va_stage_dir.name}")
print(f"GBTClassifier stage:   {gbt_stage_dir.name}")

va_meta_file = va_stage_dir / "metadata" / "part-00000"
va_meta = json.loads(va_meta_file.read_text(encoding="utf-8"))
input_cols = va_meta["paramMap"]["inputCols"]
print(f"VectorAssembler inputCols ({len(input_cols)}): {input_cols}")


# ── 2. GBT tree weights ──────────────────────────────────────────────────
# treesMetadata schema: treeID | metadata | weights  (one row per tree)

trees_meta_dir = gbt_stage_dir / "treesMetadata"
trees_meta_files = sorted(trees_meta_dir.glob("part-*.parquet"))
if not trees_meta_files:
    sys.exit(f"No treesMetadata Parquet found in {trees_meta_dir}")

tm_df = pd.concat(
    [pd.read_parquet(f) for f in trees_meta_files], ignore_index=True
)
tm_df = tm_df.sort_values("treeID").reset_index(drop=True)
# column is "weights" (plural)
weights = {int(row["treeID"]): float(row["weights"]) for _, row in tm_df.iterrows()}
print(f"Found {len(weights)} trees, first weights: {list(weights.values())[:5]} …")


# ── 3. GBT tree node data ────────────────────────────────────────────────
# data schema: treeID | nodeData   (one row per NODE, not per tree)
# nodeData is a dict: id, prediction, leftChild, rightChild, split
# split: featureIndex, leftCategoriesOrThreshold (array), numCategories

data_dir = gbt_stage_dir / "data"
data_files = sorted(data_dir.glob("part-*.parquet"))
if not data_files:
    sys.exit(f"No data Parquet found in {data_dir}")

data_df = pd.concat(
    [pd.read_parquet(f) for f in data_files], ignore_index=True
)
print(f"Read {len(data_df)} node rows from Parquet")


def _convert_node(node: dict) -> dict:
    """Convert one Parquet nodeData struct to a JSON-serialisable dict."""
    split = None
    if node["leftChild"] != -1 and node.get("split") is not None:
        s = node["split"]
        feat_idx = int(s["featureIndex"])
        num_cat = int(s["numCategories"])
        thresholds = [float(x) for x in s["leftCategoriesOrThreshold"]]
        if num_cat == -1:
            # Continuous split: go left if feature <= threshold
            split = {"featureIndex": feat_idx, "threshold": thresholds[0]}
        else:
            # Categorical split: go left if feature index in categories
            split = {
                "featureIndex": feat_idx,
                "leftCategories": thresholds,
            }
    return {
        "id": int(node["id"]),
        "prediction": float(node["prediction"]),
        "leftChild": int(node["leftChild"]),
        "rightChild": int(node["rightChild"]),
        "split": split,
    }


# Group nodes by treeID
trees_nodes: dict = {}
for _, row in data_df.iterrows():
    tree_id = int(row["treeID"])
    node = _convert_node(row["nodeData"])
    trees_nodes.setdefault(tree_id, {})[node["id"]] = node

trees = [
    {
        "treeID": tree_id,
        "weight": weights[tree_id],
        "nodes": nodes,
    }
    for tree_id, nodes in sorted(trees_nodes.items())
]

total_nodes = sum(len(t["nodes"]) for t in trees)
print(f"Converted {len(trees)} trees, {total_nodes} total nodes")


# ── 4. GBT classifier metadata ───────────────────────────────────────────

gbt_meta_file = gbt_stage_dir / "metadata" / "part-00000"
gbt_meta = json.loads(gbt_meta_file.read_text(encoding="utf-8"))
num_classes = gbt_meta.get("numClasses", 2)
print(f"GBT metadata: numTrees={len(trees)}, numClasses={num_classes}")


# ── 5. MLflow model metadata ─────────────────────────────────────────────

mlmodel_path = BASE / "resources" / "model" / "MLmodel"
with open(mlmodel_path, encoding="utf-8") as fh:
    mlmodel = yaml.safe_load(fh)
model_uuid = mlmodel.get("model_uuid", "unknown")
utc_created = mlmodel.get("utc_time_created", "unknown")
pyspark_version = mlmodel["flavors"]["spark"]["pyspark_version"]


# ── 6. Assemble & write output JSON ─────────────────────────────────────

out = {
    "model_uuid": model_uuid,
    "utc_time_created": utc_created,
    "pyspark_version": pyspark_version,
    "num_classes": num_classes,
    "input_cols": input_cols,
    "trees": trees,
}

OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
with open(OUT_FILE, "w", encoding="utf-8") as fh:
    json.dump(out, fh, separators=(",", ":"))

size_kb = OUT_FILE.stat().st_size / 1024
print(f"\n✅  Written to {OUT_FILE}  ({size_kb:.1f} KB)")
