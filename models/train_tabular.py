import pandas as pd
import json
import xgboost as xgb
from pathlib import Path

# Load metadata
meta = pd.read_csv("data/labelled/metadata.csv")


def extract_features(dom_json_path: str):
    p = Path(dom_json_path)
    with p.open("r", encoding="utf-8") as f:
        dom = json.load(f)

    return {
        "interactive_count": dom.get("interactive_count", 0),
        "images_count": dom.get("images_count", 0),
        "imagesWithoutAlt": dom.get("imagesWithoutAlt", 0),
        "linksWithoutText": dom.get("accessibility", {}).get("linksWithoutText", 0),
        "wordCount": dom.get("textDensity", {}).get("wordCount", 0),
    }


X, y = [], []
for _, row in meta.iterrows():
    feats = extract_features(row["dom_json"])
    X.append(list(feats.values()))
    y.append(float(row["usability_score"]))

dtrain = xgb.DMatrix(X, label=y)
params = {"objective": "reg:squarederror", "eval_metric": "rmse"}
bst = xgb.train(params, dtrain, num_boost_round=50)
bst.save_model("models/xgb_dom.json")

print("✅ DOM model saved at models/xgb_dom.json")
