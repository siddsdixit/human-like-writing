"""Compare v8 generations with their matched human references by stylometry."""
import json
from pathlib import Path
from statistics import mean
from human_like_writing.evaluate import FEATURE_NAMES, reference_stats, z_scores

RESULTS = Path("results")
TRUNCATE_WORDS = 100


def trunc(text):
    return " ".join(text.split()[:TRUNCATE_WORDS])


def main():
    paths = sorted(RESULTS.glob("v8_*_v8_eval.json"))
    records = []
    for path in paths:
        data = json.loads(path.read_text())
        human = [trunc(x["human_reference"]) for x in data["samples"]]
        stats = reference_stats(human)
        informative = [n for n in FEATURE_NAMES if stats[n]["informative"]]
        overlaps, abs_zs = [], []
        for x in data["samples"]:
            z = z_scores(trunc(x["generated"]), stats)
            values = [abs(z[n]) for n in informative]
            overlaps.append(sum(v <= 1.0 for v in values))
            abs_zs.extend(values)
        records.append({
            "tag": data["summary"]["tag"],
            "samples": len(data["samples"]),
            "truncate_words": TRUNCATE_WORDS,
            "informative_features": informative,
            "mean_feature_overlap_within_1sd": mean(overlaps),
            "max_feature_overlap": len(informative),
            "mean_absolute_z": mean(abs_zs),
        })
    out = {"method": "Lightweight stylometry against the matched 24 human references; lower mean_absolute_z and higher overlap are closer.", "records": records}
    (RESULTS / "v8_stylometry.json").write_text(json.dumps(out, indent=2) + "\n")
    for r in records:
        print(f"{r['tag']}: overlap={r['mean_feature_overlap_within_1sd']:.2f}/{r['max_feature_overlap']} mean_abs_z={r['mean_absolute_z']:.3f}")

if __name__ == "__main__":
    main()
