"""Pair all Study 4 policies by clip, from the first policy to the second.

Each family contributes ten clips from one recording. Counts describe clips.
For pooled rows only, the descriptive two-sided exact sign test uses the signs
of the three recording-level net changes, discarding ties. No p-value is
defined when all recordings tie. Comparisons share clips and model responses.
"""
import argparse
import csv
from itertools import combinations
from math import comb
from pathlib import Path

POLICIES = ("medium", "high", "max", "medium_router", "high_router", "local")


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def compare(tables):
    clips = {}
    for row in rows(tables / "inference/exp4.csv"):
        record = clips.setdefault(row["id"], {})
        method = row["method"]
        if method in record or (row["task"], row["strict"]) not in {
            ("0", "0"), ("1", "0"), ("1", "1")
        }:
            raise ValueError(f"Invalid paired outcome for {row['id']} {method}")
        record[method] = row
    if len(clips) != 30 or any(set(r) != set(POLICIES) for r in clips.values()):
        raise ValueError("Expected the same six policies on each of 30 clips")

    source = {r["id"]: r["url"] for r in rows(tables / "scale/screening.csv")}
    category = {r["id"]: r["category"] for r in rows(tables / "scale/episodes.csv")}
    families = {}
    for clip in sorted(clips):
        families.setdefault(category[clip], []).append(clip)
    if (len(families) != 3 or len({source[c] for c in clips}) != 3 or
            any(len(ids) != 10 or len({source[c] for c in ids}) != 1
                for ids in families.values())):
        raise ValueError("Expected three recordings, one per ten-clip family")

    for first, second in combinations(POLICIES, 2):
        for metric in ("task", "strict"):
            before = {c for c in clips if clips[c][first][metric] == "1"}
            after = {c for c in clips if clips[c][second][metric] == "1"}
            positive = negative = 0
            for family, ids in {**families, "all": list(clips)}.items():
                a, b = before.intersection(ids), after.intersection(ids)
                net = len(b) - len(a)
                p = ""
                if family != "all":
                    positive += int(net > 0)
                    negative += int(net < 0)
                elif positive + negative:
                    n = positive + negative
                    tail = sum(comb(n, i) for i in range(min(positive, negative) + 1))
                    p = min(1.0, 2 * tail / 2**n)
                yield dict(first=first, second=second, outcome=metric, family=family,
                           recordings=len({source[c] for c in ids}), clips=len(ids),
                           first_pass=len(a), second_pass=len(b), gains=len(b-a),
                           losses=len(a-b), net=net, delta_pp=round(100*net/len(ids), 4),
                           recording_sign_p_descriptive=p,
                           gained_ids="|".join(sorted(b-a)), lost_ids="|".join(sorted(a-b)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    data = list(compare(args.tables))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "paired.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    print(f"{len(data)} paired summaries written to {args.out / 'paired.csv'}")
