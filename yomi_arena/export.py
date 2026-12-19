"""対戦結果を集計し、順位表と配布用の ZIP を書き出す。"""
import statistics
import zipfile
from collections import Counter, defaultdict
from importlib.resources import files

from .io import atomic, dump, save, write_rows
from .matching import DIVISIONS
from .rating import fit, tally
from .report import render

RESULT_FILES = ("results.zip", "index.html", "summary.json", "results.jsonl")
RESULT_FIELDS = {"id", "card_id", "division", "readers", "shard", "row_group", "row_in_group", "doc_id",
                 "start", "end", "text", "sha256", "source_url", "has_url", "judge", "order", "readings", "winner",
                 "reason", "model_version"}


def summarize(records):
    pair_fields = ("left", "draw", "identical", "right", "unjudged")
    scores = {}
    tally(records, scores)
    summary = {}
    for division in DIVISIONS:
        group = [r for r in records if r["division"] == division]
        if not group:
            continue
        pairs = scores[division]
        readings = defaultdict(list)
        reasons = Counter(row["reason"] for row in group)
        for row in group:
            for name, pred in row["predictions"].items():
                readings[name].append(pred)
        names = sorted({name for pair in pairs for name in pair})
        ratings, standard_errors, los = fit(names, pairs)
        lengths = [len(r["text"]) for r in group]
        summary[division] = dict(
            n=len(group), mean_chars=statistics.mean(lengths), median_chars=statistics.median(lengths),
            url_count=sum(r["has_url"] for r in group),
            reasons=dict(reasons), ratings=ratings, standard_errors=standard_errors, los=los,
            mean_ms={n: statistics.mean(p["ms"] for p in readings[n]) for n in names},
            mean_cpu_ms={n: statistics.mean(p["cpu_ms"] for p in readings[n]) for n in names},
            pairs=[dict(readers=list(pair), **{k: c[k] for k in pair_fields})
                   for pair, c in sorted(pairs.items())])
    return summary


def public_record(row):
    result = {k: v for k, v in row.items() if k in RESULT_FIELDS}
    predictions = {}
    for name in row["readers"]:
        pred = row["predictions"][name]
        predictions[name] = {k: pred[k] for k in ("raw", "normalized", "ms", "cpu_ms")}
        if pred.get("omitted"):
            predictions[name]["omitted"] = pred["omitted"]
    result["predictions"] = predictions
    return result


def export(work, records, state, plans, reason, *, evaluated_on, token_usage):
    stats = summarize(records)
    save(work / "summary.json", stats)
    write_rows(work / "results.jsonl", records)
    settings = state["settings"]
    with atomic(work / "index.html") as f:
        f.write(render(stats, [p["environment"] for p in plans], records, evaluated_on=evaluated_on,
                       settings=settings, token_usage=token_usage, git_revision=state["git_revision"]))
    manifest = dict(**state["sampling"], **settings, evaluated_on=evaluated_on, git_revision=state["git_revision"],
                    rounds=len(plans), stop_reason=reason,
                    shard_count=len({row["shard"] for row in records}),
                    offsets="Unicode code points, zero-based, end exclusive",
                    readings=("Each interval uses offsets in text. A is the reading from order[0], B from order[1]. "
                              "If a marker occurs in the source, add # inside both delimiters until both are unique to the annotation."),
                    interval_packages=state["interval_packages"],
                    rating="fractional Bradley-Terry, independent N(0, 4) log strengths, mean Elo 1500",
                    **state["request"], token_usage=token_usage)
    with atomic(work / "results.zip", "wb") as f, zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED) as z:
        def add(name, data):
            # 同じデータを何度書き出しても同じ ZIP になるよう、タイムスタンプを固定する。
            entry = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            z.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED)
        add("manifest.json", dump(manifest))
        add("DATA-NOTICE.md", files("yomi_arena").joinpath("DATA-NOTICE.md").read_bytes())
        add("cards.json", dump(plans) + "\n")
        add("summary.json", (work / "summary.json").read_bytes())
        add("results.jsonl", "".join(dump(public_record(r)) + "\n" for r in records))
