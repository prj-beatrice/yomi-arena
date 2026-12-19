import html
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from importlib.resources import files

from markdown_it import MarkdownIt

from .io import dump
from .judge import interval_scores, marked_text
from .rating import rating_order
from .readers import reader_module

DIVISION_LABELS = {"kanji": "漢字・かな", "open": "文字種不問"}
Z_95 = statistics.NormalDist().inv_cdf(0.975)


def table_row(values):
    cells = "".join(f"<td>{html.escape(str(value))}</td>" for value in values)
    return f"<tr>{cells}</tr>"


def table(kind, column_html, rows):
    headings = "".join(f'<th scope="col">{col}</th>' for col in column_html)
    return (f'<div class="scroll"><table class="{kind}"><thead lang="en"><tr>{headings}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def division_section(heading, label, content):
    return (f'<section class="division"><{heading}><span>{label}</span></{heading}>'
            f'<div class="division-body">{content}</div></section>')


def ranked_readers(stats):
    ratings = stats["ratings"]
    ranks, first_at_rating = {}, {}
    for i, name in enumerate(rating_order(stats["mean_ms"], ratings), 1):
        ranks[name] = first_at_rating.setdefault(round(ratings[name]), i) if name in ratings else "—"
    return ranks


def config_name(label):
    name, sep, variant = html.escape(label).partition(" (")
    if not sep:
        return name
    return f'<span>{name}</span> <span class="variant">({variant}</span>'


def rating_range(stats):
    """部門内の信頼区間の両端に余白を取り、目盛りを 10 点単位に丸める。"""
    low = high = 1500
    for name, value in stats["ratings"].items():
        half = Z_95 * stats["standard_errors"].get(name, 0)
        low = min(low, value - half)
        high = max(high, value + half)
    margin = max(1, (high - low) * .02)
    return 10 * math.floor((low - margin) / 10), 10 * math.ceil((high + margin) / 10)


def rating_cells(config, value, se, scale):
    if value is None:
        return f"<td>{config}</td><td>—</td>"
    low, high = scale
    unit = 100 / (high - low)
    center = (value - low) * unit
    style = f"--center:{center:.3f}%"
    ci = ""
    if se is not None:
        half = Z_95 * se
        style += f";--ci-width:{2 * half * unit:.3f}%"
        ci = f"±{half:.0f}"
    return (f'<td><span class="rating-plot" style="{style}"></span>{config}</td>'
            f'<td class="estimate"><b>{round(value)}</b> <small>{ci}</small></td>')


def ranking(stats, labels):
    scale = rating_range(stats)
    texts = Counter()
    for pair in stats["pairs"]:
        for name in pair["readers"]:
            texts[name] += pair["left"] + pair["draw"] + pair["right"]
    rows = []
    for name, rank in ranked_readers(stats).items():
        config = config_name(labels[name])
        cells = rating_cells(config, stats["ratings"].get(name), stats["standard_errors"].get(name), scale)
        los = stats["los"].get(name)
        probability = f"<span>{los:.1%}</span>" if los is not None else ""
        rows.append(f'<tr><td>{rank}</td>{cells}<td>{texts[name]}</td>'
                    f'<td>{stats["mean_ms"][name]:.3f}</td><td>{stats["mean_cpu_ms"][name]:.3f}</td>'
                    f'<td class="los">{probability}</td></tr>')
    headings = ("Rank", "Config", 'Rating <span class="ci-label">(95% CI)</span>', "Texts",
                "Wall time <small>(ms/text)</small>", "CPU time <small>(ms/text)</small>", "LOS")
    return table("ratings", headings, rows)


def crosstable(division, stats, labels, judged, rng):
    ranks = ranked_readers(stats)
    cells = {}
    data = []
    for i, pair in enumerate(stats["pairs"]):
        a, b = pair["readers"]
        records = judged.get((division, (a, b)))
        if records:
            pair_id = f"pair-{division}-{i}"
            payload = json.dumps(pair_data(records, rng), ensure_ascii=False, separators=(",", ":"))
            # 原文中の </script> などで JSON が途中で切れないようにする。
            payload = payload.replace("<", r"\u003c")
            data.append(f'<script type="application/json" id="{pair_id}">{payload}</script>')
        draws = pair["draw"]
        identical = pair["identical"]
        draw_result = f"={draws}({identical},{draws - identical})"
        if pair["unjudged"]:
            draw_result += f'U{pair["unjudged"]}'
        half = ".5" if draws % 2 else ""
        for row, col, wins, losses in ((a, b, pair["left"], pair["right"]), (b, a, pair["right"], pair["left"])):
            score = f"{wins + draws // 2}{half}&nbsp;−&nbsp;{losses + draws // 2}{half}"
            if records:
                title = f"{labels[row]} 対 {labels[col]}: {wins} 勝 {draws} 分 {losses} 敗の判定例"
                reverse = " data-reverse" if row == b else ""
                score = f'<button aria-label="{html.escape(title)}" data-pair="{pair_id}"{reverse}>{score}</button>'
            cells[row, col] = f'{score}<small class="result-detail">+{wins}-{losses}{draw_result}</small>'
    rows = []
    headers = []
    for name, rank in ranks.items():
        label = config_name(labels[name])
        headers.append(f'{rank} <small>{label}</small>')
        values = "".join(f"<td>{cells.get((name, other), '—')}</td>" for other in ranks)
        rows.append(f'<tr><td>{rank}</td><th scope="row">{label}</th>{values}</tr>')
    return table("crosstable", ["Rank", "Config", *headers], rows) + "".join(data)


def readings_in_pair_order(row):
    """審判への提示順にかかわらず、ペア内の順序に読みと判定をそろえる。"""
    readings = row["readings"]
    if row["order"][0] == row["readers"][0]:
        return readings
    swap = {"A": "B", "B": "A"}
    return [{**r, "A": r["B"], "B": r["A"], "verdict": swap.get(r["verdict"], r["verdict"])} for r in readings]


def judge_model(row):
    return row["model_version"] or row["judge"]


def pair_data(records, rng):
    judgments = [(row, readings_in_pair_order(row)) for row in records]
    counts = Counter(r["verdict"] for _, readings in judgments for r in readings)
    sample = rng.sample(judgments, min(10, len(judgments)))
    examples = []
    for row, readings in sorted(sample, key=lambda item: item[0]["id"]):
        examples.append(dict(
            id=row["id"], judge=judge_model(row), text=marked_text(row), url=row["source_url"],
            score=interval_scores(readings),
            readings=[[r["id"], r["A"], r["B"], r["verdict"]] for r in readings]))
    return dict(texts=len(records), intervals=counts.total(), counts=counts, examples=examples)


def version_rows(environments, labels):
    by_package = defaultdict(lambda: defaultdict(set))
    for env in environments:
        for reader, info in env["readers"].items():
            for name, version in info["packages"].items():
                if version:
                    by_package[name][version].add(labels[reader])
    rows = []
    for name, versions in sorted(by_package.items()):
        for version, used_by in versions.items():
            label = f"{name} · {', '.join(sorted(used_by))}" if len(versions) > 1 else name
            rows.append((label, version))
    return rows


def render(stats, environments, records, *, evaluated_on, settings, token_usage, git_revision=None):
    arena = settings["arena"]
    labels = {name: getattr(reader_module(name), "LABEL", name) for name in arena["readers"]}
    by_pair = defaultdict(list)
    judge_counts = Counter()
    for row in records:
        if row["reason"] == "judged":
            by_pair[row["division"], tuple(row["readers"])].append(row)
            judge_counts[judge_model(row)] += 1
    sections = [(d, label, stats[d]) for d, label in DIVISION_LABELS.items() if d in stats]
    assets = files("yomi_arena")
    style = assets.joinpath("report.css").read_text(encoding="utf-8")
    guide = assets.joinpath("EVALUATION.md").read_text(encoding="utf-8")
    day = html.escape(evaluated_on)
    parts = [f'''<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light dark"><title>Yomi Arena | 日本語読み推定の順位表</title>
<style>{style}</style></head><body><main>
<header class="mast"><h1>Yomi Arena</h1>
<p>評価日 <time datetime="{day}">{day}</time></p>
<details><summary>評価方法</summary><div class="explanation">
{MarkdownIt().render(guide)}
</div></details></header>''']
    for _, label, group in sections:
        content = ranking(group, labels)
        if not group["ratings"]:
            content = "<p>有効な対戦結果がないか、構成間の対戦が分断されているため、順位を推定できません。</p>" + content
        parts.append(division_section("h2", label, content))

    parts.append('''<section class="results" id="results"><div class="section-head"><h2>対戦成績</h2>
<details><summary>成績の読み方</summary><dl class="explanation">
<dt>7 − 6</dt><dd>勝ちを 1 点・引き分けを 0.5 点とした成績</dd>
<dt>+3-2=8(6,2)U1</dt><dd>3 勝 2 敗 8 分 (完全一致 6 件 · 同点 2 件) · 未判定 1 件</dd>
</dl></details></div>''')
    rng = random.Random(arena["seed"])
    for division, label, group in sections:
        content = crosstable(division, group, labels, by_pair, rng)
        parts.append(division_section("h3", label, content))
    info = footer(sections, judge_counts, environments, labels, settings, token_usage, git_revision)
    parts.append(f"</section></main>{info}")
    if by_pair:
        script = assets.joinpath("report.js").read_text(encoding="utf-8")
        parts.append('<section popover class="examples" id="examples" aria-labelledby="matchup">'
                     '<button popovertarget="examples" popovertargetaction="hide">閉じる</button></section>')
        parts.append(f"<script>{script}</script>")
    parts.append("</body></html>")
    return "\n".join(parts)


def footer(sections, judge_counts, environments, labels, settings, token_usage, git_revision):
    parts = ["<footer>"]
    if sections:
        averages = " · ".join(f'<span>{label} {group["mean_chars"]:.1f} 字</span>' for _, label, group in sections)
        parts.append(f"<p>平均文字数: {averages}</p>")
    models = " · ".join(f"<span>{html.escape(model)} ({n} 件)</span>" for model, n in sorted(judge_counts.items()))
    parts.append(f"<p>判定: {models or '0 件'}</p>")
    if git_revision:
        parts.append(f'<p>Git: <code>{html.escape(git_revision)}</code></p>')
    if token_usage:
        rows = []
        for model, usage in sorted(token_usage.items()):
            reported = usage["reported"]
            values = [f'{usage[k]:,}' if reported else "—" for k in ("input", "cached", "thinking", "output", "total")]
            rows.append(table_row((model, f'{reported}/{usage["requests"]}', *values)))
        parts.append('<details><summary>トークン使用量</summary>'
                     + table("usage", ("Requested model", "Reported", "Input", "Cached", "Thinking", "Output", "Total"), rows)
                     + '</details>')
    config_text = "\n\n".join(
        f"[{section}]\n" + "\n".join(f"{key} = {dump(value)}" for key, value in values.items())
        for section, values in settings.items()
    )
    parts.append(f'<details><summary>評価設定</summary><pre class="scroll">{html.escape(config_text)}</pre></details>')
    machines = {f"{info['cpu']} · {info['platform']}" for env in environments for info in env["readers"].values()}
    if machines:
        parts.append('<details><summary>実行環境</summary>')
        parts.extend(f"<p>{html.escape(machine)}</p>" for machine in sorted(machines))
        versions = version_rows(environments, labels)
        if versions:
            parts.append(table("versions", ("Package", "Version"), map(table_row, versions)))
        parts.append('</details>')
    parts.extend(("<!-- release-link -->", "</footer>"))
    return "\n".join(parts)
