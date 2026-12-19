"""構成名を伏せ、カード内で提示順が偏らないよう審判に依頼し、原文ごとに採点する。"""
import json
import random
from collections import Counter, defaultdict

from .intervals import differing_readings
from .io import dump

VERDICTS = ("A", "B", "AB", "NONE", "UNKNOWN")
PROMPT = ("text の ⟦id:判定箇所⟧ ごとに、対応する読み上げ方 A と B がそれぞれ適切か判定してください。\n"
          "思考せず、直ちに判定結果を出力してください。")


def prepare_cases(samples, judges, seed):
    cards = defaultdict(list)
    for sample in samples:
        cards[sample["card_id"]].append(sample)
    cases = []
    for card, batch in sorted(cards.items()):
        rng = random.Random(f"{seed}:{card}:judge")
        model = rng.choice(judges)
        pending = []
        for sample in batch:
            names = sample["readers"]
            outputs = sample["predictions"]
            row = {**sample, "judge": model, "order": None, "readings": [], "winner": None, "reason": "pending"}
            if outputs[names[0]]["normalized"] == outputs[names[1]]["normalized"]:
                row["reason"] = "identical"
            else:
                pending.append(row)
            cases.append(row)
        rng.shuffle(pending)
        flip = rng.randrange(2)
        for i, row in enumerate(pending):
            row["order"] = row["readers"][::-1] if (i + flip) % 2 else list(row["readers"])
            a, b = (row["predictions"][name]["normalized"] for name in row["order"])
            row["readings"] = differing_readings(row["text"], a, b)
    return sorted(cases, key=lambda r: r["id"])


def judge_settings(judging):
    verdict = {
        "type": "STRING",
        "enum": list(VERDICTS),
        "description": (
            "A＝Aのみ適切、B＝Bのみ適切、AB＝両方とも適切、NONE＝両方とも不適切、"
            "UNKNOWN＝少なくとも一方について適切かどうか判断できない。"
        ),
    }
    item = {"type": "OBJECT", "properties": {"id": {"type": "INTEGER"}, "verdict": verdict},
            "required": ["id", "verdict"]}
    config = {"responseMimeType": "application/json", "responseSchema": {"type": "ARRAY", "items": item}}
    if "max_output_tokens" in judging:
        config["maxOutputTokens"] = judging["max_output_tokens"]
    if "thinking_level" in judging:
        config["thinkingConfig"] = {"thinkingLevel": judging["thinking_level"]}
    return {"judge_prompt": PROMPT, "generation_config": config}


def interval_markers(text):
    left, right = "⟦", "⟧"
    while left in text or right in text:
        left += "#"
        right = "#" + right
    return left, right


def marked_text(row):
    text = row["text"]
    left, right = interval_markers(text)
    parts = []
    end = 0
    for r in row["readings"]:
        parts.extend((text[end:r["start"]], f"{left}{r['id']}:{text[r['start']:r['end']]}{right}"))
        end = r["end"]
    parts.append(text[end:])
    return "".join(parts)


def judge_input(row):
    readings = [{k: r[k] for k in ("id", "A", "B")} for r in row["readings"]]
    return {"text": marked_text(row), "readings": readings}


def request(row, settings):
    left, right = interval_markers(row["text"])
    prompt = settings["judge_prompt"].replace("⟦", left).replace("⟧", right)
    return {"request": {
        "systemInstruction": {"parts": [{"text": prompt}]},
        "contents": [{"role": "user", "parts": [{"text": dump(judge_input(row))}]}],
        "generationConfig": settings["generation_config"],
    }}


def parse_output(record):
    """バッチの出力順は保証されないため、応答に含まれるリクエストから原文を特定する。"""
    payload = json.loads(record["request"]["contents"][0]["parts"][0]["text"])
    status = record.get("status")
    if isinstance(status, dict) and status.get("code") in (0, "OK"):
        status = None
    if status not in (None, "", {}, "OK"):
        return payload, {"error": f"バッチ推論: {status}"}
    try:
        response = record["response"]
        if not response.get("candidates"):
            raise ValueError(response.get("promptFeedback", {}).get("blockReason") or "no candidates")
        candidate = response["candidates"][0]
        if candidate["finishReason"] != "STOP":
            raise ValueError(f"finishReason: {candidate['finishReason']}")
        value = "".join(p["text"] for p in candidate["content"]["parts"] if not p.get("thought"))
        answers = json.loads(value)
        if not isinstance(answers, list):
            raise ValueError("区間判定には id と verdict の配列が必要です")
        by_id = {}
        for answer in answers:
            i, verdict = answer["id"], answer["verdict"]
            if type(i) is not int or i in by_id or verdict not in VERDICTS:
                raise ValueError(f"不正な区間判定: {answer!r}")
            by_id[i] = verdict
        ids = [r["id"] for r in payload["readings"]]
        if by_id.keys() != set(ids):
            raise ValueError("応答の区間 id が採点対象と一致しません")
        return payload, {"verdicts": [by_id[i] for i in ids], "model_version": response.get("modelVersion")}
    except (AttributeError, KeyError, IndexError, TypeError, ValueError) as exc:
        return payload, {"unjudged": str(exc)}


def interval_scores(readings):
    counts = Counter(r["verdict"] for r in readings)
    return {side: counts[side] + counts["AB"] for side in ("A", "B")}


def score(cases, answers):
    completed = []
    for case in cases:
        row = case.copy()
        if row["reason"] == "pending":
            answer = answers[row["id"]]
            if "unjudged" in answer:
                row.update(reason="unjudged", judge_error=answer["unjudged"])
            else:
                verdicts = answer["verdicts"]
                if (not isinstance(verdicts, list) or len(verdicts) != len(row["readings"])
                        or any(v not in VERDICTS for v in verdicts)):
                    raise ValueError(f"id={row['id']}: 保存された区間判定が不正です: {verdicts!r}")
                row["readings"] = [{**r, "verdict": v} for r, v in zip(row["readings"], verdicts)]
                row.update(reason="judged", model_version=answer.get("model_version"))
                points = interval_scores(row["readings"])
                if points["A"] != points["B"]:
                    row["winner"] = row["order"][0 if points["A"] > points["B"] else 1]
        completed.append(row)
    return completed
