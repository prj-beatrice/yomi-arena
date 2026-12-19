import math

from .matching import DEFAULT_CARD_SIZE, DEFAULT_CARDS_PER_ROUND, DEFAULT_MAX_ROUNDS, DEFAULT_MIN_GAIN
from .readers import READERS


def section(cfg, name, keys):
    values = cfg.get(name, {})
    if not isinstance(values, dict):
        raise ValueError(f"[{name}] をテーブルで指定してください")
    unknown = values.keys() - keys
    if unknown:
        raise ValueError(f"[{name}] で指定できない設定: {sorted(unknown)}")
    return values


def check_positive(name, value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} は有限の正の数で指定してください")


def validate_config(cfg):
    """評価に使う設定を検証し、省略された項目に既定値を補う。"""
    unknown = cfg.keys() - {"arena", "judging", "workers", "google_cloud", "publish"}
    if unknown:
        raise ValueError(f"指定できない設定: {sorted(unknown)}")

    arena = dict(card_size=DEFAULT_CARD_SIZE, cards_per_round=DEFAULT_CARDS_PER_ROUND,
                 min_gain=DEFAULT_MIN_GAIN, max_rounds=DEFAULT_MAX_ROUNDS)
    arena.update(section(cfg, "arena", arena.keys() | {"readers", "seed"}))
    readers = arena.get("readers")
    if not isinstance(readers, list) or len(readers) < 2 or not all(isinstance(name, str) for name in readers):
        raise ValueError("[arena] の readers に読み推定器を 2 つ以上指定してください")
    if len(set(readers)) != len(readers):
        raise ValueError("[arena] の readers に重複した読み推定器があります")
    unknown = set(readers) - READERS
    if unknown:
        raise ValueError(f"未登録の読み推定器です: {sorted(unknown)}")
    arena["readers"] = sorted(readers)
    if "seed" in arena and type(arena["seed"]) is not int:
        raise ValueError("[arena] の seed は整数で指定してください")
    check_positive("[arena] の min_gain", arena["min_gain"])
    for key in ("card_size", "cards_per_round", "max_rounds"):
        if type(arena[key]) is not int or arena[key] < 1:
            raise ValueError(f"[arena] の {key} は正の整数で指定してください")

    judging = section(cfg, "judging", {"models", "thinking_level", "max_output_tokens"})
    models = judging.get("models")
    if not isinstance(models, list) or not models or not all(isinstance(m, str) and m.strip() for m in models):
        raise ValueError("[judging] の models に審判モデルを 1 つ以上指定してください")
    judging = dict(judging, models=[m.strip() for m in models])
    if len(set(judging["models"])) != len(models):
        raise ValueError("[judging] の models に重複した審判モデルがあります")
    if "max_output_tokens" in judging and (type(judging["max_output_tokens"]) is not int or judging["max_output_tokens"] < 1):
        raise ValueError("[judging] の max_output_tokens は正の整数で指定してください")
    if "thinking_level" in judging and judging["thinking_level"] not in ("MINIMAL", "LOW", "MEDIUM", "HIGH", "XHIGH"):
        raise ValueError("[judging] の thinking_level にモデルが対応する思考レベルを指定してください")

    cloud = section(cfg, "google_cloud", {"project", "location", "gcs_uri"})
    if not all(isinstance(v, str) for v in cloud.values()):
        raise ValueError("[google_cloud] の project、location、gcs_uri を文字列で指定してください")

    workers = dict(startup_seconds=300, timeout_seconds=30)
    workers.update(section(cfg, "workers", workers.keys()))
    for key, value in workers.items():
        check_positive(f"[workers] の {key}", value)
    return dict(arena=arena, judging=judging, google_cloud=cloud, workers=workers)
