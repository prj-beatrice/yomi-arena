import argparse
import secrets
import subprocess
import sys
import uuid
from collections import Counter, defaultdict
from datetime import date
from functools import partial
from importlib.metadata import version
from pathlib import Path

from .config import validate_config
from .export import RESULT_FILES, export
from .io import checked_file, checked_rows, checkpoint_hashes, open_experiment, read, save, save_checkpoint, write_rows
from .judge import judge_settings, score
from .matching import make_plan
from .prepare import load_round_plan, prepare
from .publish import publish
from .rating import tally
from .sampling import SAMPLING
from .vertex import Vertex, judge_batches


def git_revision():
    root = Path(__file__).resolve().parents[1]
    if not (root / ".git").exists():
        return None
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root, stderr=subprocess.DEVNULL)
        changes = subprocess.check_output(["git", "--no-optional-locks", "status", "--porcelain", "--untracked-files=normal"],
                                          cwd=root, stderr=subprocess.DEVNULL)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    return commit.decode("ascii").strip() + ("-dirty" if changes else "")


def experiment_state(cfg, work):
    file = work / "experiment.json"
    state = read(file) if file.is_file() else None
    arena = cfg["arena"].copy()
    if "seed" not in arena:
        arena["seed"] = secrets.randbits(63) if state is None else state["settings"]["arena"]["seed"]
    settings = {"arena": arena, "judging": cfg["judging"]}
    interval_packages = {name: version(name) for name in ("SudachiPy", "SudachiDict-full")}
    if state is None:
        if any(p.name != ".lock" for p in work.iterdir()):
            raise ValueError(f"既存の結果に experiment.json がありません。復元するか別名の TOML で開始してください: {work}")
        state = {"token": uuid.uuid4().hex, "settings": settings, "sampling": SAMPLING,
                 "interval_packages": interval_packages, "request": None, "git_revision": git_revision()}
        save(file, state)
        return state
    if state["settings"] != settings:
        raise ValueError("この実験の評価設定が変更されています。元に戻すか別名の TOML で開始してください")
    if not (work / "completed.json").is_file() and state["interval_packages"] != interval_packages:
        raise ValueError("区間抽出に使う SudachiPy または辞書のバージョンが実験開始時と異なります。元に戻すか別名の TOML で開始してください")
    return state


def run_round(cfg, work, state, plan, previous, expected_readers, judge):
    """採点済みなら保存結果を読み込み、未採点で審判がなければ準備までで止める。"""
    number = plan["round"]
    folder = work / "rounds" / f"{number:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "scored.json").is_file():
        hashes = checkpoint_hashes(folder, "scored.json")
        checked_file(folder, "prepared.json", hashes)
        batch = checked_rows(folder, "results.jsonl", hashes)
    else:
        print(f"ラウンド {number}/{cfg['arena']['max_rounds']}", flush=True)
        cases = prepare(cfg, work.parent, folder, plan, previous, expected_readers)
        if judge is None:
            print(f"ローカル準備完了: {folder}")
            return None
        if state["request"] is None:
            state["request"] = judge_settings(cfg["judging"])
            save(work / "experiment.json", state)
        answers, round_usage = judge(folder, cases, cfg["google_cloud"], state["request"], f"{state['token']}-{number}")
        batch = score(cases, answers)
        unjudged = sum(r["reason"] == "unjudged" for r in batch)
        if unjudged:
            print(f"ラウンド {number}: 未判定 {unjudged} 件を対戦成績から除外します。")
        write_rows(folder / "results.jsonl", batch)
        save_checkpoint(folder, "scored.json", ("prepared.json", "results.jsonl"),
                        evaluated_on=date.today().isoformat(), token_usage=round_usage)

    inputs = checkpoint_hashes(folder, "prepared.json")
    saved_plan = load_round_plan(folder, inputs, plan, expected_readers)
    return batch, saved_plan, read(folder / "scored.json")


def run_rounds(cfg, work, state, judge):
    arena = state["settings"]["arena"]
    records, plans = [], []
    token_usage = defaultdict(Counter)
    scores = {}
    for number in range(1, arena["max_rounds"] + 1):
        plan = make_plan(arena["readers"], scores or None, min_gain=arena["min_gain"], card_size=arena["card_size"],
                         cards_per_round=arena["cards_per_round"], seed=arena["seed"] + number - 1, number=number)
        if not plan["cards"]:
            reason = "converged"
            break
        expected_readers = plans[0]["environment"]["readers"] if plans else None
        result = run_round(cfg, work, state, plan, records, expected_readers, judge)
        if result is None:
            return False
        batch, saved_plan, scored = result
        plans.append(saved_plan)
        records.extend(batch)
        tally(batch, scores)
        for model, usage in scored["token_usage"].items():
            token_usage[model].update(usage)
    else:
        reason = "max_rounds"

    export(work, records, state, plans, reason, evaluated_on=scored["evaluated_on"], token_usage=token_usage)
    save_checkpoint(work, "completed.json", RESULT_FILES)
    label = "収束" if reason == "converged" else "ラウンド上限"
    print(f"{label}（全{len(plans)}ラウンド）")
    return True


def run(config, prepare_only=False, *, factory=Vertex, poll_seconds=30):
    with open_experiment(config) as (cfg, work):
        cfg = validate_config(cfg)
        state = experiment_state(cfg, work)
        if (work / "completed.json").is_file():
            hashes = checkpoint_hashes(work, "completed.json")
            for name in RESULT_FILES:
                checked_file(work, name, hashes)
        else:
            judge = None if prepare_only else partial(judge_batches, factory=factory, poll_seconds=poll_seconds)
            if not run_rounds(cfg, work, state, judge):
                return
        print(f"順位表: {work / 'index.html'}\n対戦結果: {work / 'results.zip'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="日本語読み推定のバッチ対戦")
    commands = parser.add_subparsers(dest="command", required=True)
    run_cmd = commands.add_parser("run", help="総当たりから収束またはラウンド上限まで実行")
    run_cmd.add_argument("config", type=Path)
    run_cmd.add_argument("--prepare-only", action="store_true", help="ローカル準備と審判件数の確認まで")
    pub = commands.add_parser("publish", help="完了した実験を GitHub Pages と Release に公開")
    pub.add_argument("config", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            run(args.config, args.prepare_only)
        else:
            publish(args.config)
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"yomi-arena: {exc}\n")
    except KeyboardInterrupt:
        print("中断しました。同じコマンドで再開できます。", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
