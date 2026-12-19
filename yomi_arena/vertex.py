"""Google Cloud のバッチ推論を再開し、取得済みの結果を残して未完了の行を再試行する。"""
import json
import time
from collections import Counter, defaultdict
from urllib.parse import urlsplit

from .io import checkpoint_hashes, digest, dump, read, save
from .judge import judge_input, marked_text, parse_output, request


class Vertex:
    def __init__(self, cfg, judging):
        if not all(cfg.get(k) for k in ("project", "location", "gcs_uri")):
            raise ValueError("[google_cloud] に project, location, gcs_uri を指定してください")
        root = urlsplit(cfg["gcs_uri"])
        if root.scheme != "gs" or not root.netloc or root.query or root.fragment:
            raise ValueError("gcs_uri は gs://bucket/prefix 形式で指定してください")
        from google import genai
        from google.cloud import storage

        self.client = genai.Client(vertexai=True, project=cfg["project"], location=cfg["location"])
        self.bucket = storage.Client(project=cfg["project"]).bucket(root.netloc)
        self.prefix = root.path.strip("/")
        self.judging = judging

    def path(self, label, file):
        return "/".join(filter(None, (self.prefix, label, file)))

    def uri(self, label, file):
        return f"gs://{self.bucket.name}/{self.path(label, file)}"

    def input_jsonl(self, cases):
        return "".join(dump(request(c, self.judging)) + "\n" for c in cases)

    def upload(self, label, cases):
        from google.api_core.exceptions import PreconditionFailed

        blob = self.bucket.blob(self.path(label, "input.jsonl"))
        try:
            blob.upload_from_string(self.input_jsonl(cases), content_type="application/jsonl", if_generation_match=0)
        except PreconditionFailed as exc:
            raise ValueError(f"ジョブ {label} の入力は既にあります。実行中なら待って再開してください。"
                             f"未送信が確定した場合のみ {self.uri(label, 'input.jsonl')} を削除してください") from exc
        return int(blob.generation)

    def discard_input(self, label, generation):
        self.bucket.blob(self.path(label, "input.jsonl")).delete(if_generation_match=generation)

    def lookup(self, label, cases):
        jobs = self.client.batches.list(config={"filter": f'display_name="{label}"'})
        matches = [j for j in jobs if j.display_name == label]
        if len(matches) > 1:
            raise ValueError(f"同名のバッチジョブが複数あります: {label}")
        if not matches:
            return None
        job, = matches
        if (not job.src or job.src.gcs_uri != [self.uri(label, "input.jsonl")]
                or not job.dest or (job.dest.gcs_uri or "").rstrip("/") != self.uri(label, "out")):
            raise ValueError(f"バッチジョブ {label} の入出力先が設定と異なります")
        blob = self.bucket.blob(self.path(label, "input.jsonl"))
        if blob.download_as_bytes() != self.input_jsonl(cases).encode():
            raise ValueError(f"バッチジョブ {label} に送信した入力と今回の採点対象が異なります")
        return job.name

    def submit(self, label, model):
        job = self.client.batches.create(model=model, src=self.uri(label, "input.jsonl"),
                                         config={"display_name": label, "dest": self.uri(label, "out/"),
                                                 "http_options": {"retry_options": {"attempts": 1}}})
        return job.name

    def state(self, job):
        status = self.client.batches.get(name=job)
        return status.state.value, str(status.error or "")

    def outputs(self, label):
        for blob in self.bucket.list_blobs(prefix=self.path(label, "out/")):
            if blob.name.endswith(".jsonl"):
                with blob.open("rt", encoding="utf-8") as f:
                    for number, line in enumerate(f, 1):
                        if line.strip():
                            try:
                                yield json.loads(line)
                            except json.JSONDecodeError as exc:
                                raise ValueError(f"{blob.name} の {number} 行目: {exc}") from exc


FINISHED = {"JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED"}
INTERRUPTED = {"JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"}


def collect(service, label, batch, state, message):
    by_text = {marked_text(c): c for c in batch}
    if len(by_text) != len(batch):
        raise ValueError(f"{label}: 区間を指定した原文が重複しています")
    answers = {}
    metadata = {}
    for record in service.outputs(label):
        try:
            payload, answer = parse_output(record)
            case = by_text.get(payload["text"])
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ValueError(f"{label}: 審判出力から送信した原文を特定できません: {exc}") from exc
        if case is None:
            raise ValueError(f"{label}: 送信していない原文の応答があります")
        if state in INTERRUPTED and "unjudged" in answer:
            answer = {"error": answer["unjudged"]}
        if payload != judge_input(case):
            answer = {"error": "送信した読みと応答内の読みが一致しません"}
        idx = case["id"]
        response = record.get("response")
        metadata[idx] = response.get("usageMetadata") if isinstance(response, dict) else None
        if idx in answers:
            answer = {"error": "duplicate result ID"}
            metadata[idx] = None
        answers[idx] = answer
    if state in FINISHED and answers:
        missing = {"unjudged": "missing response"}
    else:
        missing = {"error": message or f"{state}: missing batch output"}
    for case in batch:
        answers.setdefault(case["id"], missing)
    usage = Counter(requests=len(batch), reported=0)
    for item in metadata.values():
        if item and "totalTokenCount" in item:
            usage.update(reported=1, input=item.get("promptTokenCount", 0), cached=item.get("cachedContentTokenCount", 0),
                         thinking=item.get("thoughtsTokenCount", 0), output=item.get("candidatesTokenCount", 0),
                         total=item["totalTokenCount"])
    return answers, usage


def ensure_job(service, file, model, batch, receipt, settings):
    if receipt and receipt["job"]:
        return receipt["job"]
    label = file.stem
    ids = [c["id"] for c in batch]
    job = service.lookup(label, batch)
    if job is None:
        if receipt is not None:
            raise ValueError(f"送信受付を確認できません。バッチジョブ {label} を確認して再実行してください。"
                             f"未受付が確定した場合のみ入力 input.jsonl と {file} を取り除いてください")
        generation = service.upload(label, batch)
    target = file.with_name("target.json")
    new_target = not target.exists()
    if new_target:
        save(target, settings)
    save(file, {"ids": ids, "job": job})
    if job is not None:
        return job
    try:
        job = service.submit(label, model)
    except Exception as exc:
        code = getattr(exc, "code", None)
        if code in (400, 401, 403, 404, 422, 429):
            # 受付前の拒否が確定したら、今回の送信用に作った入力と記録を取り消す。
            service.discard_input(label, generation)
            file.unlink()
            if new_target:
                target.unlink()
        if code == 429:
            raise ValueError("バッチジョブの作成が拒否されました (429)。クォータ回復後に同じ run で再開してください") from exc
        raise
    save(file, {"ids": ids, "job": job})
    return job


def has_job_history(folder):
    return (folder / "target.json").exists() or any(folder.glob("yomi-*.json"))


def plan_batches(folder, token, groups):
    """保存済みの回答・使用量を復元し、再開・送信するバッチを決める。"""
    answers, batches = {}, []
    usage = defaultdict(Counter)
    for model, group in sorted(groups.items()):
        prefix = f"yomi-{token}-{digest(model.encode())[:12]}"
        files = sorted((int(f.stem.rsplit("-", 1)[1]), f) for f in folder.glob(f"{prefix}-*.json"))
        unfinished = None
        for expected, (number, file) in enumerate(files, 1):
            if number != expected:
                raise ValueError(f"{model} のジョブ記録が欠けています。{prefix}-{expected}.json を復元してください")
            data = read(file)
            if "ids" not in data or "job" not in data:
                raise ValueError(f"ジョブまたは原文IDの記録がありません: {file}")
            if "answers" in data:
                answers.update({int(i): a for i, a in data["answers"].items() if "verdicts" in a or "unjudged" in a})
                usage[model].update(data["token_usage"])
            else:
                unfinished = file, data
        if unfinished is not None:
            file, receipt = unfinished
            cases_by_id = {case["id"]: case for case in group}
            batch = [cases_by_id[i] for i in receipt["ids"]]
        else:
            batch = [c for c in group if c["id"] not in answers]
            if not batch:
                continue
            file = folder / f"{prefix}-{len(files) + 1}.json"
            receipt = None
        batches.append((model, file, batch, receipt))
    return answers, usage, batches


def judge_batches(work, cases, cloud, judging, token, factory=Vertex, poll_seconds=30):
    groups = defaultdict(list)
    for case in cases:
        if case["reason"] == "pending":
            if type(case["id"]) is not int:
                raise ValueError("審判対象の id には整数が必要です")
            groups[case["judge"]].append(case)
    folder = work / "jobs"
    target = folder / "target.json"
    has_history = has_job_history(folder)
    if not groups and not has_history:
        return {}, {}
    if any(not file.name.startswith(f"yomi-{token}-") for file in folder.glob("yomi-*.json")):
        raise ValueError("experiment.json と保存済みのバッチジョブの実行IDが異なります。元のファイルを復元してください")
    settings = {"google_cloud": cloud, "cases_sha256": checkpoint_hashes(work, "prepared.json")["cases.jsonl"]}
    if has_history and (not target.is_file() or read(target) != settings):
        raise ValueError("送信時の cases.jsonl、[google_cloud] の設定、jobs/target.json を復元して再開してください")

    answers, usage, batches = plan_batches(folder, token, groups)
    if not batches:
        return answers, usage
    service = factory(cloud, judging)
    folder.mkdir(exist_ok=True)
    waiting = {}
    for model, file, batch, receipt in batches:
        job = ensure_job(service, file, model, batch, receipt, settings)
        waiting[model] = (file, job, batch)
        print(f"{model} ({len(batch)}件): {job}", flush=True)

    while waiting:
        errors = []
        for model, (file, job, batch) in list(waiting.items()):
            state, message = service.state(job)
            if state == "JOB_STATE_PAUSED":
                raise ValueError(f"バッチジョブが一時停止中です: {job}")
            if state not in FINISHED and state not in INTERRUPTED:
                continue
            ids = [c["id"] for c in batch]
            results, job_usage = collect(service, file.stem, batch, state, message)
            save(file, {"ids": ids, "job": job, "state": state, "answers": results, "token_usage": job_usage})
            usage[model].update(job_usage)
            missing = [i for i in ids if "error" in results[i]]
            if missing:
                i = missing[0]
                errors.append(f"{job} ({state}): 未判定 {len(missing)} 件。id={i}: {results[i]['error']}")
            answers.update(results)
            del waiting[model]
        if errors:
            raise ValueError("\n".join(errors) + "。有効な回答は保存しました。原因を確認して再実行してください")
        if waiting:
            time.sleep(poll_seconds)
    return answers, usage
