"""GitHub CLI で実験ごとの対戦結果と順位表を公開する。"""
import json
import re
import subprocess
import tempfile
from pathlib import Path

from .io import checked_file, checkpoint_hashes, digest, dump, open_experiment

PAGES_SOURCE = {"branch": "gh-pages", "path": "/"}


def gh(*args, data=None, missing=False):
    result = subprocess.run(["gh", *args], input=data.encode() if data is not None else None, capture_output=True)
    if result.returncode:
        error = result.stderr.decode().strip()
        if missing and ("HTTP 404" in error or error == "release not found"):
            return None
        raise ValueError(error or "gh failed")
    return result.stdout.decode()


def api(path, payload=None, missing=False):
    opts = ("--input", "-") if payload is not None else ()
    raw = gh("api", path, *opts, data=dump(payload) if payload is not None else None, missing=missing)
    return json.loads(raw) if raw else None


def check_pages(site):
    if site.get("source") != PAGES_SOURCE or site.get("build_type") == "workflow":
        raise ValueError("公開先の GitHub Pages は gh-pages の / を配信する設定にしてください")


def enable_pages(repo):
    path = f"repos/{repo}/pages"
    try:
        return api(path, {"source": PAGES_SOURCE})
    except ValueError as exc:
        # gh-pages ブランチの作成時に GitHub が自動で公開を有効にすることがある。
        if "HTTP 409" not in str(exc):
            raise
        site = api(path)
        check_pages(site)
        return site


def prepare_release(repo, tag, asset):
    """添付ファイルを用意し、公開待ちの下書きかどうかを返す。"""
    title = f"Yomi Arena · {tag}"
    # 下書きも含めてタグを探し、添付ファイルのハッシュは GitHub API から取得する。
    url = gh("release", "view", tag, "--repo", repo, "--json", "apiUrl", "--jq", ".apiUrl", missing=True)
    if url is None:
        gh("release", "create", tag, str(asset), "--repo", repo, "--title", title, "--draft")
        return True
    old = api(url.strip())
    if old["name"] != title:
        raise ValueError(f"同じタグ {tag} に別のタイトルの Release があります。公開先を確認してください")
    found = next((a for a in old["assets"] if a["name"] == asset.name), None)
    if found and old["draft"] and found["state"] == "starter":
        # アップロードが中断して GitHub に残った未完了のファイルを置き換える。
        gh("release", "upload", tag, str(asset), "--repo", repo, "--clobber")
    elif found:
        remote_hash = found.get("digest")
        if not remote_hash:
            raise ValueError(f"Release {tag} の同名データのハッシュを確認できません")
        if remote_hash != "sha256:" + digest(asset.read_bytes()):
            raise ValueError(f"Release {tag} の同名データが異なります。別のタグを指定してください")
    else:
        gh("release", "upload", tag, str(asset), "--repo", repo)
    return old["draft"]


def publish_run(repo, tag, markup, source, asset):
    prefix = f"repos/{repo}"
    head = api(f"{prefix}/git/ref/heads/gh-pages", missing=True)
    parent = head["object"]["sha"] if head else None

    def existing(path):
        if not parent:
            return None
        return gh("api", f"{prefix}/contents/{path}?ref={parent}",
                  "-H", "Accept: application/vnd.github.raw+json", missing=True)

    run_path = f"runs/{tag}/"
    path = run_path + "index.html"
    before, after = markup.split("</head>", 1)
    archive = f'{before}<meta name="robots" content="noindex"></head>{after}'
    old = existing(path)
    if old is not None and old != archive:
        raise ValueError(f"Pages の {path} はすでに異なる内容で公開されています")
    draft = prepare_release(repo, tag, asset)
    # 過去のタグを再公開してもトップページを巻き戻さない。
    if old is None:
        files = {path: archive}
        index = existing("index.html")
        marker = "<!-- yomi-arena-runs -->"
        empty = index is None and all(existing(p) is None for p in ("index.md", "README.md"))
        if empty or marker in (index or ""):
            files["index.html"] = f"{before}{marker}</head>{after}"
        if not parent:
            files[".nojekyll"] = ""
        body = {"tree": [{"path": p, "mode": "100644", "type": "blob", "content": text}
                         for p, text in files.items()]}
        if parent:
            body["base_tree"] = api(f"{prefix}/git/commits/{parent}")["tree"]["sha"]
        new_tree = api(f"{prefix}/git/trees", body)
        commit = api(f"{prefix}/git/commits", {"message": f"Publish Yomi Arena {tag}", "tree": new_tree["sha"],
                                               "parents": [parent] if parent else []})
        if parent:
            gh("api", "--method", "PATCH", f"{prefix}/git/refs/heads/gh-pages",
               "--input", "-", data=dump({"sha": commit["sha"], "force": False}))
        else:
            api(f"{prefix}/git/refs", {"ref": "refs/heads/gh-pages", "sha": commit["sha"]})
    if source is None:
        source = enable_pages(repo)
    url = source["html_url"].rstrip("/") + "/" + run_path
    if draft:
        gh("release", "edit", tag, "--repo", repo, "--draft=false", "--notes", url)
    return url


def publish(config):
    with open_experiment(config) as (cfg, work):
        if not (work / "completed.json").is_file():
            raise ValueError("この実験の採点が完了していません。先に run を実行してください")
        hashes = checkpoint_hashes(work, "completed.json")
        markup = checked_file(work, "index.html", hashes).decode("utf-8")
        opts = cfg.get("publish", {})
        repo, tag = opts.get("repository", ""), opts.get("tag", "")
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo, re.ASCII) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", tag):
            raise ValueError("[publish] に repository (owner/name) と tag (英数字・ハイフン・下線) を指定してください")
        with tempfile.TemporaryDirectory() as tmp:
            asset = Path(tmp) / "results.zip"
            asset.write_bytes(checked_file(work, asset.name, hashes))
            source = api(f"repos/{repo}/pages", missing=True)
            if source is not None:
                check_pages(source)
            url = f"https://github.com/{repo}/releases/tag/{tag}"
            markup = markup.replace("<!-- release-link -->", f'<p><a href="{url}">対戦データ</a></p>')
            print(publish_run(repo, tag, markup, source, asset))
