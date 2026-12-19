import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from yomi_arena.cli import main
from yomi_arena.io import digest, save_checkpoint
from yomi_arena.publish import enable_pages, prepare_release, publish_run
from yomi_arena.report import render


class PublicationTests(unittest.TestCase):
    def test_publish_cli_uses_only_verified_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "run.toml"
            cfg.write_text('[publish]\nrepository="owner/repo"\ntag="one"\n')
            work = cfg.with_suffix("")
            work.mkdir()
            page = render({}, [], [], evaluated_on="2026-12-10", settings={"arena": {"seed": 0, "readers": []}}, token_usage={})
            files = {"index.html": page.encode(), "results.zip": b"verified dataset"}
            for name, data in files.items():
                (work / name).write_bytes(data)
            save_checkpoint(work, "completed.json", files)
            with (
                patch("yomi_arena.publish.api", return_value=None) as api,
                patch("yomi_arena.publish.publish_run") as publish,
                patch("sys.stdout", new_callable=io.StringIO),
                patch("sys.stderr", new_callable=io.StringIO) as errors,
            ):
                def check(repo, tag, markup, source, asset):
                    self.assertEqual((repo, tag, asset.read_bytes()), ("owner/repo", "one", files["results.zip"]))
                    self.assertIn("releases/tag/one", markup)
                    return "https://example.org/runs/one/"
                publish.side_effect = check
                self.assertEqual(main(["publish", str(cfg)]), 0)
                publish.assert_called_once()
                self.assertEqual((work / "index.html").read_bytes(), files["index.html"])
                self.assertFalse((work / "rounds").exists())
                api.reset_mock()
                for name in (*files, "completed.json"):
                    with self.subTest(name=name):
                        path = work / name
                        original = path.read_bytes()
                        path.write_bytes(b"{}")
                        with self.assertRaises(SystemExit) as stopped:
                            main(["publish", str(cfg)])
                        self.assertEqual(stopped.exception.code, 1)
                        self.assertIn(name, errors.getvalue())
                        api.assert_not_called()
                        path.write_bytes(original)

    def test_pages_first_run_second_run_and_republish(self):
        files = {}
        updates = []
        source = {"html_url": "https://example.org/arena/", "source": {"branch": "gh-pages", "path": "/"}}

        def api(url, payload=None, missing=False):
            if url.endswith("/git/ref/heads/gh-pages"):
                return {"object": {"sha": "old"}} if updates else None
            if "/git/commits/" in url:
                return {"tree": {"sha": "old-tree"}}
            if url.endswith("/git/trees"):
                self.assertEqual(payload.get("base_tree"), "old-tree" if updates else None)
                files.update({f["path"]: f["content"] for f in payload["tree"]})
                return {"sha": "tree"}
            if url.endswith("/git/commits"):
                return {"sha": "new"}
            if url.endswith("/git/refs"):
                self.assertEqual(payload["ref"], "refs/heads/gh-pages")
                updates.append("create")
                return {}
            if url.endswith("/pages"):
                self.assertEqual(payload["source"], source["source"])
                return source
            self.fail(url)

        asset = Path("results.zip")
        published = []
        first = "<head></head><body>first</body>"
        second = "<head></head><body>second</body>"
        noindex = '<meta name="robots" content="noindex">'

        def git_request(command, path, *args, **kwargs):
            if (command, path) == ("release", "edit"):
                tag = args[0]
                self.assertIn("--draft=false", args)
                self.assertIn(f"https://example.org/arena/runs/{tag}/", args[args.index("--notes") + 1])
                published.append(tag)
                return
            if "/contents/" in path:
                return files.get(path.split("/contents/")[1].split("?")[0])
            self.assertIn("repos/a/b/git/refs/heads/gh-pages", args)
            self.assertFalse(json.loads(kwargs["data"])["force"])
            updates.append("update")

        with (patch("yomi_arena.publish.api", api), patch("yomi_arena.publish.gh", git_request),
              patch("yomi_arena.publish.prepare_release", return_value=True) as upload):
            self.assertEqual(publish_run("a/b", "one", first, None, asset), "https://example.org/arena/runs/one/")
            upload.assert_called_once_with("a/b", "one", asset)
            self.assertIn("<body>first</body>", files["index.html"])
            publish_run("a/b", "two", second, source, asset)
            upload.return_value = False
            publish_run("a/b", "one", first, source, asset)
            self.assertEqual(published, ["one", "two"])
            self.assertEqual(updates, ["create", "update"])
            self.assertIn("<body>second</body>", files["index.html"])
            self.assertNotIn("noindex", files["index.html"])
            for tag, page in (("one", first), ("two", second)):
                archive = files[f"runs/{tag}/index.html"]
                self.assertIn(noindex, archive.split("</head>")[0])
                self.assertEqual(archive.replace(noindex, ""), page)
            upload.reset_mock()
            with self.assertRaisesRegex(ValueError, "異なる内容"):
                publish_run("a/b", "two", first, source, asset)
            upload.assert_not_called()
            for home in ("index.html", "index.md", "README.md"):
                with self.subTest(home=home):
                    files.clear()
                    files[home] = "既存のトップページ"
                    publish_run("a/b", "one", first, source, asset)
                    self.assertEqual(files[home], "既存のトップページ")
                    self.assertEqual(set(files), {home, "runs/one/index.html"})

    def test_pages_conflict_requires_matching_source(self):
        site = {"source": {"branch": "gh-pages", "path": "/"}, "build_type": "legacy"}
        conflict = ValueError("gh: GitHub Pages is already enabled. (HTTP 409)")
        with patch("yomi_arena.publish.api", side_effect=[conflict, site]) as api:
            self.assertEqual(enable_pages("a/b"), site)
            api.assert_called_with("repos/a/b/pages")
        for other in ({"source": {"branch": "main", "path": "/"}}, dict(site, build_type="workflow")):
            with patch("yomi_arena.publish.api", side_effect=[conflict, other]):
                with self.assertRaisesRegex(ValueError, "gh-pages"):
                    enable_pages("a/b")
        with patch("yomi_arena.publish.api", side_effect=ValueError("HTTP 403")) as api:
            with self.assertRaisesRegex(ValueError, "HTTP 403"):
                enable_pages("a/b")
            api.assert_called_once()

    def test_release_preserves_existing_assets_and_unrelated_releases(self):
        asset = Path(self.enterContext(tempfile.TemporaryDirectory())) / "results.zip"
        asset.write_bytes(b"data")
        checksum = "sha256:" + digest(b"data")
        title = "Yomi Arena · one"
        for name, value, error in [(title, checksum, None), (title, "sha256:other", "同名データ"),
                                  (title, None, "同名データ"), ("別のリリース", checksum, "別のタイトル")]:
            remote = {"name": name, "draft": False, "assets": [{"name": asset.name, "digest": value}]}
            with (self.subTest(name=name, digest=value), patch("yomi_arena.publish.gh", return_value="url") as gh,
                  patch("yomi_arena.publish.api", return_value=remote)):
                if error:
                    with self.assertRaisesRegex(ValueError, error):
                        prepare_release("a/b", "one", asset)
                else:
                    self.assertFalse(prepare_release("a/b", "one", asset))
                self.assertEqual([c.args[:2] for c in gh.call_args_list], [("release", "view")])

    def test_interrupted_draft_resumes_at_the_first_unfinished_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            asset = Path(tmp) / "results.zip"
            asset.write_bytes(b"results")
            checksum = "sha256:" + digest(b"results")
            for state, expected in ((None, ["view", "upload"]), ("starter", ["view", "upload"]),
                                    ("uploaded", ["view"])):
                with self.subTest(state=state):
                    draft = {"draft": True, "name": "Yomi Arena · one", "assets": []}
                    if state:
                        draft["assets"].append({"name": asset.name, "state": state, "digest": checksum})
                    with patch("yomi_arena.publish.api", return_value=draft), \
                            patch("yomi_arena.publish.gh", return_value="release-url") as gh:
                        self.assertTrue(prepare_release("a/b", "one", asset))
                    calls = [c.args for c in gh.call_args_list]
                    self.assertEqual([args[1] for args in calls], expected)
                    self.assertEqual(any("--clobber" in args for args in calls), state == "starter")

    def test_draft_lookup_distinguishes_absent_release_from_service_error(self):
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            asset = Path(tmp) / "results.zip"
            asset.write_bytes(b"data")
            for error, create in (("release not found", True), ("could not connect", False)):
                with self.subTest(error=error):
                    def result(argv, **kwargs):
                        if argv[2] == "view":
                            return subprocess.CompletedProcess(argv, 1, b"", error.encode())
                        self.assertEqual(argv[2], "create")
                        self.assertIn("--draft", argv)
                        return subprocess.CompletedProcess(argv, 0, b"url", b"")
                    with patch("yomi_arena.publish.subprocess.run", side_effect=result) as cli:
                        if create:
                            self.assertTrue(prepare_release("a/b", "one", asset))
                        else:
                            with self.assertRaisesRegex(ValueError, "connect"):
                                prepare_release("a/b", "one", asset)
                        self.assertEqual(cli.call_count, 2 if create else 1)
