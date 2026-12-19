"""1ファイルに1構成を定義する。最小構成の例は sudachi_small.py を参照。

PACKAGES に配布パッケージ名を並べ、reader(args) から読み生成関数を返す。
専用環境が必要なライブラリは reader の中で import する。LABEL を省略すると構成名を表示する。
install の setup.cache と reader の args.cache は同じ構成専用ディレクトリを指す。
読み込んだ辞書・モデルを照合する構成は、reader 内で args.assets に記録名とファイルパス (Path) を登録する。
setup.pip() は PACKAGES を入れる。バージョンやオプションを指定するときは、
PIP_INSTALLS に pip install 1回分ずつの引数を並べる。追加の準備は install(setup) に書く。
上流の uv.lock を使う場合は UV_PROJECT (URL と SHA-256)、DIRECTORY (展開先)、VERSION を指定する。
この場合は uv sync の後に install(setup) が呼ばれる。
install の取得先やビルド手順を変えたときは、対象の envs/<構成名>-<ハッシュ>/ を削除する。
次の実行時に環境が再構築される。
"""
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path


READERS = {path.stem.replace("_", "-") for path in Path(__file__).parent.glob("[!_]*.py")}


@dataclass(slots=True)
class WorkerArgs:
    cache: Path
    timeout_seconds: float
    dic: str | Path | None = None
    assets: dict[str, Path] = field(default_factory=dict)
    omitted: list[str] = field(default_factory=list)


def reader_module(name):
    if name not in READERS:
        raise ValueError(f"未登録の読み推定構成です: {name}")
    return import_module("." + name.replace("-", "_"), __name__)
