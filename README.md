# Yomi Arena

複数の日本語読み推定器の精度を比較し、レーティングを算出するツールです。推定器同士を 1 対 1 で対戦させ、読みが分かれた文の正誤を LLM が判定します。

[順位表](https://prj-beatrice.github.io/yomi-arena/)

## 特長

- 推定器間で読みが分かれた文だけを判定するため、全文に正解となる読みを用意する必要がなく、高精度な推定器同士を効率良く比較できます。
- 大規模な日本語ウェブコーパス (FineWeb-2) から出題するため、過剰適合による実用精度との乖離が起きにくくなっています。
- ニュース記事のような硬い書き言葉からブログの会話調まで、幅広い文体で比較できます。

## 使い方

### 前提条件

- Linux
- `uv`
- C/C++ のビルド環境 (Ubuntu では `sudo apt install build-essential`)
- Gemini プラットフォームを利用するための Google Cloud 認証 (ADC)
- バッチ推論の入出力用の Cloud Storage バケット ([必要な権限](https://docs.cloud.google.com/gemini/platform/models/consumption-options/batch-inference/new-job-from-cloud-storage))

```sh
gcloud auth login --update-adc
gcloud storage buckets create gs://YOUR_BUCKET_NAME --project=YOUR_PROJECT_ID --location=YOUR_REGION
```

### 評価の実行

[runs/example.toml](runs/example.toml) を複製し、評価対象の推定器と Google Cloud の設定を記述します。

```sh
cp runs/example.toml runs/run1.toml
```

`run` を実行すると、各推定器による読みの生成、読みが分かれた文の LLM 評価、対戦結果の集計までが行われ、順位表が `runs/run1/index.html` に出力されます。

```sh
uv run yomi-arena run runs/run1.toml
```

`--prepare-only` を付けて実行した場合は初回評価分の読みの生成のみが行われ、そのうち LLM による判定が必要な件数を表示して終了します。

### 結果の公開

GitHub CLI で認証します。

```sh
gh auth login
```

`runs/run1.toml` の `[publish]` セクションを設定して以下を実行すると、順位表が GitHub Pages に公開され、`results.zip` が GitHub Release にアップロードされます。

```sh
uv run yomi-arena publish runs/run1.toml
```
