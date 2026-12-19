# Yomi Arena の対戦結果

`results.jsonl` の 1 行が 1 対戦です。`winner` には勝者の名前が入り、引き分けと未判定では `null` になります。

| `reason` | 対戦の扱い |
| --- | --- |
| `identical` | 正規化した読みが一致したため、LLM に判定を依頼せず引き分け |
| `judged` | 読みが分かれた箇所で、LLM が適切と判定した数が多い方の勝ち。同数なら引き分け |
| `unjudged` | 有効な判定がそろわなかったため、勝敗とレーティングの集計から除外 |

`readings` の A と B は `order` の 1 番目と 2 番目に対応します。`UNKNOWN` は有効な判定で、その箇所では両者に加点しません。

## 出典と利用条件

原文は [HuggingFaceFW/FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) の日本語データから抜粋しました。FineWeb-2 はデータベースとして [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/) の下で提供されており、[Common Crawl 利用規約](https://commoncrawl.org/terms-of-use) も適用されます。

Yomi Arena の MIT ライセンスはソフトウェアに適用されます。個々の文章を利用する際は、`results.jsonl` の `source_url` に記載された元サイトの権利や利用条件を確認してください。
