<p align="center">
  <img src="assets/babelea-icon.svg" alt="Babelea" width="128" height="128" />
</p>

<h1 align="center">Babelea Preview（+ 自動研究 Research Mode）</h1>

<p align="center">
  <strong>LLMエージェントのための次世代RAG・自律研究エンジン</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /></a>
  <a href="https://github.com/am0921/Babelea-preview/actions/workflows/ci.yml"><img src="https://img.shields.io/badge/CI-GitHub_Actions-blue.svg" alt="CI" /></a>
</p>

<p align="center"><a href="README.md">English</a> | <strong>日本語</strong></p>

---

この[プレビュー版](https://github.com/am0921/Babelea-preview)は、[Babelea](https://github.com/Babelea/Babelea) とそのフォーク [deshihito/Babelea-preview](https://github.com/deshihito/Babelea-preview) をベースに、ローカルメモリ、コード検索、**研究モード v2（Research Mode v2）** を Rust ライブラリ、CLI、MCP サーバーから利用できるようにしたものです。

- BPE トークン予算に合わせて事実、会話、出典の原文をまとめます。埋め込み用の外部サービスは不要で、直接依存するクレートは `tiktoken-rs` だけです。
- Sigma は呼び出し元の追跡、制約検査、引用の照合、知識スナップショットの差分表示とマージに対応します。`BproofCertificate` は **64 バイトのヘッダー**、スパン情報、**4 KiB の原文ページ**単位の Merkle 包含証明から成ります。SHA-256 は対応 CPU で x86 SHA-NI または ARMv8 SHA2 を使います。
- 論文を前提条件とともに検索し、LaTeX と Unicode の数式を照合します。異なるモデルによる査読とホストの検証結果を SHA-256 ハッシュチェーンに記録します。詳細は[研究モード v2 ガイド](docs/RESEARCH.ja.md)を参照してください。

## インストール

```bash
cargo install --locked --git https://github.com/am0921/Babelea-preview   # CLI / MCPサーバー
cargo add babelea --git https://github.com/am0921/Babelea-preview   # Rustライブラリ
```

Rust 1.85以降。インストールはソースビルドです。
Upstream Preview版は `https://github.com/deshihito/Babelea-preview` 、本家安定版は `cargo install babelea` 。

## 使い方

### 研究モード v2

空のディレクトリで、別々の仮定を持つ短い論文を 2 本作成します。

```bash
mkdir -p papers
printf '%s\n' 'Assumption: x < 1.' 'Theorem: The upper estimate holds.' > papers/a.md
printf '%s\n' 'Assumption: y >= 1.' 'Theorem: The lower estimate holds.' > papers/b.md
babelea research-ingest papers library.bpack --pack papers
babelea research-query library.bpack 'upper lower estimate' --mode explore --budget 600
```

ファイルを変更した場合は出力の `occ=` から ID を取り直してください。`x` と `y` を同一視すると仮定が矛盾し、`research-compose` は `unsat` と極小充足不能コア（MUC）を返します。`research-frontier` は依存関係 DAG 上で次の検証に優先順位を付け、異議や反証の影響が及ぶ主張を示します。

```bash
A=1295378571427301373
B=13384681966737912375
babelea research-compose library.bpack --roots "$A,$B" \
  --aliases '[[{"binder_occ":"5167241828083978516","symbol":"x"},{"binder_occ":"8736179444090374606","symbol":"y"}]]'
babelea research-frontier library.bpack --targets "$A,$B" --limit 5
babelea research-inspect-claim library.bpack --occ "$A"
```

以下は空の台帳に順番に追記する例です。`SUBJECT` と `REVISED` には原稿と修正版の SHA-256（16 進数 64 桁）を設定します。共有台帳では 1、2、3 を各応答の実際のエポックに置き換えてください。モデルごとに別のプロセスを使います。

```bash
babelea research-witness library.jsonl --occ "$A" --actor alpha:alice:proposer \
  --action propose --subject-sha256 "$SUBJECT"
babelea research-witness library.jsonl --occ "$A" --actor beta:bob:auditor \
  --action challenge --proposal 1 --objection 'Justify the strict upper bound.'
babelea research-witness library.jsonl --occ "$A" --actor alpha:alice:proposer \
  --action propose --subject-sha256 "$REVISED" --answers 2 --note 'Added the strict-bound case.'
babelea research-witness library.jsonl --occ "$A" --actor beta:bob:auditor \
  --action accept --proposal 3
```

承認により `reviewed` になります。外部検証器の実行と結果の記録は信頼できるホストだけが行います。`PLAN` に検証計画のハッシュ、`RESULT_FILE` に結果ファイル、`OUTCOME` に実際の結果（形式検証の成功なら `formal_pass`、反例の確定なら `refuted`）を設定します。

```bash
babelea research-check library.jsonl --occ "$A" --actor host:runner:verifier \
  --proposal 3 --subject-sha256 "$REVISED" --plan-sha256 "$PLAN" \
  --artifact-file "$RESULT_FILE" --outcome "$OUTCOME"
babelea research-query library.bpack 'upper estimate' --mode proof --ledger library.jsonl
```

### Wave L · Swarm Harness

`research-query` は `[Claim occ=17] [unproved_hole challenged]` のように注意点を表示します。探索・ML モードでは上位候補を選ぶ前に、停滞した枝や反証された枝の順位を下げます。`babelea swarm run.bswarm --json -` または MCP の `babelea_swarm`（`plan`、`get`、`report`、`seal`）で複数のワーカーを連携させます。[Lean-Orange V2](docs/RESEARCH.ja.md#wave-l--swarm-harness) は探索領域を分散し、チケット順に結果を確定します。`research-query` に `--swarm run.bswarm --ticket <HEX>` を付けると、避けるべき手法を確認できます。

### 研究パックの更新を確認する

研究用の 8 個のサブコマンドのうち、`research-diff` は 2 世代のパックを読み取り専用で比較します。更新後の資料を別名で取り込み、旧版の台帳を指定します。

```bash
babelea research-ingest papers updated.bpack --pack papers
babelea research-diff --old library.bpack --new updated.bpack --ledger library.jsonl --json
```

`recheck_queue` には出現が消えた提案や必須の依存関係が変わった提案が入ります。新しいパックに対する提案・検証では `--pack updated.bpack` を付けてください。MCP の `babelea_research_diff` は同じディレクトリの `old_bpack_path`、`new_bpack_path`、任意の `ledger_path` を受け取ります。

### CLIで通常のメモリを試す

```bash
echo "Prod moved to Tokyo region in December." > notes.txt
echo "The staging environment runs in Osaka." >> notes.txt

# ノートをメモリファイルへコンパイルする
babelea export notes.txt knowledge.bpack --pack notes

# 質問する
babelea query-pack knowledge.bpack "What region is prod in?" --budget 256 --show-pack
# -> Prod moved to Tokyo region in December.
```

### 統合 MCP サーバー

`babelea serve` は 6 個の `babelea_research_*` を含む [30 個のツール](docs/SPEC.md#7-unified-mcp-server)を公開します。任意の `--actor family:principal:role` でプロセスの役割を固定します。この引数と `BABELEA_RESEARCH_ACTOR` を省略すると、証拠台帳への追記は観察報告に限られます。

```json
{
  "mcpServers": {
    "babelea": {
      "command": "babelea",
      "args": ["serve", "/abs/path/to/library.bpack", "--actor", "alpha:alice:proposer"]
    }
  }
}
```

`babelea_research_query` の引数例です。監査側は `beta:bob:auditor` で別途起動します。

```json
{"query":"upper estimate","mode":"explore","budget_tokens":600,"top_k":32}
```

出典の確認には `babelea_research_inspect_claim`、提案や査読の記録には `babelea_research_record_witness` を使います。`babelea_research_compose` と `babelea_research_frontier` の引数は[研究ガイド](docs/RESEARCH.ja.md)に掲載しています。検証結果の登録はホストの CLI に限ります。

Codex CLI、T3 Code、Claude Code、Hermes Agent 向けの既製セットアップと `AGENTS.md` ルーティングテンプレートは [`integrations/`](integrations/README.md) および [`integrations/codex/AGENTS.example.md`](integrations/codex/AGENTS.example.md) に用意されています。

### プロジェクト知識として

```bash
babelea sync ./src project_code.bpack
babelea query-pack project_code.bpack "Which worker handles batch jobs?" --budget 256 --show-pack
```

### Rustライブラリとして

```rust
use babelea::memory::{MemoryConfig, MemoryIndex};
use babelea::tokenizer::O200kTokenizer;

let tok = O200kTokenizer::new();
let mut mem = MemoryIndex::new();
mem.add_turn(&tok, "s1", "t1", 19800, "Alice: I started learning pottery last week.");
mem.add_turn(&tok, "s2", "t2", 19807, "Bob: How is the ceramic mug coming along?");

let pack = mem.retrieve_and_pack(&tok, "What hobby did Alice pick up?", &MemoryConfig::default());
assert!(pack.total_tokens <= 500);
```

## ベンチマーク

| ベンチマーク | TURN | MEAN | SESSION |
|---|---:|---:|---:|
| LoCoMo（1,978問） | 88.1% | 91.6% | 96.4% |
| LongMemEval-S（479問） | 96.9% | 97.9% | 98.2% |

上表は従来のメモリ検索の評価値です。手元のパックは `babelea bench library.bpack --iters 10` で計測できます。

[Wave K2 の測定結果（英語）](docs/BENCHMARKS.md) に、7 種類の検索評価、回答を控える判断の誤り、研究モードの規模別の処理時間とメモリ使用量をまとめています。

## フォークの方針と対象範囲

`am0921/Babelea-preview`（`0.3.0-am0921`、`publish = false`）は独立した研究・開発用フォークです。決定的な検索、多言語のコード解析、研究モード v2、複数エージェントの協調に注力します。未接続の WASM、FFI、BVocab、SigmaBench、CSR は削除しました。上流や他のフォークとのバイナリ互換性・API 互換性は保証しません。変更は実測で効果とコストを確認してから採用します。

## 保存形式と互換性

| ファイル | 現行形式 | 読み込み時の注意 |
|---|---|---|
| `.bpack` | v2 | 検索索引。対応する原文と一緒に管理します。 |
| `.bsrc` | ダイジェストで照合 | パックと同じ世代の原文を使います。 |
| `.btomb` | v2 | v1 はエラーで停止します。削除済みの事実が復活するため、サイドカーを消さずに原典からパックを再構築してください。 |
| `.bmanifest` | v3 | バイナリ形式の取り込みマニフェストです。 |
| `.bmem` | v3 | メモリパックです。 |
| `.bsync` | テキスト | コード同期用です。`.bmanifest` とは別のパスを使います。 |
| 台帳（`.jsonl`） | v3 | ハッシュで連結したイベント列です。v1 は観察記録としてのみ扱います。 |

## ドキュメント

- [自動研究ガイド（日本語）](docs/RESEARCH.ja.md) · [Research Mode Guide (EN)](docs/RESEARCH.md) — 自律研究ループの設計、`.bres` サイドカー、`EvidenceLedger`、Research Mode v2 MCPツール仕様
- [仕様](docs/SPEC.md) — バイナリフォーマット、Write-Timeパイプライン、Sigma・Research契約の詳細
- [連携](integrations/README.md) · [Codex / 自動研究 `AGENTS.md`](integrations/codex/AGENTS.example.md) — Codex CLI、T3 Code、Claude Code、Hermes Agent、MCPのセットアップ
- [Upstream Preview (`deshihito/Babelea-preview`)](https://github.com/deshihito/Babelea-preview) · [本家Babelea](https://github.com/Babelea/Babelea)
- [変更履歴](CHANGELOG.md) · [貢献](CONTRIBUTING.md) · [セキュリティ](SECURITY.md)

## ライセンス

[MIT](LICENSE)
