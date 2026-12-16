# 研究モード v2（Research Mode v2）

[English](RESEARCH.md) · **日本語** · [MCP ツール一覧](SPEC.md#7-unified-mcp-server)

研究モードは主張の出現箇所ごとに原文と前提条件を保持します。提案側のモデルが結果を提示し、別のモデルが査読します。外部検証器から得た証拠はホストが記録します。査読での承認と機械検証の成功は、台帳上で区別されます。

## 1. 2 本の論文を探索する

空のディレクトリで次の例を試してください。2 本の論文は同じ閾値を使いますが、変数は別々に導入されています。

```bash
mkdir -p papers
printf '%s\n' 'Assumption: x < 1.' 'Theorem: The upper estimate holds.' > papers/a.md
printf '%s\n' 'Assumption: y >= 1.' 'Theorem: The lower estimate holds.' > papers/b.md
babelea research-ingest papers library.bpack --pack papers
babelea research-query library.bpack 'upper lower estimate' --mode explore --budget 600
```

出力の `occ=` が出現 ID です。以下の ID は上記のファイル名とバイト列に対応します。まず両方の出典を調べ、2 つの変数が同じ量を指す場合だけ別名関係を指定します。

```bash
A=1295378571427301373
B=13384681966737912375
babelea research-compose library.bpack --roots "$A,$B" \
  --aliases '[[{"binder_occ":"5167241828083978516","symbol":"x"},{"binder_occ":"8736179444090374606","symbol":"y"}]]'
babelea research-frontier library.bpack --targets "$A,$B" --limit 5
babelea research-inspect-claim library.bpack --occ "$A"
```

別名を指定すると `x < 1` と `1 ≤ y` が矛盾し、2 つの仮定の ID が極小充足不能コア（MUC）になります。`--aliases` を省略すると変数は独立し、結果は `sat_fragment` です。`research-frontier` で次の検証を選び、提案前に `research-inspect-claim` で証拠を確認します。

## 2. CLI の仕様

```text
babelea research-ingest INPUT PACK [--pack NAME]
babelea research-query PACK [--] QUERY [--ledger FILE] [--scope SCOPE] [--mode MODE] [--budget N] [--top-k N]
babelea research-inspect-claim PACK --occ IDS [--ledger FILE] [--scope SCOPE]
babelea research-witness LEDGER [--pack PACK] --occ IDS [--scope SCOPE] [--actor ACTOR] [--action ACTION] [ACTION_FLAGS]
babelea research-check LEDGER [--pack PACK] --occ IDS [--scope SCOPE] [--actor FAMILY:PRINCIPAL:verifier] --proposal EPOCH --subject-sha256 HEX --plan-sha256 HEX (--result-sha256 HEX | --artifact-file PATH) --outcome OUTCOME
babelea research-compose PACK [--ledger FILE] [--scope SCOPE] [--roots IDS] [--aliases JSON] [--confirmed-atoms JSON] [--scopes JSON] [--json JSON|-]
babelea research-diff --old OLD.bpack --new NEW.bpack [--ledger FILE] [--json]
babelea research-frontier PACK [--ledger FILE] [--scope SCOPE] [--targets IDS] [--requires JSON] [--limit N] [--json JSON|-]
```

`PACK` は `.bpack` ファイルです。取り込み時のパック名は既定で `research` です。単一のパックを読み取るコマンドは `--ledger` を省略すると同じディレクトリの `<stem>.jsonl` を参照し、ファイルがなければ空の台帳として扱います。`research-diff` で証拠も比較する場合は `--ledger` を指定します。追記用の 2 コマンドは台帳パスを直接受け取り、必要なら新規作成し、イベントと `state` を出力します。

`research-witness --action propose` と `research-check` は、`--pack PACK` で指定したパックか、台帳と同じディレクトリにある同名の `<stem>.bpack` を開き、現在の前提条件を `context_sha256` に反映します。その他の操作（`report`、`challenge`、`accept`、`withdraw`）では、パックを指定した場合か、同名のパックが存在する場合に開きます。パックがない場合の `state` は台帳の履歴だけに基づくため、現在の前提条件は検証できません。

- `IDS` は符号なし 64 ビット ID のカンマ区切りで、10 進数と `0x` / `0X` 付き 16 進数が使えます。1〜128 個の ID を整列して重複を除き、厳密な `Scope` と組み合わせたものがリビジョンです。複数 ID をまとめた証拠は個々の主張を証明しません。JSON では 2⁵³−1 を超える値の丸めを防ぐため、10 進文字列を使います。
- `SCOPE` には `run.dtype=fp32,run.seed=42` または次の等価な配列を指定します。`(slot, dimension)` の組は最大 128 個で、重複は許されず、保存前に整列されます。通常のキーと値には英数字、アンダースコア、ピリオド、ハイフンを 1〜64 文字使えます。代入式を含まない自由文は `legacy.text` の完全一致条件 1 件になります。省略時は空です。検索文からスコープは推測しません。
- グラフ用の 2 コマンドは `--json` または `--json -` でオブジェクトを受け取ります。オプションが `--ledger` と `--scope` のみの場合は標準入力からも読み取れます（上限 4 MiB）。後述の MCP と同じグラフ項目を使い、台帳は `--ledger` で指定します。同じ項目の重複指定はできません。`--roots`、`--targets`、`--answers` には JSON 配列も使えます。

```json
[{"slot":"run","dimension":"dtype","value":"fp32"},{"slot":"run","dimension":"seed","value":"42"}]
```

### 検索と詳細確認

`research-query` の既定値は `explore`、512 BPE トークン、`top_k=32` です。出力の末尾に改行を追加しません。ラベル、ID、証拠、区切り、必須の前提をすべて予算に含め、収まらない組は省きます。

| モード | 取得内容 |
|---|---|
| `explore` | 主張の候補、予想、関連証拠。繰り返し引用された言い換えの重みを下げる |
| `counterexample` | 否定的な証拠や反例を優先 |
| `ml` | 実験、再現結果、再試行可能な環境障害を優先 |
| `proof` | 指定したスコープで証明の前提に使える主張と、その依存関係をたどった前提一式 |

証明用の主張には、削除されていない曖昧さのない単一出現のリビジョン、現在の提案、`formal_pass`、未解決の異議がないこと、必要な査読の完了が求められます。仮定以外の前提にも同じ条件が適用されます。明確で有効な仮定は異議や反証などに阻まれていなければ条件として含められます。単一出現への反証は同一スコープまたはスコープ未指定の場合に競合します。スコープ未指定の検索では全スコープの反証を確認します。`OCR_AMBIGUOUS`、`UNRESOLVED_REF`、`PROOF_LOCAL`、`TRUNCATED_SPAN`、`MACRO_UNEXPANDED` のいずれかがあると前提に使えません。

## 3. 異なるモデルによる提案と査読

次のサーバーを別々のプロセスで起動し、それぞれ担当エージェントだけを接続します。

```bash
babelea serve library.bpack --actor alpha:alice:proposer
babelea serve library.bpack --actor beta:bob:auditor
```

ホストは `--actor FAMILY:PRINCIPAL:ROLE` で `Actor { family, principal, role }` を固定します。`serve` と `research-witness` は引数がなければ `BABELEA_RESEARCH_ACTOR`、さらに未設定なら `anonymous:anonymous:reporter` を使います。MCP の引数ではアクターを指定したり `check` を送信したりできません。各エージェントから検証用 CLI、台帳への直接書き込み、他者の通信経路を隔離してください。アクター名はホストが割り当てる識別子であり、モデル認証機能や他のメモリツールの権限制御機能はありません。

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

ホストは実際に検証を行い、その結果を確認してください。`research-check` は検証結果（レシート）を記録し、指定されたファイルをハッシュ化できます。検証計画そのものは実行しません。環境変数にかかわらず、既定のアクターは `host:runner:verifier` です。検証対象、計画、結果のハッシュに全桁ゼロは使えません。提案のエポック、検証対象、リビジョンは現在の提案と一致する必要があります。

| `--action` / MCP `action` | 役割と CLI 引数 | 効果 |
|---|---|---|
| `propose` | proposer、`--subject-sha256 HEX [--answers IDS] [--note TEXT]` | 新しい提案を開始。未解決の異議があれば、該当するエポックの集合を過不足なく指定し、説明を添える。以前の承認と検証成功は解除される |
| `challenge` | auditor、`--proposal EPOCH --objection TEXT` | 空でない異議を記録し、承認と検証成功を解除。保留は最大 128 件 |
| `accept` | auditor、`--proposal EPOCH` | 全異議の後に提出された新しい提案が対象。大文字小文字を区別せず、family と principal の両方が提案者と異なることが必要。保留を解消し `reviewed` にする |
| `withdraw` | 元の提案者、`--proposal EPOCH` | 現在の提案と検証成功を取り消す。履歴と未解決の異議は残る |
| `report`（既定） | 全員、`--outcome env_fail\|inconclusive\|counterexample_candidate [--note TEXT] [--artifact-sha256 HEX]` | 観察報告のみ。`env_fail` なら再試行可能にする |

すべての提案に独立した査読を推奨します。状態遷移の規則で査読が必須になるのは、異議または検証失敗の後です。異議のない提案は承認前でも形式検証の成功を記録できます。注記と異議はそれぞれ最大 4 KiB です。

| ホストの検証結果 | 状態の変化 |
|---|---|
| `formal_pass` | 異議解消と必要な査読の完了後に `formal` を設定 |
| `reproduced` | この条件での実験再現を記録。形式証明の資格は付与しない |
| `check_failed` | 異議と同様に保留。失敗イベントのエポックに回答し、再査読と再検証を行う |
| `refuted` | このリビジョンに持続する反証を記録し、検証成功を解除 |
| `env_fail` | 反例と区別して再試行可能にする |

## 4. 統合 MCP の仕様

研究用の 6 ツールのうち、差分比較以外の 5 ツールは起動時に指定した研究パックを参照します。応答は `result.structuredContent` から取得します。以下は 1 行 1 リクエストで、3 行目は観察報告を追記します。

```jsonl
{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"babelea_research_query","arguments":{"query":"upper estimate","mode":"explore","budget_tokens":600}}}
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"babelea_research_inspect_claim","arguments":{"occ_id":"1295378571427301373"}}}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"babelea_research_record_witness","arguments":{"occ_id":"1295378571427301373","action":"report","outcome":"inconclusive","note":"Awaiting the checker."}}}
```

差分比較以外の共通の任意項目は `scope`、`ledger_path`、`snapshot` です。台帳は同じディレクトリ内の `.jsonl` または `.bledger` に限られ、既定は `<stem>.jsonl` です。返された `shard_sha256` と `ledger_head_sha256` を含む `snapshot` を次回の引数に渡すと古い状態での要求を検出できます。追記のたびに更新してください。スナップショットを指定しても削除状態は固定されません。

- `babelea_research_query` は空白だけでない `query` が必須です。任意の `mode`、`budget_tokens`、`top_k` は CLI と同じ既定値です。MCP での数値の上限は順に 131072 と 4096 です。応答は `rendered`、`total_tokens`、`ledger_epoch`、`snapshot` で、予算の対象は `rendered` だけです。
- `babelea_research_record_witness` は `occ_id` または `occ_ids`（1〜128 件）の片方だけを指定します。上のアクション表に従い `subject_sha256`、`answers`（エポックの配列）、`note`、`proposal`（エポック文字列）、`objection`、`outcome`、`artifact_sha256` のうち必要な項目だけを同じ階層に並べます。イベント、リビジョンの `state`、新しい `snapshot` が返ります。
- `babelea_research_inspect_claim`  は `occ_id` または `occ_ids` を受け取ります。応答は `occ_id`、`doc_id`、`source_sha256`、`extracted_sha256`、`extractor_id`、`structure_version`、`scope_path`、`role`、`text`、`byte_span`、`uncertainty_flags`、`dependencies`（各要素に `kind`、`to_occ`）、`scope`、`tombstoned`、`proof_eligible`、`state`、`ledger_epoch`、`events`、`snapshot` です。履歴には対象の出現に関係する全イベントを含みます。最上位の適格性判定には前提条件も反映されます。

追記時の `state` には、値がない場合に null となる `proposal`、`author`、`subject_sha256`、保留エポックの配列 `pending`、`last_epoch`、真偽値 `require_review`、`reviewed`、`formal`、`reproduced`、`refuted`、`retryable`、`proof_eligible` が含まれます。`context_sha256` は提案時の証明の前提を表し、現在の前提と異なる場合は `stale_context` が真になります。

### `research-diff` / `babelea_research_diff`

`old_bpack_path` に旧版を、`new_bpack_path` に新版（既定は起動時のパック）を指定します。両方のパックと付随ファイルは同じディレクトリ内に置きます。文書と出現の追加・削除・維持に加え、同一 ID で必須の前提が変化した出現を `retained_but_context_drifted` に表示します。任意の `ledger_path` を指定すると提案を `preserved_revisions` と `invalidated_revisions` に分類します。後者は `recheck_queue` と同じ内容です。比較では台帳を更新しません。

提案と検証では台帳と同名の `.bpack` を読み込みます。名前が異なる場合は `--pack PACK` で指定します。v3 の提案と検証には、整列済みの出現 ID、スコープ、推移的に必要な前提を含む `context_sha256` が必須です。無関係な論文の追加では変わりません。v2 の台帳は保管し、別の台帳で改めて提案と検証を行ってください。

### `research-compose` / `babelea_research_compose`

```json
{
  "roots": ["1295378571427301373", "13384681966737912375"],
  "aliases": [[
    {"binder_occ":"5167241828083978516","symbol":"x"},
    {"binder_occ":"8736179444090374606","symbol":"y"}
  ]],
  "confirmed_atoms": [{
    "occ_id":"5167241828083978516",
    "lhs":{"symbol":{"binder_occ":"5167241828083978516","symbol":"x"}},
    "op":"lt", "rhs":{"decimal":"1"}
  }],
  "scopes": [{
    "occ_id":"5167241828083978516",
    "binding":{"slot":"run","dimension":"dtype","value":"fp32"}
  }]
}
```

`roots` には異なる ID を 2〜32 個指定します。必須の依存先を含めて最大 512 件の出現、制約の出典は最大 128 グループです。他のグラフ項目は任意です。

- `aliases` は既知の `{binder_occ,symbol}` を各 2〜512 組含む、互いに重ならないグループを最大 512 個受け取ります。論文をまたいで同じ綴りの記号を自動的に同一視しません。
- `confirmed_atoms` は実数上の仮の制約を最大 2048 行追加します。`occ_id` と変数の束縛元は依存閉包内に限ります。`op` は `lt`、`le`、`eq`、`ne` のいずれかです。各オペランドには束縛された記号、または整数部最大 18 桁、小数部最大 12 桁の符号付き 10 進文字列を指定します。指数表記は使えません。
- `scopes` は出現別のカテゴリー条件を最大 512 件追加します。同一の slot と dimension に異なる値を指定すると矛盾します。単数形の `scope` は台帳の証拠を選択します。

応答は `status`、`snapshot`、`closure`、`active_atoms`、`active_scopes`、`unmapped`、`open_occ_ids`、`unsupported`、`core_occ_ids` です。`unsat` では他に未対応の制約があっても、出典の出現単位で包含極小の矛盾集合を返します。矛盾が見つからず、制約が空か未対応の項目があれば `unknown` です。`sat_fragment` は対応範囲内で整合することだけを示します。いずれも定理の証明にはなりません。

仮定と場合分けでは、同じ向きの連鎖不等式や区間を含むインライン数式の連言を扱えます。数式や接続表現を解釈できない場合、その出現全体からの自動抽出を見送ります。文章で指定された条件は `prose_qualifier` として未解決のまま残ります。`For $x > 0$, $y > 0$.` のような条件文からは無条件の制約を抽出しません。前提として参照する補題には個別の検証が必要です。

### `research-frontier` / `babelea_research_frontier`

```json
{
  "targets":["13384681966737912375"],
  "requires":[{"claim":"13384681966737912375","premise":"1295378571427301373"}],
  "limit":5
}
```

全項目が任意です。`targets` は対象とその前提を選択します（空なら全件）。`requires` は `Requires`、`CaseOf`、`Defines` に加えて主張から必須の前提への辺を追加します。未知の ID や循環がグラフ内のどこかにあればエラーです。`limit` は 1〜100 件で既定は 20 件です。

`actions` の各項目は `occ_id`、`action`（`check`、`retry`、`resolve`）、`restored`（その 1 件の解決で再び使える検証済みの依存先の数）、`newly_ready`（新たに検証可能になる他の主張の数）を含みます。両件数の合計、復帰件数、異議、再試行、出現 ID の順で優先順位を決めます。ひし形の依存関係で前提を共有しても重複計上しません。`threatened` は `{occ_id,reason}` の配列で、理由の配列には `refuted_dependency` や `challenged_dependency` が入ります。影響を受けた結論は再評価が必要です。`unsupported` の ID と `snapshot` も返ります。

## 5. 保存形式と常駐処理

- ディレクトリ内の UTF-8 ファイルをパス順に読み、シンボリックリンクはスキップします。対応拡張子は `.md`、`.markdown`、`.tex`、`.latex`、`.txt`、`.html`、`.htm` です。上限は 4096 文書、64 MiB、250000 出現、1000000 辺です。科学論文 HTML では KaTeX、MathJax、ar5iv の TeX 注釈を保持し、重複表示用の部分を取り除きます。元の HTML は別途保存してください。PDF のレイアウト復元や任意の TeX マクロ実行は行いません。
- `tex-comments/2` と `research-html/2` は定理、仮定、証明の境界を保持します。環境の先頭にあるラベルは仮定または定理の結論のまとまりを指します。定理、仮定、定義を明示的に前提とする参照（例 `By \Cref{lem:1}` や ar5iv の「By Lemma 1」リンク）はグループ全体に依存します。種別のない `By \ref{...}` は通常の参照として扱います。文献の引用、ページ参照、注記、例は必須の前提にはなりません。HTML の参照先が存在しない場合は `UNRESOLVED_REF` が付きます。
- LaTeX プロジェクトは、直下に `\begin{document}` を含むメインの `.tex` ファイルが 1 つあるディレクトリを指定します。`\input{section}` や `\include{section.tex}` はメインファイルに 1 行ずつ記述します。各ファイルの ID と抽出テキスト内のバイト範囲を保持し、本文のファイル間でラベルと `% babelea:requires` を解決します。重複ラベルは未解決のままです。メインファイルが複数ある場合や、入れ子、重複、欠落、ディレクトリ外への読み込みがある場合は各ファイルを個別に解析します。
- 共有するのはプリアンブルで安全性を確認できた引数なしの記号定義だけです。ローカルの `.sty` は取り込み上限に含め、メタデータとしてのみ読みます。TeX は実行しません。定義を変更すると、その記号を使うファイルとそれに依存する主張の証明コンテキストが変わります。旧版を保存し、再取り込み後に `research-diff` で再検証キューを確認してください。
- `.bpack` v2、`.bsrc`、`.bres` v1 は一緒に再構築します。`FactId` と `occ_id` は同じです。`.bsrc` は抽出した UTF-8 文書を改行 2 個で連結します。`ResearchDocIR` のバイト範囲は文書内の半開区間で、パックのオフセットは全体基準です。`.bres` は `BRES 01 00 00 00` で始まり、パックとコーパスのダイジェスト、構造、依存辺、複製判定用のスケッチ、型付き索引を保持し、末尾に SHA-256 を付けて最後に公開します。
- `MathRelIndex` は比較の向きの違いや、`ρ₂` と `\rho_{2}` のような Unicode と LaTeX の表記差を吸収します。`ColdStartIndex` は 24 バンドの MinHash LSH と保護対象の条件を使い、各出現を残したまま反復引用の順位を下げます。
- `EvidenceLedger` v3 はストアのロック下で正規化した JSON Lines を追記します。各行に `version`、`epoch`、`previous`、`revision`（`occ_ids` と `scope`）、`actor`、`event`、`sha256` を格納します。v1 の履歴は観察記録として読み取れますが、検証レシートには使えません。台帳と信頼できる最新ハッシュを別々に保護してください。
- 常駐 MCP は検証済みの世代を再利用し、サイドカーの変更、`.btomb` とオーバーレイでの削除、台帳の更新を反映します。削除済みの出現は詳細を確認できますが証明の前提から外れます。上記 2 文書の例で Apple Silicon 上のリリースビルドを使い、起動後に標準入出力で各 100 回測定した往復時間の中央値は検索が約 0.16 ms、詳細確認が約 0.10 ms でした。起動時間を除くこの測定値はコーパスの規模、機器、処理内容に依存します。
