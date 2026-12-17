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
babelea research-query PACK [--] QUERY [--ledger FILE] [--scope SCOPE] [--mode MODE] [--budget N] [--top-k N] [--swarm run.bswarm --ticket HEX]
babelea research-inspect-claim PACK --occ IDS [--ledger FILE] [--scope SCOPE]
babelea research-witness LEDGER [--expected-head HEX] [--pack PACK] (--occ IDS | --task SLUG) [--context-sha256 HEX] [--scope SCOPE] [--actor ACTOR] [--action ACTION] [ACTION_FLAGS]
babelea research-check LEDGER [--expected-head HEX] [--pack PACK] (--occ IDS | --task SLUG) [--context-sha256 HEX] [--scope SCOPE] [--actor FAMILY:PRINCIPAL:verifier] --proposal EPOCH (--subject-sha256 HEX | --subject-file PATH) --plan-sha256 HEX (--result-sha256 HEX | --artifact-file PATH) --outcome OUTCOME
babelea research-check LEDGER [--expected-head HEX] (--occ IDS | --task SLUG) [--scope SCOPE] --gate [--pack PACK] [--context-sha256 HEX] [--subject-sha256 HEX | --subject-file PATH] [--plan-sha256 HEX]
babelea research-compose PACK [--ledger FILE] [--scope SCOPE] [--roots IDS] [--aliases JSON] [--confirmed-atoms JSON] [--scopes JSON] [--json JSON|-]
babelea research-diff --old OLD.bpack --new NEW.bpack [--ledger FILE] [--json]
babelea research-frontier PACK [--ledger FILE] [--scope SCOPE] [--targets IDS] [--requires JSON] [--limit N] [--json JSON|-]
```

`PACK` は `.bpack` ファイルです。取り込み時のパック名は既定で `research` です。単一のパックを読み取るコマンドは `--ledger` を省略すると同じディレクトリの `<stem>.jsonl` を参照し、ファイルがなければ空の台帳として扱います。`research-diff` で証拠も比較する場合は `--ledger` を指定します。追記用の 2 コマンドは台帳パスを直接受け取り、必要なら新規作成し、イベントと `state` を出力します。

`--occ` の場合、`research-witness --action propose` と `research-check` は、`--pack PACK` で指定したパックか、台帳と同じディレクトリにある同名の `<stem>.bpack` を開き、現在の前提条件を `context_sha256` に反映します。その他の操作（`report`、`challenge`、`accept`、`withdraw`）では、パックを指定した場合か、同名のパックが存在する場合に開きます。パックがない場合の `state` は台帳の履歴だけに基づくため、現在の前提条件は検証できません。

- `IDS` は符号なし 64 ビット ID のカンマ区切りで、10 進数と `0x` / `0X` 付き 16 進数が使えます。1〜128 個の ID を整列して重複を除き、厳密な `Scope` と組み合わせたものがリビジョンです。複数 ID をまとめた証拠は個々の主張を証明しません。JSON では 2⁵³−1 を超える値の丸めを防ぐため、10 進文字列を使います。
- `SCOPE` には `run.dtype=fp32,run.seed=42` または次の等価な配列を指定します。`(slot, dimension)` の組は最大 128 個で、重複は許されず、保存前に整列されます。通常のキーと値には英数字、アンダースコア、ピリオド、ハイフンを 1〜64 文字使えます。代入式を含まない自由文は `legacy.text` の完全一致条件 1 件になります。省略時は空です。検索文からスコープは推測しません。
- グラフ用の 2 コマンドは `--json OBJECT` または `--json -` でオブジェクトを受け取ります。オプションが `--ledger` と `--scope` のみの場合は標準入力からも読み取れます（上限 4 MiB）。後述の MCP と同じグラフ項目を使い、台帳は `--ledger` で指定します。同じ項目の重複指定はできません。`--roots`、`--targets`、`--answers` には JSON 配列も使えます。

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

### Wave L · Swarm Harness

`research-query` は注意すべき状態がある場合だけ、`[Claim occ=17] [unproved_hole challenged stalled]` のように 2 組目の角括弧を付けます。ラベルもトークン予算に含み、順序は `unproved_hole untrusted_axiom unresolved_ref vacuous stale challenged refuted stalled` です。同じ出現・スコープで最後に有効な形式検証または再現確認に成功してから、結論の出ない報告、未解決の異議、検証失敗の合計が 2 件以上になると `stalled` が付きます。

`explore` と `ml` は類似グループ内の順位付けと `--top-k` の前に、スコアを `(1 + min(停滞件数, 5))²` で割ります。主張自体または必須の前提が反証された場合はさらに 16 で割り、ML の証拠による加点も省きます。反例を優先するには `counterexample` を使います。証明の適格条件は変わりません。

`babelea swarm run.bswarm --json -` の標準入力に JSON を渡すか、MCP の `babelea_swarm` を使います。複数のワーカーが 1 つの `.bswarm` を共有し、更新はアトミックに行われます。`plan` でチケットを割り当て、`get` で状況を確認し、`report` で結果を提出します。`seal` は結果を到着順によらずチケット順に確定します。

Lean-Orange V2 は同じウェーブ内で割り当ての少ない探索領域（basin）を優先し、次に `(1 + min(g_eff, 31) + 8*prev_progress) / ((1 + p_branch) * (1 + p_basin)^2)` で候補を比較します。割り当ての対象は今回の計画または研究フロンティアに含まれる枝に限ります。進捗による加点は、進捗報告を確定した直後の 1 ウェーブだけ有効です。対象または計画のダイジェストが変わるとその枝の履歴が、コンテキストのダイジェストが変わると実行全体の割り当て履歴がリセットされます。実効利得には、その枝を必須とする後続タスクを解放する効果も含みます。枝の除外は必須の依存関係を通じて伝播し、独立した別解は残ります。

`research-query` に `--swarm run.bswarm --ticket <HEX>` を付けると、過去に失敗した手法を `[avoid approach=... reason=... ref=...]` として参照できます。MCP では `babelea_research_query` に `swarm_path` と `swarm_ticket` を両方渡します。スナップショットには、サーバーに紐付いたパックと同じディレクトリ内の通常ファイルを指定します。警告は全文が収まるものを最大 2 件表示し、合計でトークン予算の 5 分の 1 かつ 96 トークン以内に抑えます。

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
| `propose` | proposer、`(--subject-sha256 HEX \| --subject-file PATH) [--require-review] [--answers IDS] [--note TEXT]` | 新しい提案を開始。未解決の異議があれば、該当するエポックの集合を過不足なく指定し、説明を添える。以前の承認と検証成功は解除される |
| `challenge` | auditor、`--proposal EPOCH --objection TEXT` | 空でない異議を記録し、承認と検証成功を解除。保留は最大 128 件 |
| `accept` | auditor、`--proposal EPOCH [--note TEXT]` | 全異議の後に提出された新しい提案が対象。大文字小文字を区別せず、family と principal の両方が提案者と異なることが必要。保留を解消し `reviewed` にする |
| `withdraw` | 元の提案者、`--proposal EPOCH [--note TEXT]` | 現在の提案と検証成功を取り消す。履歴と未解決の異議は残る |
| `report`（既定） | 全員、`--outcome env_fail\|inconclusive\|counterexample_candidate [--note TEXT] [--artifact-sha256 HEX]` | 観察報告のみ。`env_fail` なら再試行可能にする |

査読は提案者が指定した場合と、異議または検証失敗の後に必須となります。異議のない提案は承認前でも形式検証の成功を記録できます。注記と異議はそれぞれ最大 4 KiB です。

| ホストの検証結果 | 状態の変化 |
|---|---|
| `formal_pass` | 形式検証の成功を記録。異議や検証失敗の後は先に異議解消と査読が必要 |
| `reproduced` | この条件での実験再現を記録。形式証明の資格は付与しない |
| `check_failed` | 異議と同様に保留。失敗イベントのエポックに回答し、再査読と再検証を行う |
| `refuted` | このリビジョンに持続する反証を記録し、検証成功を解除 |
| `env_fail` | 反例と区別して再試行可能にする |

### 成果物に対する任意の二モデル仕様監査

機械検証が確認するのは入力された命題です。前提を満たす例が一つもない場合、全称と存在の量化順序が変わった場合、定義が意図からずれた場合、結論を公理として紛れ込ませた場合にも `formal_pass` になることがあります。サブスクリプションまたは ACP のセッションを分け、提案者とモデル系列も主体も異なる監査者が、定義と意図の一致（Def ≈ Intent）、前提を満たす具体例、量化順序、追加公理を調べます。不一致には異議を出し、承認時は確認内容を `--note` に残します。承認と撤回の注記は SHA-256 連鎖に含まれます。注記を省略した場合や査読を指定しない提案では従来の v3 形式を保ちます。

単独利用の既定動作は従来どおりです。提案時に `--require-review` または MCP の `"require_review":true` を指定すると、初回の形式検証が先に成功しても独立した承認まで証明の前提には使えません。異議や検証失敗の後は後続の提案でも査読が必須です。`spec_audited` は、承認済みで形式検証または再現に成功し、反証も保留中の異議もない場合に真になります。単独の形式検証では証明に使えても `spec_audited:false` の場合があります。査読済みの再現結果は成果物のゲートを通過できますが、形式証明の資格は得られません。

設計書などには `--occ` の代わりに `--task` を使います。前後の空白を除いた名前（UTF-8 で 1〜256 バイト）とスコープでリビジョンを識別します。同名のパックは不要です。既定のコンテキストは対象のダイジェストです。外部仕様に結び付ける場合は提案、検証、ゲートで同じ `--context-sha256 HEX` を指定します。両 CLI コマンドは `--subject-file` を逐次読み込みできます。`--subject-sha256` との併用はできません。MCP ではダイジェストを渡します。`ledger_path` はサーバーに設定したディレクトリ内に限定されます。タスクのスナップショットではシャードのダイジェストは全桁ゼロ、台帳の先頭ハッシュは実際の値です。

以下は空の台帳から始め、監査者が `design.md` を確認し、ホストがダイジェスト `$PLAN` に対応する計画を実行して再現成功の記録を `result.log` に保存した場合の例です。実際の提案エポックと検証結果を使ってください。

```bash
babelea research-witness work.jsonl --task parser-v2 --actor alpha:alice:proposer \
  --action propose --require-review --subject-file design.md
babelea research-witness work.jsonl --task parser-v2 --actor beta:bob:auditor \
  --action accept --proposal 1 --note 'Checked definitions, quantifiers and nonempty inputs.'
babelea research-check work.jsonl --task parser-v2 --proposal 1 --subject-file design.md \
  --plan-sha256 "$PLAN" --artifact-file result.log --outcome reproduced
babelea research-check work.jsonl --task parser-v2 --gate --subject-file design.md \
  --plan-sha256 "$PLAN"
```

読み取り専用の `--gate` は `ok`、`proposal`、`reviewed`、`formal`、`reproduced`、`spec_audited`、`stale_context`、`reason` を JSON で返します。現在の提案が監査済みで、コンテキストと指定した対象・計画が一致した場合だけ終了コード 0 となります。計画は現在の提案に対する最後の成功レシートと照合します。それ以外は終了コード 1 で、台帳への追記はありません。公開時には対象ファイルと計画を指定してください。`--occ` では `--pack` または同名のパックから前提の閉包を再計算します。証明に使えるかどうかは別途 proof モードで確認してください。

必須の前提をたどり、対象または前提が削除済み（`tombstoned`）または不確実（`uncertain_occurrence`）ならゲートは失敗します。監査対象外の必須の主張には現在有効な形式証明が必要です。反証、未解決の異議、必要なレビューや証明の欠落があると `unsupported_prerequisites` で失敗します。対象自体は監査済みの再現でも通過できます。

### 信頼境界とプロセスの分離（R-04）

```text
Proposer MCP    babelea serve library.bpack --actor family:alice:proposer
                 | propose / withdraw
                 v
             [ ledger ] <--- accept / challenge --- Independent auditor MCP
                 ^           babelea serve library.bpack --actor family2:bob:auditor
                 | receipt
Host-only CLI   babelea research-check library.jsonl --actor host:runner:verifier ...
                 ^
                 | result + artifact
Isolated host   Lean 4 kernel + axiom policy
```

**記録から検査できること。** ハッシュチェーンで連結の破損や内容との不一致を検出できます。レシートは前提（`context_sha256`）、対象（`subject_sha256`）、検証計画（`plan_sha256`）に結び付きます。MCP の `actor` はサーバー起動時に固定され、`allow_check = false` のため MCP から検証レシートを発行できません。

**ホストが保証すること。** 提案者と査読者には異なるファミリーと本人識別子を割り当て、プロセスと通信経路を分離します。エージェントによる台帳の直接書き換えや検証用 CLI の実行をファイル権限と実行権限で防ぎます。同じ利用者が CLI で役割を自由に名乗れる環境では、署名のない記録だけで本人性や検証の実行を証明できません。

正しい過去の状態まで台帳を切り詰めても、チェーンは整合します。確認済みの末尾イベントの `sha256`（16 進 64 桁、空の台帳は 0 を 64 個）を台帳とは別に保護し、`research-witness` と `research-check`（`--gate` を含む）に `--expected-head HEX` で渡します。形式不正や不一致なら追記せずに失敗します。正当な並行更新でも不一致になるので、変更を確認してから保管値を更新してください。検査対象の台帳から毎回読み直すと巻き戻しを検出できません。

### 外部ホストで Lean 4 カーネルを使う手順（R-08）

1. 分離した Lake プロジェクトで、対象の宣言、ツールチェーン、依存先を含む全インポート、実行引数、許可する公理を固定します。これらを記した計画の SHA-256 を `PLAN` とします。例では `Proof.lean` の末尾に `#print axioms MyProject.target` を加えてから `lean-proof` タスクで提案します。検証前後にファイルのハッシュを提案の `subject_sha256` と照合し、変化したら中止します。
2. ホストで次のコマンドを実行し、実際のバージョン、終了状態、標準出力と標準エラーを `check.log` に保存します。

```sh
lake env lean --version
lake env lean -DwarningAsError=true Proof.lean
```

3. ツールチェーンがなければ `OUTCOME=env_fail`、型エラー、警告、`sorryAx`、未許可の独自公理、対象の公理一覧を確認できない場合は `OUTCOME=check_failed` とします。終了コード 0 で対象の公理がすべて許可されている場合だけ `OUTCOME=formal_pass` とします。信頼できない出力の文字列検索だけで合格にしないでください。
4. 提案のエポックと検証直前の保護済みチェックポイントを使って記録します。追記を確認してチェックポイントを更新し、公開時の `--gate` に新しい値と同じ対象・計画を渡します。

```sh
babelea research-check work.jsonl --task lean-proof --proposal "$EPOCH" \
  --actor host:runner:verifier --expected-head "$HEAD_BEFORE" \
  --subject-file Proof.lean --plan-sha256 "$PLAN" \
  --artifact-file check.log --outcome "$OUTCOME"
```

字句解析は明らかな問題を早期に検出できますが、依存先の公理や展開後の証明は確定できません。実測では独自公理から導いた偽の命題が Lean を通過し、公理検査で失敗しました。検証失敗だけで反例が得られたとは言えません。Lean の実行と仕様の独立査読はサーバーの外で行います。

## 4. 統合 MCP の仕様

出現の操作には起動時の研究パックを使います。タスクの記録には研究用の付随ファイルは不要です。応答は `result.structuredContent` から取得します。以下は 1 行 1 リクエストで、3 行目は観察報告を追記します。

```jsonl
{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"babelea_research_query","arguments":{"query":"upper estimate","mode":"explore","budget_tokens":600}}}
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"babelea_research_inspect_claim","arguments":{"occ_id":"1295378571427301373"}}}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"babelea_research_record_witness","arguments":{"occ_id":"1295378571427301373","action":"report","outcome":"inconclusive","note":"Awaiting the checker."}}}
```

差分比較以外の共通の任意項目は `scope`、`ledger_path`、`snapshot` です。台帳は同じディレクトリ内の `.jsonl` または `.bledger` に限られ、既定は `<stem>.jsonl` です。返された `shard_sha256` と `ledger_head_sha256` を含む `snapshot` を次回の引数に渡すと古い状態での要求を検出できます。追記のたびに更新してください。スナップショットを指定しても削除状態は固定されません。

- `babelea_research_query` は空白だけでない `query` が必須です。任意の `mode`、`budget_tokens`、`top_k` は CLI と同じ既定値です。MCP での数値の上限は順に 131072 と 4096 です。応答は `rendered`、`total_tokens`、`ledger_epoch`、`snapshot` で、予算の対象は `rendered` だけです。
- `babelea_research_record_witness` は `task`、`occ_id`、`occ_ids`（1〜128 件）のいずれか一つだけを指定します。上のアクション表に従い `require_review`、`context_sha256`、`subject_sha256`、`answers`（エポックの配列）、`note`、`proposal`（エポック文字列）、`objection`、`outcome`、`artifact_sha256` のうち必要な項目だけを同じ階層に並べます。イベント、リビジョンの `state`、新しい `snapshot` が返ります。
- `babelea_research_inspect_claim`  は `occ_id` または `occ_ids` を受け取ります。応答は `occ_id`、`doc_id`、`source_sha256`、`extracted_sha256`、`extractor_id`、`structure_version`、`scope_path`、`role`、`text`、`byte_span`、`uncertainty_flags`、`dependencies`（各要素に `kind`、`to_occ`）、`scope`、`tombstoned`、`proof_eligible`、`state`、`ledger_epoch`、`events`、`snapshot` です。履歴には対象の出現に関係する全イベントを含みます。最上位の適格性判定には前提条件も反映されます。

追記時の `state` には、値がない場合に null となる `proposal`、`author`、`subject_sha256`、保留エポックの配列 `pending`、`last_epoch`、真偽値 `require_review`、`reviewed`、`spec_audited`、`formal`、`reproduced`、`refuted`、`retryable`、`proof_eligible` が含まれます。`context_sha256` は提案時の証明の前提を表し、現在の前提と異なる場合は `stale_context` が真になります。

### `research-diff` / `babelea_research_diff`

`old_bpack_path` に旧版を、`new_bpack_path` に新版（既定は起動時のパック）を指定します。両方のパックと付随ファイルは同じディレクトリ内に置きます。文書と出現の追加・削除・維持に加え、同一 ID で必須の前提が変化した出現を `retained_but_context_drifted` に表示します。任意の `ledger_path` を指定すると提案を `preserved_revisions` と `invalidated_revisions` に分類します。後者は `recheck_queue` と同じ内容です。比較では台帳を更新しません。

出現に対する提案と検証では台帳と同名の `.bpack` を読み込みます。名前が異なる場合は `--pack PACK` で指定します。v3 の提案と検証には、整列済みの出現 ID、スコープ、推移的に必要な前提を含む `context_sha256` が必須です。無関係な論文の追加では変わりません。v2 の台帳は保管し、別の台帳で改めて提案と検証を行ってください。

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

### 前提の矛盾

詳細確認では `vacuous` と `vacuous_core` を返します。`Requires` と `CaseOf` をたどり、有効な仮定と場合分けの条件だけを調べます。対象の結論自体は除外します。同じ文書内の同じ字句スコープで直接参照する仮定から変数の束縛を引き継ぎます。カテゴリ条件は `Assume run.dtype=fp16.` や `Case @run/dtype/fp32.` のように明示します。実数上の比較では小数点以下 12 桁までの定数を厳密に扱います。

矛盾が証明できた場合、包含関係で極小の出現 ID 集合を返します。フロンティアは対象を `vacuous` に列挙し、検証候補から外します。形式検証の合格記録があっても証明の前提には使えません。出現を指定したゲートでは、対象のうち 1 件でも前提が矛盾すれば `ok: false`、理由 `vacuous_premises`、終了コード 1 を返します。台帳の記録は残ります。曖昧な束縛、解釈できない文章、循環、上限（512 出現、128 制約グループ）の超過時は判定を保留します。`false` と空の配列は無矛盾の証明にはなりません。

### `research-frontier` / `babelea_research_frontier`

```json
{
  "targets":["13384681966737912375"],
  "requires":[{"claim":"13384681966737912375","premise":"1295378571427301373"}],
  "limit":5
}
```

全項目が任意です。`targets` は対象とその前提を選択します（空なら全件）。`requires` は `Requires`、`CaseOf`、`ExceptionTo`、`Defines` に加えて主張から必須の前提への辺を追加します。未知の ID や循環がグラフ内のどこかにあればエラーです。`limit` は 1〜100 件で既定は 20 件です。

解決済みの参照と表の見出しは前提に含めません。表のセルは `actions` と `unsupported` から除きます。`actions` の各項目は `doc_id`、`role`、`scope_path`、`preview`（最大 120 文字）、`occ_id`、`action`（`check`、`retry`、`resolve`）、`restored`（その 1 件の解決で再び使える検証済みの依存先の数）、`newly_ready`（新たに検証可能になる他の主張の数）を含みます。両件数の合計、復帰件数、異議、再試行、出現 ID の順で優先順位を決めます。ひし形の依存関係で前提を共有しても重複計上しません。`threatened` は `{occ_id,reason}` の配列で、理由の配列には `refuted_dependency` や `challenged_dependency` が入ります。影響を受けた結論は再評価が必要です。`unsupported` の ID と `snapshot` も返ります。

### Lean 4 の構造解析による一次確認

ファイル間の参照を解決するにはプロジェクトのディレクトリを取り込みます。`research-lean/1` は宣言のヘッダーを索引化し、名前空間とセクションを追跡します。`example` は証明内だけで有効です。本体や文字列の補間式を走査し、未証明箇所（`sorry`、`admit`、`sorryAx`、ビット 32）や信頼性の確認が必要な宣言・機能（公理、定数、`opaque`、`extern`、`implemented_by`、`native_decide`、ビット 64）を検出します。フラグは解決済みの `Requires` 辺を通じて伝播し、証明の前提としての利用を防ぎます。参照先の Lean ファイル全体のハッシュを `context_sha256` に含めるため、証明本体だけの変更でも再検証が必要になることがあります。

字句解析では、未収録のファイル、インポート、名前空間の開放、マクロ、暗黙の依存関係、局所構文を完全には解決できません。正式な認証には、実際のプロジェクトで `lean` によるカーネル検証を行い、対象の `#print axioms` と外部実装を確認してから、ホストが `research-check` で検証計画と結果を記録してください。このコマンド自体はカーネルを実行しません。

## 5. 保存形式と常駐処理

- ディレクトリ内の UTF-8 ファイルをパス順に読み、シンボリックリンクはスキップします。対応拡張子は `.md`、`.markdown`、`.tex`、`.latex`、`.txt`、`.html`、`.htm`、`.lean` です。上限は 4096 文書、64 MiB、250000 出現、1000000 辺です。科学論文 HTML では KaTeX、MathJax、ar5iv の TeX 注釈を保持し、重複表示用の部分を取り除きます。元の HTML は別途保存してください。PDF のレイアウト復元や任意の TeX マクロ実行は行いません。
- `tex-comments/2` と `research-html/2` は定理、仮定、証明の境界を保持します。環境の先頭にあるラベルは仮定または定理の結論のまとまりを指します。定理、仮定、定義を明示的に前提とする参照（例 `By \Cref{lem:1}` や ar5iv の「By Lemma 1」リンク）はグループ全体に依存します。種別のない `By \ref{...}` は通常の参照として扱います。文献の引用、ページ参照、注記、例は必須の前提にはなりません。HTML の参照先が存在しない場合は `UNRESOLVED_REF` が付きます。
- ディレクトリ内の隠し項目やビルド・依存ライブラリ用のディレクトリは走査対象外です。明示したファイルや親ディレクトリが隠し項目でも読み込めます。
- LaTeX プロジェクトは、直下に `\begin{document}` を含むメインの `.tex` ファイルが 1 つあるディレクトリを指定します。`\input{section}` や `\include{section.tex}` はメインファイルに 1 行ずつ記述します。各ファイルの ID と抽出テキスト内のバイト範囲を保持し、本文のファイル間でラベルと `% babelea:requires` を解決します。重複ラベルは未解決のままです。メインファイルが複数ある場合や、入れ子、重複、欠落、ディレクトリ外への読み込みがある場合は各ファイルを個別に解析します。
- 共有するのはプリアンブルで安全性を確認できた引数なしの記号定義だけです。ローカルの `.sty` は取り込み上限に含め、メタデータとしてのみ読みます。TeX は実行しません。定義を変更すると、その記号を使うファイルとそれに依存する主張の証明コンテキストが変わります。旧版を保存し、再取り込み後に `research-diff` で再検証キューを確認してください。
- `.bpack` v2、`.bsrc`、`.bres` v1 は一緒に再構築します。`FactId` と `occ_id` は同じです。`.bsrc` は抽出した UTF-8 文書を改行 2 個で連結します。`ResearchDocIR` のバイト範囲は文書内の半開区間で、パックのオフセットは全体基準です。`.bres` は `BRES 01 00 00 00` で始まり、パックとコーパスのダイジェスト、構造、依存辺、複製判定用のスケッチ、型付き索引を保持し、末尾に SHA-256 を付けて最後に公開します。
- `MathRelIndex` は比較の向きの違いや、`ρ₂` と `\rho_{2}` のような Unicode と LaTeX の表記差を吸収します。`ColdStartIndex` は 24 バンドの MinHash LSH と保護対象の条件を使い、各出現を残したまま反復引用の順位を下げます。
- `EvidenceLedger` v3 はストアのロック下で正規化した JSON Lines を追記します。各行に `version`、`epoch`、`previous`、`revision`（`occ_ids` と `scope`）、`actor`、`event`、`sha256` を格納します。v1 の履歴は観察記録として読み取れますが、検証レシートには使えません。台帳と信頼できる最新ハッシュを別々に保護してください。
- 常駐 MCP は検証済みの世代を再利用し、サイドカーの変更、`.btomb` とオーバーレイでの削除、台帳の更新を反映します。削除済みの出現は詳細を確認できますが証明の前提から外れます。上記 2 文書の例で Apple Silicon 上のリリースビルドを使い、起動後に標準入出力で各 100 回測定した往復時間の中央値は検索が約 0.16 ms、詳細確認が約 0.10 ms でした。起動時間を除くこの測定値はコーパスの規模、機器、処理内容に依存します。

## 開発時の確認

4 クレートの[開発指針](../AGENTS.md)に従います。`cargo check -p babelea-research` で中間表現を確認し、`cargo test -p babelea-core` と `cargo test -p babelea-engine` で共通処理とエンジンを検証します。統合テストは `cargo test -p babelea --test research --test pbt_research` です。再読込前後の CLI と常駐 MCP の一致、入力境界での安定性、拒否時のデータ保全、入力条件を一つ変えた場合の結果を確認します。
