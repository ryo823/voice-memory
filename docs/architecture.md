# アーキテクチャ

図の部品名は、リポジトリの実際のファイル名・関数名に合わせている。実線は**現在動いている**もの、破線は**評価コード（`scripts/`）にだけあり、本番（`src/`）には未導入**のもの。

## (a) システム全体図

```mermaid
flowchart LR
    subgraph IN["音声入力"]
        CLIP["ReSpeaker Clip<br/>ingest/clip_sync.py<br/>scripts/clip_wifi_sync.sh"]
        ICLOUD["iCloud ボイスメモ<br/>scripts/mac_push_voicememos.sh<br/>ingest/inbox.py"]
    end

    subgraph ING["取り込み (ingest/pipeline.py)"]
        AUDIO["audio.py<br/>形式検証・SHA-256"]
        TRANS["transcribe.py<br/>faster-whisper (Pi上)"]
        SPLIT["split.py<br/>会話単位に分割"]
        SUM["summarize.py<br/>要約・タグ (Claude API)"]
        AUDIO --> TRANS --> SPLIT --> SUM
    end

    subgraph DB["SQLite (database.py, WAL)"]
        MEM[("memories / tags /<br/>memory_tags")]
        FTS[("memories_fts<br/>FTS5 trigram")]
        MEM --- FTS
    end

    VEC["埋め込みベクトル<br/>(ruri-v3-30m ONNX)<br/>未導入・評価のみ"]

    MCP["mcp_server.py<br/>MCPServer (stdio)<br/>search_voice_memories ほか"]
    LLM["利用側 LLM<br/>Claude Code / Gemini CLI"]

    CLIP --> AUDIO
    ICLOUD --> AUDIO
    SUM --> MEM
    MEM -.-> VEC
    DB --> MCP
    VEC -.-> MCP
    MCP -- "stdio / SSH -T" --> LLM

    style VEC stroke-dasharray: 5 5
```

- 取り込みの状態は `ingested_files`（音声の SHA-256 で重複防止、失敗は続きから再実行）で管理する。
- DB に保存されるのは、メモ本体・要約・文字起こし・タグと FTS5 索引。**埋め込みベクトルは DB に保存していない**（評価では `.eval_cache/` に文書テキストのハッシュ付きで一時キャッシュ）。本番に入れる場合は保存時に計算して DB に持つ設計が要る（[week2-comparison](eval/week2-comparison-2026-11-28.md)）。
- 音声は Pi から出ない。外へ出るのは要約・タグ付けのための文字起こしテキスト（Claude API）だけで、機微な内容は `--no-summary` で避ける。

**方式の選択理由**
- **ローカル文字起こし・SQLite・stdio**: 録音には他人の会話が含まれ得るため、音声を外に出さず、ネットワークに公開するサービスを持たない構成にした。単一ファイルの SQLite（WAL）は Pi 5 での運用・バックアップが軽く、MCP の stdio は認証を持たずに済む。
- **ローカルの埋め込みモデル（導入する場合）**: メモ本文を外部の埋め込み API に送らずに済む。ruri-v3-30m は日本語向けで小さく（ONNX int8 で約37MB、RSS 約250MB、1クエリ数ms）、Pi 5 で動く。

## (b) 検索パイプライン図

```mermaid
flowchart LR
    Q["クエリ"]

    subgraph LEX["語彙検索 (方式B2)<br/>scripts/eval_methods.py"]
        JAN["content_words()<br/>Janome 分かち書き・内容語抽出"]
        BM["_search_words()<br/>FTS5 OR 検索 + bm25()<br/>2文字以下は LIKE"]
        JAN --> BM
    end

    subgraph SEM["意味検索 (方式C)<br/>scripts/eval_methods.py"]
        EMB["vector_scores()<br/>ruri-v3-30m ONNX int8<br/>scripts/spike_embed.py: Embedder"]
    end

    RRF["rrf() k=60<br/>順位の融合 (方式D)"]
    REJ["棄却ルール R3 (暫定)<br/>scripts/eval_reject.py: r3()<br/>B2候補とCの上位10件に<br/>共通メモリが無ければ棄却"]
    ANS["回答生成<br/>利用側 LLM が検索結果から回答<br/>(リポジトリにコードなし)"]
    NONE["該当なし (結果を返さない)"]

    Q --> JAN
    Q --> EMB
    BM --> RRF
    EMB --> RRF
    BM --> REJ
    EMB --> REJ
    RRF -.-> ANS
    REJ -- "通過: D の順位を返す" --> ANS
    REJ -- "棄却" --> NONE
```

- 融合に使う B は「素のB」（`search_b`、形容動詞語幹なし）。棄却の判定に使うのは B2（`search_b2`）。第3週の R3 は D を B2 に差し替えずに測定している。
- 本番の MCP ツール `search_voice_memories` が呼ぶのは、`database.py` の `search_memories`（FTS5 trigram の AND 検索 + bm25、2文字以下は LIKE）だけ。上の図は評価で測った設計で、**まだ本番には入っていない**。
- 測定値（評価セット v2、54クエリ）: 現行検索 Recall@5 0.431 → B 0.817 → C 0.900 → D 0.933。R3 を付けると 0.877（誤検出 10/10 → 6/10）。出典は [week2-comparison](eval/week2-comparison-2026-11-28.md)・[week3-reject-design](eval/week3-reject-design.md)。

**方式の選択理由**
- **なぜハイブリッドか**: 語彙検索だけでは言い換え（paraphrase の Recall@5 0.533）を拾えず、ベクトルだけでは複合クエリ（0.600）とタグ（0.406）が弱い。RRF で両方の順位を足すと、完全一致・短語を 1.000 に保ったまま全体 0.933 になった。RRF は類似度とスコアの尺度が違う2系統を、スコアの正規化なしで混ぜられる。
- **なぜローカル埋め込みか**: 上記のとおり本文を外に出さないため。ただし評価に使った ONNX は第三者の変換版で、原典との出力一致は未確認（[week3-ruri-check](eval/week3-ruri-check.md)）。
- **なぜ R3 は暫定か**: 類似度の閾値では「該当なし」を分けられない（分布が重なる）ため、方式間の合意を見る R3 を採った。パラメータを持たず、exact・short を損なわないが、誤検出は 6/10 残る。採用条件（誤検出 3/10 以下）は未達。
