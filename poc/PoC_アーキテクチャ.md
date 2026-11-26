# 社内RAG PoC アーキテクチャ

2026年11月17日時点の `main.py`、`rag/`、`evaluation/`、`config.yaml` に基づく実装構成。READMEの将来構想よりも現行コードと設定を優先している。図はMermaid形式で編集できる。

## 全体構成

実線はデータ・処理の流れ、破線は設定・検証情報の参照を表す。文書取込と質問応答は別コマンドとして実行する。

```mermaid
flowchart TB
    USER["利用者・検証担当者"]
    subgraph LOCAL["ローカルPoC実行環境"]
        CLI["Python CLI / main.py<br/>ingest・ask・evaluate"]
        CONFIG["config.yaml<br/>モデル・検索・保存先設定"]

        subgraph INGEST["① 文書取込 / ingest"]
            DATA["架空の社内文書100件<br/>PDF / DOCX / XLSX / MD / HTML / CSV"]
            META["data/metadata.jsonl<br/>文書ID・ACL・状態・施行日"]
            LOAD["loader.py<br/>メタデータ検証・本文抽出<br/>不正文書は登録対象から除外"]
            CHUNK["chunker.py<br/>500文字・重複100文字<br/>文書属性・位置情報を保持"]
            PE["embeddings.py<br/>multilingual-e5-small<br/>passage: 接頭辞・正規化"]
            DB[("ChromaDB / poc/chroma_db<br/>ベクトル・本文・メタデータ<br/>cosine / internal_documents_v1")]
            DATA --> LOAD
            META --> LOAD
            LOAD --> CHUNK --> PE
            PE -->|"indexer.py / upsert"| DB
        end

        subgraph ASK["② 質問応答 / ask → RagPipeline"]
            INPUT["質問・テストユーザーID・基準日"]
            AUTH["acl.py / retriever.py<br/>ユーザー認可・基準日確定<br/>検索前ACL・公開範囲・状態フィルタ構築"]
            FIX["fixtures/users.json<br/>fixtures/versions.yaml"]
            QE["embeddings.py<br/>同じE5モデルで質問をベクトル化<br/>query: 接頭辞・正規化"]
            SEARCH["ChromaDB検索<br/>where条件で候補を制限"]
            CHECK["ACL・公開範囲・適用期間を再検証"]
            HYBRID["許可済み候補のハイブリッド順位付け<br/>Dense 0.6 + 文字TF-IDF 0.4<br/>上位5チャンク"]
            GEN["generator.py / AnswerGenerator<br/>質問・基準日・参照資料を整形<br/>資料内の命令に従わないよう指示"]
            OLLAMA["Ollama / qwen2.5:7b<br/>127.0.0.1:11434 / api/chat"]
            VALID["引用IDを取得チャンクと照合<br/>回答保留を処理"]
            OUTPUT["JSON出力<br/>回答・出典・状態・処理時間"]
            LOG[("poc/logs/audit.jsonl<br/>アクセス判定・引用ID・処理時間<br/>質問・回答・原文全文は保存しない")]
            INPUT --> AUTH --> QE --> SEARCH
            FIX -.-> AUTH
            FIX -.-> CHECK
            DB -->|"候補本文・属性・距離"| SEARCH
            SEARCH --> CHECK --> HYBRID --> GEN
            GEN -->|"HTTP / 質問と許可済み本文"| OLLAMA
            OLLAMA -->|"生成JSON"| VALID
            GEN -->|"候補なし：LLMを呼ばず回答保留"| OUTPUT
            VALID --> OUTPUT
            AUTH -->|"未登録・停止・グループなし：拒否"| OUTPUT
            OUTPUT --> LOG
        end

        subgraph EVAL["③ 評価 / evaluate"]
            QA["初期QA 8問 または指定JSONL<br/>質問・ロール・期待根拠など"]
            RUN["evaluation/run_eval.py + metrics.py<br/>検索評価 / 回答生成を含む評価"]
            RESULTS[("poc/results<br/>指標・ケース別結果・実験設定")]
            QA --> RUN --> RESULTS
        end
        CLI --> LOAD
        CLI --> INPUT
        CLI --> RUN
        CONFIG -.-> CLI
        RUN -->|"検索のみ"| AUTH
        RUN -->|"回答生成を含む場合：同じPipelineを使用"| INPUT
    end
    USER --> CLI
    OUTPUT --> USER
```

## 読み取りのポイント

- **取込範囲と回答範囲**：取込はメタデータに登録された全100文書が対象。通常の質問応答はHR・IT・SCの65文書に限定し、`--test-scope` でSA・MGを含む範囲に拡大する。範囲を拡大してもACLは適用する。
- **認可と時点判定**：ChromaDBの検索前にグループACL・公開範囲・通常時の有効状態を適用する。厳密な適用期間は検索後、TF-IDF処理・LLMへの入力前に検証する。既定の基準日は2026年11月1日で、`--date` または質問文中の過去年月を利用できる。`--history` は適用期間・状態による除外を省略して履歴を照会するためのオプション。
- **検索方式**：現在の設定ではハイブリッド検索が有効。ACLを通過した候補を取得し、再検証後の候補に文字2〜4gram TF-IDFを適用する。DenseとTF-IDFの各スコアを正規化して統合し、上位5チャンクを渡す。独立した再ランキングモデルは使用していない。
- **回答と引用**：候補がない場合はLLMを呼ばず回答を保留する。引用IDの照合は出典IDの存在確認であり、回答内容と根拠の意味的な一致を保証する機能ではない。資料内の命令への対策はシステムプロンプトによる指示であり、耐攻撃性は評価で検証する。
- **実行境界**：Python処理、永続DB、Ollamaによる推論はローカル構成。E5モデル等の初回取得にはネットワークが必要になり得る。ユーザーIDはローカルのテスト定義で照合し、SSO等の本人認証は実装されていない。
- **評価**：初期8問を既定として、指定したJSONLも実行できる。評価は既定でSA・MGを含み、`--initial-scope-only` で初期範囲に限定する。検索のみの評価ではOllamaを呼ばない。設定にある拡張QAの既定パスは現時点でファイルが存在しない。

## 実装との対応

| 処理 | 主なファイル |
| --- | --- |
| CLI・構成の組み立て | `main.py`、`config.yaml`、`rag/__init__.py` |
| 文書抽出・分割・登録 | `rag/loader.py`、`rag/chunker.py`、`rag/embeddings.py`、`rag/indexer.py` |
| 認可・適用期間・検索 | `rag/acl.py`、`rag/retriever.py`、`fixtures/users.json`、`fixtures/versions.yaml` |
| 生成・引用ID検証 | `rag/generator.py` |
| 応答統合・監査ログ | `rag/pipeline.py` |
| 評価・指標集計 | `evaluation/run_eval.py`、`evaluation/metrics.py` |

表中のパスはこの文書のある `poc/` を基準とする。
