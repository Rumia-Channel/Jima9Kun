# 字幕くん (Jima9Kun)

[chibi-asr-v2](https://huggingface.co/simulacra-inc/chibi-asr-v2) を使った OBS 配信用・自動音声書き起こし字幕ツール。
マイク入力をリアルタイムで日本語認識し、OBS のブラウザソースに字幕を表示する。単一の Rust 実行ファイルで動く。

## 特徴

- **完全オンデバイス** — モデルは int8 で 29 MB、クラウド不要、GPU 不要
- **高精度ストリーミング** — 25M パラメータで Whisper large-v3 に近い精度 (asr-ja-bench CER 6.95%)。発話中は 320ms ごとに途中経過、ポーズで確定
- **確定時フルコンテキスト再認識** — 確定行は発話全体を読み直すので漢字・句読点がより正確
- **単語登録** — 視聴者名・ゲーム用語などの固有名詞を優先的に認識 (`words` バイアス)
- **置換辞書** — 決まった誤変換を表示前に確実に修正
- **ライブ調整** — 文字サイズ・表示文数・自動消去秒数をコントロールページから即時反映
- **フィラー抑制** — えー・あのー等は字幕に出さない

## セットアップ

### 1. モデルのダウンロード (初回のみ)

```
hf download simulacra-inc/chibi-asr-v2 chibi-runtime/chibi-asr-v2-int8.gguf --local-dir models/chibi
```

### 2. ビルド

```
cargo run --release
```

### 3. 起動

```
target\release\Jima9Kun.exe
```

設定はすべてコントロールページ (`http://localhost:8321/control`) で行える。マイク選択もそこで変えられる。
再ビルドするときは先にアプリを終了させること (Windows は実行中の exe を上書きできない)。

特定のマイクを使う場合:

```
target\release\Jima9Kun.exe --list-devices
target\release\Jima9Kun.exe --device "M-Track"
```

### 4. OBS の設定

ブラウザソースを追加し、URL に以下を指定:

```
http://localhost:8321/
```

- 幅は配信画面に合わせる (例: 1280)
- 高さは 行数 × 文字サイズ × 1.5 程度 (例: 3行 × 34px × 1.5 ≈ 150)

### 5. コントロールページ

```
http://localhost:8321/control
```

- **文字サイズ** — 8〜200 px
- **表示する文の数** — 1〜20 行 (新しい文で古い行が押し出される)
- **字幕が消えるまでの秒数** — 0 で自動消去なし。発話ごとにタイマーリセット
- **辞書の編集** — 保存すると次の発話から即時適用

設定は `settings.json`、辞書は `dict.txt` に保存され、再起動後も保持される。

## 辞書 (dict.txt) の書式

```
# 語句だけの行 = 登録単語 (その表記が優先される)
もちキング
モンスターハンターワイルズ

# 「誤=>正」の行 = 置換ルール (確実に直したい誤変換用)
バルファジル=>ヴァルファジル
```

- 登録単語は chibi-asr-v2 の words バイアスで、認識時にその表記の候補が優先される
- 置換は表示直前の文字列置換。長い pattern から順に適用。確実に効くが、部分文字列にも効くので注意

## CLI オプション

| オプション | 既定 | 説明 |
|---|---|---|
| `--port` | 8321 | HTTP ポート |
| `--device` | (OS 既定) | 入力デバイス名の部分一致 |
| `--list-devices` | | 入力デバイス一覧を表示して終了 |
| `--beam` | 8 | ビーム幅。1 (greedy) は速いがやや不正確 |
| `--model` | models/chibi/…-int8.gguf | モデルファイルの場所 |
| `--file` | | マイクの代わりに WAV を読む (テスト用、16bit PCM) |
| `--record` | | 認識器への入力を raw PCM (s16le 16kHz mono) に録音する (診断用) |

## しくみ

```
マイク (cpal) → 16kHz リサンプル → エネルギー VAD で発話分割
  → 発話ごとに chibi-asr-v2 streaming (320ms ごとに途中テキスト → 薄く表示)
  → ポーズ検出で発話全体を full-context 再認識 → 確定行
  → SSE → OBS ブラウザソース
```

- VAD は音量ベース (ヒステリシス + ノイズフロア適応 + 200ms プリロール)。無音・ヒスは認識器に届かないので、黙っている間に幻の字幕は出ない
- 認識エンジンは `vendor/chibi-asr-v2` ([simulacra-inc/chibi-runtime](https://github.com/simulacra-inc/chibi-runtime) の Rust 実装をネイティブビルドしたもの、Apache-2.0)。ブラウザ向け WASM と同じコードが x86 ネイティブで動く

## 既知の制限

- 認識レイテンシは発話終了から 0.5〜1.5 秒程度 (VAD のポーズ検出 600ms + フルコンテキスト再認識)
- 20 秒を超える発話は streaming 結果で確定する (フルコンテキスト再認識はメモリが発話長の二乗で増えるため)
- 英単語はカタカナ表記になりがち (モデルの仕様)
- 音量が小さい環境では VAD が発話を拾い損ねることがある。マイクゲインを上げ気味にするとよい

## 構成

```
src/main.rs    CLI・起動
src/audio.rs   cpal マイク入力 / WAV テスト入力
src/asr.rs     リサンプル + VAD + chibi-asr-v2 パイプライン
src/server.rs  axum HTTP/SSE サーバー
src/dict.rs    辞書パース・適用
static/        オーバーレイ / コントロールページ (バイナリに埋め込み)
vendor/chibi-asr-v2, vendor/chibi-core  認識エンジン (Apache-2.0)
```

### 開発者向け

```
# WAV をオフラインで認識するプローブ (stream/full 両モード、時間計測つき)
cargo run --release --bin probe2 -- testdata/mochi.wav [登録単語,カンマ区切り] [beam幅]
```

## ライセンス

chibi-asr-v2 / chibi-runtime (vendor/): Apache License 2.0。モデルは reazonspeech + YODAS 3.1 で学習。
