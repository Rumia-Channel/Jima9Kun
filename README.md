# 字幕くん (Jima9Kun)

[TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) を使った OBS 配信用・自動音声書き起こし字幕ツール。
マイク入力をリアルタイムで日本語認識し、OBS のブラウザソースに字幕を表示する。

## 特徴

- **完全オンデバイス** — モデルは約 41 MiB、クラウド不要
- **漢字+かな表記** — `ja` モデルを使用 (`ja-Hira` / `ja-Kana` 変種も選択可)
- **ホットワード辞書** — ゲーム用語・固有名词を認識しやすくするコンテキストバイアス
- **置換辞書** — 決まった誤変換を表示前に確実に修正
- **ライブ調整** — 文字サイズ・表示文数・自動消去秒数をコントロールページから即時反映

## セットアップ

### 1. モデルのダウンロード (初回のみ)

```
hf download TelegramMessenger/TinyASR models/ja.tzf.gz models/silero_vad.onnx.gz --local-dir models
```

gz は初回起動時に自動で展開される。

### 2. ビルド

```
cargo build --release
```

### 3. 起動

```
target\release\Jima9Kun.exe
```

特定のマイクを使う場合:

```
target\release\Jima9Kun.exe --list-devices
target\release\Jima9Kun.exe --device "C270"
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
- **辞書の編集** — 保存すると次の認識から即時適用

設定は `settings.json`、辞書は `dict.txt` に保存され、再起動後も保持される。

## 辞書 (dict.txt) の書式

```
# 語句だけの行 = ホットワード (その語が認識されやすくなる)
原神
モンスターハンターワイルズ

# 「誤=>正」の行 = 置換ルール (確実に直したい誤変換用)
バルファジル=>ヴァルファジル
```

- ホットワードは tinyasr のコンテキストバイアス (Aho-Corasick 上の浅い融合) でビームサーチを誘導する。BPE 2〜12 トークンに符号化できる語句が対象で、最大 32 語程度
- 置換は表示直前の文字列置換。長い pattern から順に適用。確実に効くが、部分文字列にも効くので注意

## CLI オプション

| オプション | 既定 | 説明 |
|---|---|---|
| `--port` | 8321 | HTTP ポート |
| `--device` | (OS 既定) | 入力デバイス名の部分一致 |
| `--list-devices` | | 入力デバイス一覧を表示して終了 |
| `--lang` | ja | 言語コード (`ja` / `ja-Hira` / `ja-Kana`) |
| `--threads` | 4 | 認識スレッド数 |
| `--model-dir` | models | モデルファイルの場所 |
| `--file` | | マイクの代わりに WAV を読む (テスト用、16bit PCM) |
| `--gate` | 0.010 | ノイズゲートの開閾値 (入力 RMS)。0 でゲート無効 |
| `--record` | | 認識器への入力を raw PCM (s16le 16kHz mono) に録音する (診断用) |

### ノイズゲート

内蔵のノイズゲートが無音区間のマイクヒスを遮断する。これが無いと、黙っている間に VAD がノイズを音声と誤認し、「はい。」「うん。」といった幻の字幕が出続ける。閾値は `--gate` で調整可能 (小さくすると敏感に)。ゲートは発話頭の子音を保護する 300ms のルックアヘッド付き。

## 既知の制限

- **ポーズのない連続音声に弱い**: 配布されている ja モデルには end-of-turn ヘッドが無く、文の分割は句点 「。」 と無音検出に依存する。1 秒以上ポーズが無いまま話し続けると、長いデコード区間で中間の文が抜け落ちることがある (上流モデルの挙動)。普通に息継ぎをする話し方では問題なく動作する
- 認識レイテンシは発話から 1〜2 秒程度 (再デコード + 確定待ち)
- `vendor/tinyasr` は [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr) (Apache-2.0) のフォークで、日本語の書記ルール (句点 「。!?」 の扱い) を補うパッチを含む。crates.io 版 0.1.0 は古く、コンテキストバイアス API が無いため使用していない

## 構成

```
src/main.rs    CLI・起動
src/audio.rs   cpal マイク入力 / WAV テスト入力
src/asr.rs     リサンプル (48k→16k) + tinyasr セッション + 辞書適用
src/server.rs  axum HTTP/SSE サーバー
src/dict.rs    辞書パース・適用
static/        オーバーレイ / コントロールページ (バイナリに埋め込み)
vendor/tinyasr 音声認識ライブラリ (パッチ適用済み)
```

### 開発者向け

```
# WAV ファイルをオフライン Transcription (一括) で試すプローブ
cargo run --release --bin probe -- testdata/test_spaced.wav [ホットワード,カンマ区切り] [beam幅]
```

## ライセンス

tinyasr (vendor/): Apache License 2.0 (モデル自体も同様、YODAS v3 CC BY 3.0 由来)。Silero VAD: MIT。
