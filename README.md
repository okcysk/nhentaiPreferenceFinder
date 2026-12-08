# nhentaiGPPLWeb

nhentai.net 版 Preference Finder。4冊の漫画（doujinshi）に順位を付けるだけで、Pairwise GP 選好学習があなたの好みに合う作品を探します。`monsnodeGPPLWeb` の CLIP 埋め込み・GPPL・t-SNE マップを漫画向けに置き換えたものです。

- 対象: `language:japanese` のギャラリーのみ。`yaoi` / `males only` / `sole male` / `torture` / `omorashi`（放尿）タグは常に除外。
- 表示: 4候補をページ送りビューアで確認（`Z`/`X`・`←`/`→`、`Shift` で4冊まとめて）。
- embedding モード（CLIP ViT-B/32・512次元）:
  - **表紙サムネ** — 表紙1枚。最速。
  - **ページサムネ8枚** — ページサムネイルを等間隔8枚まで選んで平均。
  - **全ページサムネ** — 全ページのサムネイルを平均。非常に重いので GitHub Actions の事前計算が主。
- 人気情報: nhentai API v2 の `popular-today` / `popular-week` / `popular-month` / `popular` を GP の事前平均に利用。

## 構成

```
index.html / viz.html / tests.html   メイン・マップ・テスト
js/                                  アプリ本体（main=ランキング, viz=マップ）
worker/                              Cloudflare Worker（nhentai API v2 + 画像プロキシ）
tools/nhentai-batch/                 GitHub Actions 用の埋め込みバッチ
.github/workflows/nhentai-embed.yml  日次バッチ（結果は nhentai-data ブランチへ）
vendor/                              transformers.js + onnxruntime WASM（CLIP 用）
```

## セットアップ

### 1. Worker をデプロイ

```bash
cd worker
npm install
npx wrangler deploy
```

`config.js` の `GPPL_API_BASE` をデプロイされた Worker の URL に書き換えてください（`?api=http://localhost:8787` でローカルの `wrangler dev` を指定することもできます）。

レート制限を緩和したい場合は API キーを設定します（nhentai API v2 の匿名上限: 検索10/分・詳細20/分 → キーあり: 検索20/分・詳細45/分）:

```bash
npx wrangler secret put NHENTAI_API_KEY
```

キーは [nhentai.net の設定ページ](https://nhentai.net/settings) で発行できます。Worker が `Authorization: Key ...` を付けて API を呼び、レスポンスの `auth` フィールドでクライアント側の待ち時間も自動的に短くなります。

### 2. 静的ファイルを配信

`nhentaiGPPLWeb/` をそのまま静的ホスティング（GitHub Pages 等）に置きます。`config.js` の Worker URL が正しければ動きます。

### 3.（推奨）埋め込みバッチを有効化

GitHub Actions が日次で人気・新着ギャラリーの CLIP 埋め込み（表紙/8枚/全ページ）を計算し、孤立ブランチ `nhentai-data` の `nhentai.json` に公開します。サイトは `js/precomputed.js` の URL から読み込み、計算済みの冊は即座に候補になります。

- リポジトリ変数 `NHENTAI_API_BASE` に Worker URL を設定（未設定でも `config.js` から拾います）。
- `NHENTAI_SEARCH_DELAY_MS` / `NHENTAI_DETAIL_DELAY_MS` でスロットル調整（Worker に APIキーを入れた場合は短くできます）。
- `js/precomputed.js` の `NHENTAI_DATA_URL` を実際の `owner/repo` に合わせてください。

手動実行は Actions タブの "nhentai embeddings" → Run workflow から（`new_pages` / `max_new` を指定可）。

## 使い方

1. 「プール取得」で候補を集めます（検索語は空なら新着。入力すると固定フィルタに追加されます）。
2. 表紙/ページサムネの CLIP 埋め込みが12冊以上たまるとラウンド開始。
3. 4冊を見比べて好きな順にクリック（または `1`〜`4`）。`Q` で評価しない。
4. 「マップ」で embedding 空間・タグ・テキスト検索を確認できます。

## 注意

- nhentai API v2 は公式ですがスキーマ変更の可能性があります。Worker とバッチで正規化しています。
- 匿名レート制限が厳しいため、`pages`/`all` モードやバッチでは `NHENTAI_API_KEY` の設定を強く推奨します。
- `all` モードは1冊あたり全ページ（数十枚）を CLIP にかけるため、ブラウザ単体では現実的ではありません。Actions の日次バッチでカバーを広げる設計です。
- 画像はアダルトコンテンツを含みます。指定された3タグ以外のフィルタは入れていません（API の `blacklisted` フラグのみ除外）。
