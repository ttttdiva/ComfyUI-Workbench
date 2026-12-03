# Prompt Library（CG集向け標準素材）

Generation Studio の starter library が起動時に冪等 provision するデータです。

- 正本は role 別 JSON。`variation_starter_library.py` の pipe 形式 132 件は既存 namespace のまま残し、このディレクトリは加算です。
- 既存 namespace・ユーザー編集 revision・archive 済みは上書きしません。
- Preset は `builtin_key` で識別し、削除済みは復活させません。
- 生の過去 prompt dump は置きません。

## ファイル

| ファイル | 役割 |
|---|---|
| `situations.json` | シーン。Pose / Camera / Expression とは分離 |
| `characters.json` | 外見アーキタイプ。衣装は含めない |
| `named_characters.json` | 版権・固有名キャラ。DrawingSpells の名前・作品・外見。服は入れない。強調は NovelAI `w::tags::` を正本とし、Comfy では `(tag:w)` へ読み替える |
| `named_outfits.json` | 上記キャラの通常服（表示名は `{キャラ名}_通常服`）。Outfit として付け外しする |
| `outfits.json` | 衣装 |
| `poses.json` | 身体の配置。`party_size` 必須 |
| `expressions.json` | 表情 |
| `compositions.json` | 構図 |
| `backgrounds.json` | 場所 |
| `cameras.json` | 画角 |
| `lightings.json` | 照明 |
| `snippets.json` | role なし fragment |
| `presets.json` | 実用シーン + 小型 stackable |
| `scene_sets.json` | CG集の流れ。Situation の namespace 絞り込み用 |
| `catalog.json` | 件数サマリ |

Scene set は `builtin/situation/set-<id>/` で連続生成の名前空間絞込に使います。
