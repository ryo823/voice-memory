# 話者分離 (Phase 1)

`VOICE_MEMORY_DIARIZATION=off|shadow|on`（既定 `off`）。`off` なら本番の挙動は従来と同一。

| 値 | 動作 |
|---|---|
| off | 何もしない |
| shadow | 分離して `diarization_runs` に保存するだけ。要約には使わない |
| on | 保存し、描画ゲートを通った会話だけ `話者A: …` 付きの本文を要約モデルに渡す |

DB の `transcript` は変更しない。ラベルは要約入力にだけ現れる。

## 仕組み
- 会話単位（発話間の無音 `VOICE_MEMORY_SPLIT_GAP_SEC`=45秒で区切る、上限60分）で、15分メモリ分割より前に分離する。
  ターンはファイル絶対時刻で保存し、各メモリ（チャンク）へ Whisper セグメントの重なりで割り当てる。
- エンジンは別 venv `.venv-diarize`（sherpa-onnx + soundfile）のワーカー `ingest/diarize_cli.py` をサブプロセスで実行する。
  本体側が PyAV で該当区間を 16kHz mono wav に書き出して渡す。
- 失敗（モデル欠落・ワーカー異常終了・タイムアウト等）は `diarization_runs.status='failed'` に記録し、取り込みは続行する。
  次回の再実行では failed を再試行し、同じ `model_id` の ok/skipped は再利用する。
- 総発話60秒未満の会話は skipped。
- ガードレール（保存は生のターン、しきい値は読み出し時に適用）:
  総発話の5%未満または10秒未満のクラスタは最大クラスタへ吸収 → 上限4人（小さい順に吸収）→
  2人目が総発話の10%以上かつ20秒以上のときだけラベル描画。割当は重なり最大の話者、重なり率60%未満は `話者?`。
  ラベルは総発話降順に A/B/C/D（会話内だけの仮識別子）。

## 環境変数（`VOICE_MEMORY_DIARIZE_*`）
`PYTHON` `SEGMENTATION_MODEL` `EMBEDDING_MODEL` `THRESHOLD`(0.7) `THREADS`(2) `MAX_SPEAKERS`(4)
`MIN_SPEECH_SEC`(60) `MAX_CONVERSATION_SEC`(3600) `ABSORB_RATIO`(0.05) `ABSORB_SEC`(10)
`GATE_RATIO`(0.10) `GATE_SEC`(20) `MIN_OVERLAP`(0.6)。
モデルやしきい値(THRESHOLD)を変えると `model_id` が変わり、次回処理で上書きされる。

## セットアップ（Pi）
```
python3 -m venv ~/voice-memory/.venv-diarize
~/voice-memory/.venv-diarize/bin/pip install sherpa-onnx soundfile   # スパイクでは 2.0.3
mkdir -p ~/voice-memory/models   # git管理外
```
モデルは `~/diarization-spike/models/` からコピーしてよい。配置:
- `models/sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx`
- `models/wespeaker_en_voxceleb_resnet34.onnx`

取得元（sherpa-onnx の GitHub Releases。2026-12-22 に到達可能性を検証済み）:
- https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2
- https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34.onnx

SHA256（2026-12-22 に Pi 上の配置済みファイルで計算。スパイク資産と一致）:
```
5ef208a9da1453335308a6b6f4e6dfbd7e183a38b604de0a57664f45d257fe94  models/wespeaker_en_voxceleb_resnet34.onnx
d582f4b4c6b48205de7e0643c57df0df5615a3c176189be3fc461e9d18827b5d  models/sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx
```

注意: WeSpeaker モデルは上流がメタデータ `feature_normalize_type=global-mean` を追加した版
（39バイト大きい、SHA256 `6928c40c3b5c695352998c261cb6f2250c4e52a991e324c0f63c2e10fe7c31f8`）に
差し替わっている。モデル本体は同一だが、正規化挙動に影響しうるため、検証済みの上記ハッシュの
ファイルをそのまま使うこと。再ダウンロードで置き換える場合は再検証が必要。
segmentation の tar.bz2 は上流とスパイク保存分で SHA256 が完全一致した。
