# Clip USB 取り込み（`voice-memory-clip-sync` の既定経路）

洗濯などで Wi-Fi が取れず、BLE 取得も大容量セッションで stall するため、取り込みは **クレードル経由の USB** を既定にした。Wi-Fi/BLE は opt-in（`--wifi-ble` / `VOICE_MEMORY_CLIP_WIFI_BLE=1`）。

## 流れ（`src/voice_memory/ingest/clip_usb.py`）

1. SD のブロックデバイスを `lsblk`（USB・Seeed/Clip/reSpeaker）で探す。無ければ BLE で `AT+USB=on`（`scripts/clip_control.py usb-on`）→ 最大20秒待つ。出てこなければ `AT+USB=off` して**何もせず終了**（Wi-Fi/BLE へは黙ってフォールバックしない）。
2. `sudo -n mount -o ro,nosuid,nodev,noexec <dev> /mnt/clip-sd`。`REC/YYYYMMDD/HH/MM/SS/session.json` から未取り込みセッション（new / failed。done・ignored・usb_placed は除外）を選び、`data/recordings/clip-usb/<session>/` にコピーして `session.json` の `files`/`size` と照合。その後 `sudo -n umount`。**SD へは書かない**。umount に失敗したらその回は何も取り込まない。
3. opus パートを（サブディレクトリ `0/ 1/ ...` を数値順に）結合し、最大1時間の `.ogg` に分割。`data/.clip-usb-staging/` で生成・検証（サイズ>0、PyAV でデコードして長さ照合）してから `data/inbox/` へ rename。名前は `YYYYMMDD HHMMSS-<session>-partNN.ogg`（先頭はチャンク開始のJST）。失敗時は投入済み分も含め inbox に残さない。同名が既にあれば上書きしない。
4. 全チャンクが inbox_state で完了（`done`、重複/削除済みの `skipped`（memory_id あり、または reason=done/deleted）、または無音＝`transcription was empty` の failed）になったセッションだけ、次回の USB 実行時に `AT+USB=off` → `AT+DELETE=<session>`（BLE, 1件ずつ）で Clip から削除。結果は `clip_sync_state.json` の `<session>.usb.{deleted_at,delete_error,delete_attempts}`。失敗は次回再試行、削除済みは再削除しない。ローカルのコピーと inbox のチャンクは残す。

USB 接続中（SD が列挙される間）は充電器上とみなし、録音は**再開しない**（録音中なら停止のみ）。USB が使えないときの充電連動（充電器から外れた IDLE を録音再開）は従来どおり。

## 環境変数

| 変数 | 用途 |
|---|---|
| `VOICE_MEMORY_CLIP_SD_ROOT` | `REC/` の親ディレクトリを直接指定（手動マウント・テスト用）。mount/`AT+USB` を行わない |
| `VOICE_MEMORY_CLIP_SD_DEVICE` | SD のデバイス（例 `/dev/sdb1`）。既定は lsblk で自動検出 |
| `VOICE_MEMORY_CLIP_MOUNT` | マウントポイント（既定 `/mnt/clip-sd`） |
| `VOICE_MEMORY_CLIP_WIFI_BLE=1` | Wi-Fi/BLE 経路を有効化（`--wifi-ble` と同じ） |
| `VOICE_MEMORY_CLIP_BLE_FALLBACK=0` | （Wi-Fi/BLE 経路内）BLE フォールバックを無効化。従来どおり |

## 必要な権限

`mount` / `umount` のみ `sudo -n` で実行する（Pi の `010_pi-nopasswd` があれば追加設定不要）。絞る場合の例（`/etc/sudoers.d/voice-memory-clip-usb`、`visudo -f` で作成）:

```
ryo823 ALL=(root) NOPASSWD: /usr/bin/mount -o ro\,nosuid\,nodev\,noexec /dev/sd* /mnt/clip-sd, /usr/bin/umount /mnt/clip-sd
```

udev ルールは不要。マウントポイント `/mnt/clip-sd` は作成済みであること。

## タイマーを再起動で復活させない運用

clip-sync は **ユーザーユニット**（`systemctl --user`）。`stop` だけだと再起動後に enabled のタイマーが復活する。止めておく間は:

```bash
systemctl --user disable --now voice-memory-clip-sync.timer   # 再起動で復活しない
systemctl --user mask voice-memory-clip-sync.timer             # 誤った enable/start も拒否（任意・推奨）
systemctl --user is-enabled voice-memory-clip-sync.timer       # disabled / masked を確認
```

再開時は `systemctl --user unmask ... && systemctl --user enable --now ...`。2026-12-16 時点で本タイマーは stop + disable 済み。

## inbox のタイムアウトと再開（2026-12-22 修正）

`voice-memory-inbox.service` の `TimeoutStartSec` は **6h**（リポジトリのユニット定義が正。drop-in のみだと再構築で 2h に戻り、kill→最初から再開のループになる）。制限時間で kill される直前に claim されたチャンクは DB 上 `processing` のまま残り、再開直後は pipeline が `skipped`/`reason=processing` を返す。これは「完了」ではなく「見送り」であり、inbox は終端にせず attempts も消費せず、claim が stale（`STALE_PROCESSING_SEC=3600`）になってから再処理する。過去に終端 `skipped` として記録されてしまった未処理チャンク（memory_id・reason 無し）も、次回実行で自動的に再提示され、Clip 本体からの削除判定でも完了と数えない。
