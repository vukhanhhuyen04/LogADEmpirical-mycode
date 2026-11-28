# Hồ sơ bảng baseline BGL / Thunderbird (cửa sổ 20, bước 20, chia theo thời gian 80/20)

Tạo bởi `build_manifest.py`. Đường dẫn tính từ `log-anomaly-detection/LogADEmpirical/` (trừ Kaggle: `../../results_week/loganomaly_tbird_kaggle/`). Log gốc nằm trong `run_logs.tar.gz` (giải nén: `tar -xzf run_logs.tar.gz`). SHA-256 đầy đủ: `manifest.csv`/`manifest.json`.

Cột *Dự đoán*: dự đoán từng cửa sổ tái tạo bằng suy luận từ checkpoint (`regen_predictions.py`), so với TP/TN/FP/FN trong log gốc.


## BGL

| Mô hình | TP | TN | FP | FN | Precision | Recall | F1 | Log gốc | Checkpoint (sha256) | Dự đoán |
|---|--:|--:|--:|--:|--:|--:|--:|---|---|---|
| DeepLog | 2952 | 22261 | 21868 | 54 | 11.894% | 98.204% | 21.218% | `run_logs/deeplog_20261001_152226.log` | `0042ea3e12…` (1.3 MB) | khớp log (47135 cửa sổ) |
| LogAnomaly | 2912 | 26180 | 17949 | 94 | 13.959% | 96.873% | 24.402% | `run_logs/loganomaly_20261003_235349.log` | `c44a813637…` (3.4 MB) | khớp log (47135 cửa sổ) |
| LogRobust | 2889 | 43963 | 166 | 117 | 94.566% | 96.108% | 95.331% | `run_logs/logrobust_20261001_160459.log` | `4b019cc8cb…` (3.5 MB) | khớp log (47135 cửa sổ) |
| CNN | 2926 | 42375 | 1754 | 80 | 62.521% | 97.339% | 76.138% | `run_logs/cnn_20261001_215920.log` | `5b0fe0d9c4…` (1.9 MB) | khớp log (47135 cửa sổ) |
| PLELog | 2895 | 42216 | 1913 | 111 | 60.212% | 96.307% | 74.098% | `run_logs/plelog_20261004_111908.log` | `1cb52482d2…` (3.1 MB) | khớp log (47135 cửa sổ) |

- **PLELog:** TP/TN/FP/FN lấy từ file logger riêng của PLELog `logs/bgl_0_rd-50_mcs-100_ms--1_hidden_100_layer_1` (copy: artifacts/bgl/plelog/); stdout chỉ in Precision/Recall/Specificity/F1, và Precision tính từ số đếm khớp stdout. Dự đoán từng cửa sổ tái tạo bằng regen_plelog.py (TP/FP đếm theo luật gốc: nhãn của cửa sổ con đầu tiên bị gắn cờ).

## Thunderbird

| Mô hình | TP | TN | FP | FN | Precision | Recall | F1 | Log gốc | Checkpoint (sha256) | Dự đoán |
|---|--:|--:|--:|--:|--:|--:|--:|---|---|---|
| DeepLog | 48 | 43915 | 56034 | 0 | 0.086% | 100.000% | 0.171% | `run_logs/deeplog_tbird_20261008_214639.log` | `9b1bf0fb23…` (2.7 MB) | khớp log (99997 cửa sổ) |
| LogAnomaly | 48 | 55663 | 44286 | 0 | 0.108% | 100.000% | 0.216% | `../../results_week/loganomaly_tbird_kaggle/test_part0..9.log (10 files)` | `8115488b7c…` (7.8 MB) | khớp log (99997 cửa sổ) |
| LogRobust | 42 | 99945 | 4 | 6 | 91.304% | 87.500% | 89.362% | `run_logs/logrobust_tbird_20261009_231613.log` | `423623cde0…` (3.5 MB) | khớp log (99997 cửa sổ) |
| CNN | 34 | 99943 | 6 | 14 | 85.000% | 70.833% | 77.273% | `run_logs/eval_cnn_tbird.log` | `b9e180a721…` (1.9 MB) | khớp log (99997 cửa sổ) |
| PLELog | 33 | 99931 | 18 | 15 | 64.706% | 68.750% | 66.667% | `run_logs/plelog_tbird_20261009_073548.log` | `81bd8a3f4a…` (4.5 MB) | khớp log (99997 cửa sổ) |

- **DeepLog:** Có 3 log deeplog_tbird: ...193216 (14 KB, chạy dở), ...193321, ...214639 (dùng). Chỉ 214639 là log có kết quả cuối được báo cáo.

- **LogAnomaly:** Số liệu = tổng 10 phần test chạy trên Kaggle (T4, 10 epoch). Bản chạy local loganomaly_tbird_20261010_115131.log không ra kết quả (không có checkpoint local).

- **CNN:** Log huấn luyện cnn_tbird_20261010_033425.log không có dòng kết quả cuối; kết quả lấy từ eval_cnn_tbird.log (chạy đánh giá lại).

- **PLELog:** TP/TN/FP/FN lấy từ file logger riêng của PLELog `logs/tdb_0_rd-50_mcs-100_ms--1_hidden_100_layer_1` (copy: artifacts/tbird/plelog/); stdout chỉ in Precision/Recall/Specificity/F1, và Precision tính từ số đếm khớp stdout. Dự đoán từng cửa sổ tái tạo bằng regen_plelog.py (TP/FP đếm theo luật gốc: nhãn của cửa sổ con đầu tiên bị gắn cờ).

## Tệp dùng chung

- bgl: `experimental_results/full/random/bgl/20/train.pkl` (sha256 `1d373816b2…`), `experimental_results/full/random/bgl/20/test.pkl` (sha256 `a1fc05ef36…`)
- tbird: `experimental_results/full/random/tbird/20/train.pkl` (sha256 `c3a925e804…`), `experimental_results/full/random/tbird/20/test.pkl` (sha256 `e545d2b352…`)

Thư mục `artifacts/<dataset>/<model>/` chứa bản copy `parameters.txt`, `train_log.csv`, `valid_log.csv`, `*-leadtime.txt` và log gốc của từng dòng; `predictions/<dataset>_<model>.csv|json` là dự đoán từng cửa sổ.
