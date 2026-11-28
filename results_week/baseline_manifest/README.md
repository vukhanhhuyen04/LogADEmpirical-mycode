# Hồ sơ bảng baseline BGL / Thunderbird (bản nhẹ)

Mỗi dòng baseline (5 mô hình × 2 bộ dữ liệu; cửa sổ 20, bước 20, chia theo thời gian 80/20) có cấu hình, log, checkpoint và dự đoán gốc.

| Thành phần | Nằm ở đâu |
|---|---|
| Bảng tổng hợp (chỉ số, tên log, SHA-256 checkpoint, SHA-256 `train.pkl`/`test.pkl`) | `manifest.md`, `manifest.csv`, `manifest.json` |
| Cấu hình (`parameters.txt`), `train_log.csv`, `valid_log.csv`, `*-leadtime.txt` | `artifacts/<bộ>/<mô hình>/` |
| Dự đoán từng cửa sổ (`window_idx,label,pred,score`; thứ tự = thứ tự `test.pkl`, không phải thời gian) | `predictions/<bộ>_<mô hình>.csv` + `.json` (đối chiếu với log gốc) |
| Nhật ký chạy tái tạo | `logs/` |
| Mã | `build_manifest.py`, `regen_predictions.py`, `run_all_regen.sh`, `../kaggle/regen_loganomaly_tbird.ipynb` |

**Không đưa lên git** (quá nặng, tái tạo được hoặc có SHA-256 để đối chiếu): log huấn luyện gốc (`run_logs.tar.gz`), checkpoint `.pth`, `train.pkl`/`test.pkl`, vocab, dữ liệu. `manifest.md` ghi tên và SHA-256 của chúng; `build_manifest.py` cần các file này khi chạy lại.

Kết quả đối chiếu: 8 dòng (BGL: DeepLog, LogAnomaly, LogRobust, CNN; Thunderbird: DeepLog, LogAnomaly, LogRobust, CNN) tái tạo khớp từng số TP/TN/FP/FN với log gốc. LogAnomaly–Thunderbird chạy trên Kaggle (GPU, `../kaggle/regen_loganomaly_tbird.ipynb`, 1004 s; tên tài khoản trong đường dẫn Kaggle đã thay bằng `<user>`). PLELog: chưa có dự đoán từng cửa sổ, nhưng có TP/TN/FP/FN (lấy từ file logger riêng của PLELog trong `logs/` của dự án, copy ở `artifacts/<bộ>/plelog/`; Precision tính từ số đếm khớp log gốc).

Chạy lại: từ `log-anomaly-detection/LogADEmpirical/`: `python results_week/baseline_manifest/regen_predictions.py --dataset bgl --model deeplog`.
