"""Builds the manifest of the baseline table: for every (dataset, model) row, the config, the original log,
the checkpoint (with SHA-256), the data files and the reported metrics, plus the status of the regenerated
per-window predictions. Read-only on experimental_results/ and run_logs.tar.gz; copies only small files.

Run from the project root:  python results_week/baseline_manifest/build_manifest.py
Writes results_week/baseline_manifest/{manifest.md,manifest.csv,manifest.json,artifacts/}
"""
import csv
import datetime
import glob
import hashlib
import json
import os
import re
import shutil
import tarfile

OUT = "results_week/baseline_manifest/"
EXP = "experimental_results/full/random/{}/20/"
KAGGLE = "../../results_week/loganomaly_tbird_kaggle/"
TAR = "run_logs.tar.gz"
MODELS = ["deeplog", "loganomaly", "logrobust", "cnn", "plelog"]
NAMES = {"deeplog": "DeepLog", "loganomaly": "LogAnomaly", "logrobust": "LogRobust", "cnn": "CNN", "plelog": "PLELog"}
LOG = {  # log of the run that produced the reported row
    ("bgl", "deeplog"): "deeplog_20261001_152226.log",
    ("bgl", "loganomaly"): "loganomaly_20261003_235349.log",
    ("bgl", "logrobust"): "logrobust_20261001_160459.log",
    ("bgl", "cnn"): "cnn_20261001_215920.log",
    ("bgl", "plelog"): "plelog_20261004_111908.log",
    ("tbird", "deeplog"): "deeplog_tbird_20261008_214639.log",
    ("tbird", "logrobust"): "logrobust_tbird_20261009_231613.log",
    ("tbird", "cnn"): "eval_cnn_tbird.log",
    ("tbird", "plelog"): "plelog_tbird_20261009_073548.log",
}
PLE_LOGGER = {  # PLELog writes TP/TN/FN/FP to its own logger file (project logs/), not to stdout
    "bgl": "logs/bgl_0_rd-50_mcs-100_ms--1_hidden_100_layer_1",
    "tbird": "logs/tdb_0_rd-50_mcs-100_ms--1_hidden_100_layer_1",
}
_sha_cache = {}


def sha256(path):
    if path not in _sha_cache:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
        _sha_cache[path] = h.hexdigest()
    return _sha_cache[path]


def file_info(path):
    if not os.path.isfile(path):
        return None
    return dict(path=path, bytes=os.path.getsize(path), sha256=sha256(path))


def parse_metrics(txt):
    m = {}
    c = re.findall(r"TP: (\d+), TN: (\d+), FP: (\d+), FN: (\d+)", txt)
    if c:
        m.update(zip(["TP", "TN", "FP", "FN"], map(int, c[-1])))
    r = re.findall(r"Precision: ([\d.]+)%?, Recall: ([\d.]+)%?, (?:F1-measure|F1): ([\d.]+)%?", txt)
    if r:
        m.update(zip(["precision", "recall", "f1"], map(float, r[-1])))
    else:  # PLELog prints Precision, Recall, Specificity, F1
        r = re.findall(r"Precision: ([\d.]+), Recall: ([\d.]+), Specificity: ([\d.]+), F1: ([\d.]+)", txt)
        if r:
            m.update(zip(["precision", "recall", "specificity", "f1"], map(float, r[-1])))
    th = re.findall(r"Best threshold (\d+)", txt)
    if th:
        m["best_threshold"] = int(th[-1])
    lt = re.findall(r"Lead time: ([\d.]+)", txt)
    if lt:
        m["lead_time"] = float(lt[-1])
    ep = re.findall(r"Early stopping|Starting epoch: (\d+)", txt)
    eps = [int(e) for e in ep if e]
    if eps:
        m["last_epoch_started"] = max(eps)
    return m


def main():
    os.makedirs(OUT + "artifacts", exist_ok=True)
    tar = tarfile.open(TAR)
    members = {m.name.split("/")[-1]: m for m in tar.getmembers() if m.isfile()}
    log_text = {n: tar.extractfile(m).read().decode("utf8", "ignore") for n, m in members.items()}
    date = lambda ts: datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")

    rows = []
    for ds in ["bgl", "tbird"]:
        D = EXP.format(ds)
        for model in MODELS:
            row = dict(dataset=ds, model=NAMES[model], key=model)
            md = D + model + "/"
            row["config"] = file_info(md + "parameters.txt")
            ck = md + ("model" if model == "plelog" else model + ".pth")
            row["checkpoint"] = file_info(ck)
            row["vocab"] = file_info(D + ("plelog/vocab" if model == "plelog" else model + "_vocab.pkl"))
            row["train_pkl"], row["test_pkl"] = file_info(D + "train.pkl"), file_info(D + "test.pkl")
            row["train_log_csv"], row["valid_log_csv"] = file_info(md + "train_log.csv"), file_info(md + "valid_log.csv")
            row["leadtime"] = file_info(D + model + "-leadtime.txt")
            row["note"] = ""
            lg = LOG.get((ds, model))
            if (ds, model) == ("tbird", "loganomaly"):
                # reported result = Kaggle run (10 test parts); the local run did not finish (see note)
                kp = KAGGLE + "model/"
                row["config"] = file_info(kp + "parameters.txt")
                row["checkpoint"] = file_info(kp + "loganomaly.pth")
                row["train_log_csv"], row["valid_log_csv"] = file_info(kp + "train_log.csv"), file_info(kp + "valid_log.csv")
                parts = sorted(glob.glob(KAGGLE + "test_part*.log"))
                tot = dict(TP=0, TN=0, FP=0, FN=0)
                for p in parts:
                    for k, v in parse_metrics(open(p, errors="ignore").read()).items():
                        if k in tot:
                            tot[k] += v
                tp, fp, fn = tot["TP"], tot["FP"], tot["FN"]
                pr, rc = 100 * tp / (tp + fp), 100 * tp / (tp + fn)
                row["metrics"] = dict(tot, precision=pr, recall=rc, f1=2 * pr * rc / (pr + rc), best_threshold=9)
                row["log"] = dict(name="Kaggle: " + KAGGLE + "test_part0..9.log (%d files)" % len(parts),
                                  date="2026-10-21")
                row["note"] = ("Số liệu = tổng 10 phần test chạy trên Kaggle (T4, 10 epoch). Bản chạy local "
                               "loganomaly_tbird_20261010_115131.log không ra kết quả (không có checkpoint local).")
            elif lg and lg in members:
                row["metrics"] = parse_metrics(log_text[lg])
                row["log"] = dict(name="run_logs.tar.gz:run_logs/" + lg, bytes=members[lg].size, date=date(members[lg].mtime))
                if (ds, model) == ("tbird", "cnn"):
                    row["note"] = ("Log huấn luyện cnn_tbird_20261010_033425.log không có dòng kết quả cuối; "
                                   "kết quả lấy từ eval_cnn_tbird.log (chạy đánh giá lại).")
                if (ds, model) == ("tbird", "deeplog"):
                    row["note"] = ("Có 3 log deeplog_tbird: ...193216 (14 KB, chạy dở), ...193321, ...214639 (dùng). "
                                   "Chỉ 214639 là log có kết quả cuối được báo cáo.")
                if model == "plelog":
                    lp = PLE_LOGGER[ds]
                    c = re.findall(r"TP: (\d+), TN: (\d+), FN: (\d+), FP: (\d+)", open(lp, errors="ignore").read())[-1]
                    tp, tn, fn, fp = map(int, c)  # NOTE the order in the PLELog logger line: TP, TN, FN, FP
                    chk = 100 * tp / (tp + fp)
                    assert abs(chk - row["metrics"]["precision"]) < 1e-3, "PLELog counts do not match the printed precision"
                    row["metrics"].update(TP=tp, TN=tn, FP=fp, FN=fn)
                    shutil.copy(lp, OUT + "artifacts/{}/plelog/{}".format(ds, os.path.basename(lp) + ".txt"))
                    row["note"] = ("TP/TN/FP/FN lấy từ file logger riêng của PLELog `%s` (copy: artifacts/%s/plelog/); "
                                   "stdout chỉ in Precision/Recall/Specificity/F1, và Precision tính từ số đếm khớp stdout. "
                                   "Dự đoán từng cửa sổ tái tạo bằng regen_plelog.py (TP/FP đếm theo luật gốc: nhãn của cửa sổ con đầu tiên bị gắn cờ)." % (lp, ds))
            else:
                row["metrics"], row["log"] = {}, None
            pj = OUT + "predictions/{}_{}.json".format(ds, model)
            row["predictions"] = json.load(open(pj)) if os.path.isfile(pj) else None
            # copy the small files next to the manifest
            ad = OUT + "artifacts/{}/{}/".format(ds, model)
            os.makedirs(ad, exist_ok=True)
            for k in ["config", "train_log_csv", "valid_log_csv", "leadtime"]:
                if row[k]:
                    shutil.copy(row[k]["path"], ad + os.path.basename(row[k]["path"]))
            if lg and lg in members:
                open(ad + lg, "w").write(log_text[lg])
            rows.append(row)

    json.dump(rows, open(OUT + "manifest.json", "w"), indent=2, ensure_ascii=False)

    fields = ["dataset", "model", "config", "log", "checkpoint", "checkpoint_sha256", "TP", "TN", "FP", "FN",
              "precision", "recall", "f1", "best_threshold", "predictions_match_original", "note"]
    with open(OUT + "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            m, p = r["metrics"], r["predictions"]
            w.writerow(dict(dataset=r["dataset"], model=r["model"], config=(r["config"] or {}).get("path"),
                            log=(r["log"] or {}).get("name"), checkpoint=(r["checkpoint"] or {}).get("path"),
                            checkpoint_sha256=(r["checkpoint"] or {}).get("sha256"),
                            **{k: m.get(k) for k in ["TP", "TN", "FP", "FN", "precision", "recall", "f1", "best_threshold"]},
                            predictions_match_original=(None if not p else p.get("match")), note=r["note"]))

    L = ["# Hồ sơ bảng baseline BGL / Thunderbird (cửa sổ 20, bước 20, chia theo thời gian 80/20)\n",
         "Tạo bởi `build_manifest.py`. Đường dẫn tính từ `log-anomaly-detection/LogADEmpirical/` "
         "(trừ Kaggle: `../../results_week/loganomaly_tbird_kaggle/`). Log gốc nằm trong `run_logs.tar.gz` "
         "(giải nén: `tar -xzf run_logs.tar.gz`). SHA-256 đầy đủ: `manifest.csv`/`manifest.json`.\n",
         "Cột *Dự đoán*: dự đoán từng cửa sổ tái tạo bằng suy luận từ checkpoint (`regen_predictions.py`), "
         "so với TP/TN/FP/FN trong log gốc.\n"]
    for ds, title in [("bgl", "BGL"), ("tbird", "Thunderbird")]:
        L += ["\n## %s\n" % title,
              "| Mô hình | TP | TN | FP | FN | Precision | Recall | F1 | Log gốc | Checkpoint (sha256) | Dự đoán |",
              "|---|--:|--:|--:|--:|--:|--:|--:|---|---|---|"]
        for r in [x for x in rows if x["dataset"] == ds]:
            m, p = r["metrics"], r["predictions"]
            g = lambda k, f="{}": f.format(m[k]) if k in m else "–"
            ck = r["checkpoint"]
            pred = "–" if not p else ("khớp log (%d cửa sổ)" % p["n_test_windows"] if p.get("match") else "KHÔNG khớp")
            L.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                r["model"], g("TP"), g("TN"), g("FP"), g("FN"), g("precision", "{:.3f}%"), g("recall", "{:.3f}%"),
                g("f1", "{:.3f}%"), "`%s`" % r["log"]["name"].split(":")[-1].strip() if r["log"] else "**không có**",
                ("`%s…` (%.1f MB)" % (ck["sha256"][:10], ck["bytes"] / 1e6)) if ck else "**không có**", pred))
        for r in [x for x in rows if x["dataset"] == ds and x["note"]]:
            L.append("\n- **%s:** %s" % (r["model"], r["note"]))
    L += ["\n## Tệp dùng chung\n"]
    for ds in ["bgl", "tbird"]:
        tr, te = [r for r in rows if r["dataset"] == ds][0]["train_pkl"], [r for r in rows if r["dataset"] == ds][0]["test_pkl"]
        L.append("- %s: `%s` (sha256 `%s…`), `%s` (sha256 `%s…`)" % (ds, tr["path"], tr["sha256"][:10], te["path"], te["sha256"][:10]))
    L.append("\nThư mục `artifacts/<dataset>/<model>/` chứa bản copy `parameters.txt`, `train_log.csv`, `valid_log.csv`, "
             "`*-leadtime.txt` và log gốc của từng dòng; `predictions/<dataset>_<model>.csv|json` là dự đoán từng cửa sổ.")
    open(OUT + "manifest.md", "w", encoding="utf8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
