"""Regenerate the per-window predictions of PLELog (inference only) and compare them with the original run.

PLELog's final evaluation (logadempirical/PLELog/approaches/RNN_pipeline.py::evaluate_online) works in 2 steps:
 1. the AttGRU model classifies every 10-template instance of the saved test split (file `test-hdfs` written by
    record_data); every instance predicted abnormal puts its pattern "-".join(templates) into `abnormal_insts`;
 2. every 20-line window of test.pkl is flagged if ANY of its 10-line sub-windows has a pattern in
    `abnormal_insts` (first flagged sub-window decides TP/FP, see the original code; we replicate it).
This script reloads the checkpoint (`plelog/model`), vocab (`plelog/vocab`), the saved `test-hdfs`, rebuilds
step 1 and step 2 and writes one row per test window (test.pkl order).

Run from the project root:
  python results_week/baseline_manifest/regen_plelog.py --dataset bgl|tbird [--device cpu]
Reads experimental_results/ read-only. Writes results_week/baseline_manifest/predictions/<dataset>_plelog.{csv,json}.
"""
import argparse
import ast
import glob
import json
import os
import pickle
import re
import sys
import time

sys.path.insert(0, ".")
import numpy as np
import pandas as pd
import torch

from logadempirical.PLELog.data.DataLoader import batch_data_variable_with_tag_logits, data_iter
from logadempirical.PLELog.data.Instance import Instance
from logadempirical.PLELog.model.GRU import AttGRUModel
from logadempirical.PLELog.utils.ADHelper import AnomalyDetectionBCELoss
from logadempirical.PLELog.utils.Config import Configurable

CFG = {"bgl": "BGL", "tbird": "TDB"}
LOGGER = {  # PLELog's own logger file: the counts printed by the original run (order: TP, TN, FN, FP)
    "bgl": "logs/bgl_0_rd-50_mcs-100_ms--1_hidden_100_layer_1",
    "tbird": "logs/tdb_0_rd-50_mcs-100_ms--1_hidden_100_layer_1",
}


def read_params(path):
    p = {}
    for line in open(path, encoding="utf8"):
        if ": " in line:
            k, v = line.rstrip("\n").split(": ", 1)
            try:
                p[k] = ast.literal_eval(v)
            except (ValueError, SyntaxError):
                p[k] = v
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["bgl", "tbird"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--exp_dir", default=None, help="folder that contains plelog/ and test.pkl")
    ap.add_argument("--data_dir", default=None, help="folder with <log>_templates.csv and the .vec file")
    ap.add_argument("--out", default="results_week/baseline_manifest/predictions/")
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    D = a.exp_dir or "experimental_results/full/random/{}/20/".format(a.dataset)
    opt = read_params(D + "plelog/parameters.txt")
    opt["output_dir"] = D
    data_dir = a.data_dir or opt["data_dir"]
    config = Configurable("logadempirical/PLELog/config/{}.cfg".format(CFG[a.dataset]), [], opt)

    vocab = pickle.load(open(config.save_vocab_path, "rb"))
    vec = vocab.load_pretrained_embs(os.path.join(data_dir, os.path.basename(config.pretrained_embeddings_file)))
    model = AttGRUModel(vocab, config, vec)
    model.load_state_dict(torch.load(config.save_model_path, map_location="cpu"))
    if a.device != "cpu":
        model = model.cuda()
    model.eval()
    clf = AnomalyDetectionBCELoss(model, vocab)
    yes = vocab.tag2id("yes")
    print("checkpoint:", config.save_model_path, "| vocab:", config.save_vocab_path, "| device", a.device, flush=True)

    # ---- step 1: saved test split (instances of 10 templates) -> predicted-abnormal patterns
    test_file = glob.glob(D + "plelog/train-7/*/test-hdfs")[0]
    intern = {}
    insts = []
    with open(test_file, encoding="utf8") as f:
        lines = [l.rstrip("\n") for l in f if l.strip()]
    for k in range(0, len(lines), 2):
        ev = [intern.setdefault(e, e) for e in lines[k].split(" ")]
        blk, typ = lines[k + 1].split(",")[:2]
        insts.append(Instance(ev, blk, "yes" if typ == "Anomaly" else "no", "Normal" if typ == "Normal" else "Anomalous"))
    del lines
    print("test instances:", len(insts), "(file", test_file + ")", flush=True)
    prob = {}
    abnormal = set()
    t0 = time.time()
    with torch.no_grad():
        for batch in data_iter(insts, config.test_batch_size, False):
            tinst = batch_data_variable_with_tag_logits(batch, vocab)
            if a.device != "cpu":
                tinst.to_cuda(clf.device)
            pred_tags, logits = clf.classifier(tinst.inputs, vocab, a.threshold)
            for inst, tag, lg in zip(batch, pred_tags.tolist(), logits):
                pat = "-".join(inst.src_events)
                prob[pat] = lg[yes]
                if tag == yes:
                    abnormal.add(pat)
    print("patterns: {} | predicted abnormal: {} ({:.0f}s)".format(len(prob), len(abnormal), time.time() - t0), flush=True)

    # ---- step 2: 20-line windows of test.pkl
    df = pd.read_csv(os.path.join(data_dir, "{}_templates.csv".format(opt["log_file"])))
    id2tem = {r["EventId"]: "$$".join(r["EventTemplate"].lower().split()) for r in df.to_dict("records")}
    test = pickle.load(open(D + "test.pkl", "rb"))
    rows = []
    TP = FP = TN = FN = 0  # counted exactly like the original code
    for idx, seq in enumerate(test):
        line = list(seq["EventId"])
        lbls = seq["Label"].tolist() if not isinstance(seq["Label"], int) else seq["Label"]
        line = ["padding"] * (max(10, len(line)) - len(line)) + line
        sess = int(max(lbls)) if not isinstance(lbls, int) else int(lbls)
        if sess == 1:
            FN += 1
        else:
            TN += 1
        first, sub_label, score = -1, -1, 0.0
        for i in range(len(line) - 10 + 1):
            pat = "-".join(id2tem.get(x, "padding") for x in line[i:i + 10])
            score = max(score, prob.get(pat, 0.0))
            if first < 0 and pat in abnormal:
                first = i
                sub_label = int(max(lbls[i:i + 10])) if not isinstance(lbls, int) else int(lbls)
        if first >= 0:
            if sub_label == 1:
                TP += 1
            else:
                FP += 1
        rows.append((idx, sess, int(first >= 0), score, first, sub_label))
    TN -= FP
    FN -= TP
    got = (TP, TN, FP, FN)
    txt = open(LOGGER[a.dataset], errors="ignore").read()
    c = re.findall(r"TP: (\d+), TN: (\d+), FN: (\d+), FP: (\d+)", txt)[-1]
    ref = (int(c[0]), int(c[1]), int(c[3]), int(c[2]))
    print("recomputed  TP/TN/FP/FN =", got)
    print("original log TP/TN/FP/FN =", ref, "->", "MATCH" if got == ref else "DIFFERENT")

    arr = np.array([(r[1], r[2]) for r in rows])
    std = (int(((arr[:, 1] == 1) & (arr[:, 0] == 1)).sum()), int(((arr[:, 1] == 0) & (arr[:, 0] == 0)).sum()),
           int(((arr[:, 1] == 1) & (arr[:, 0] == 0)).sum()), int(((arr[:, 1] == 0) & (arr[:, 0] == 1)).sum()))
    tag = "{}_plelog".format(a.dataset)
    with open(os.path.join(a.out, tag + ".csv"), "w") as f:
        f.write("window_idx,label,pred,score,first_flagged_sub,sub_label_at_flag\n")
        for r in rows:
            f.write("{},{},{},{:.6g},{},{}\n".format(*r))
    json.dump(dict(dataset=a.dataset, model="plelog", config=D + "plelog/parameters.txt",
                   checkpoint=config.save_model_path, device=a.device, torch=torch.__version__,
                   n_test_windows=len(test), n_test_instances=len(insts), n_abnormal_patterns=len(abnormal),
                   recomputed=dict(zip(["TP", "TN", "FP", "FN"], got)),
                   original_log=LOGGER[a.dataset], original=dict(zip(["TP", "TN", "FP", "FN"], ref)),
                   match=got == ref, threshold=a.threshold,
                   confusion_window_label_vs_pred=dict(zip(["TP", "TN", "FP", "FN"], std)),
                   rule="pred = any 10-line sub-window pattern predicted abnormal (score = max P(abnormal) over "
                        "sub-windows). Original TP/FP counting uses the label of the FIRST flagged sub-window, "
                        "so `recomputed` follows that rule; confusion_window_label_vs_pred uses the window label."),
              open(os.path.join(a.out, tag + ".json"), "w"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
