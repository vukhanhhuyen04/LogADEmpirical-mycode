"""Regenerate per-window predictions of the baseline models from the saved checkpoints (inference only).

For every (dataset, model) it rebuilds the model with the options stored in the model's own parameters.txt,
loads the checkpoint, and replicates logadempirical/logdeep/tools/predict.py:
  * deeplog / loganomaly (predict_semi_supervised): a 20-line window is abnormal if ANY of its 10-line
    sub-windows has its next template outside the top-g candidates. We store the worst rank over the
    sub-windows (`score`), so the flag for any g is `score > g`.
  * logrobust / cnn (predict_supervised2): abnormal if ANY sub-window is classified abnormal. We store the
    largest P(abnormal) over the sub-windows (`score`) and the flag.
The per-window result is written in test.pkl order (`window_idx`; that order is the hash order of a Python
set, not chronological). The confusion matrix recomputed from these predictions is compared with the one
printed in the original log.

Run from the project root (needs dataset/<ds>/embeddings.json):
  python results_week/baseline_manifest/regen_predictions.py --dataset bgl --model deeplog [--out DIR]
Reads experimental_results/ (and the Kaggle folder for LogAnomaly-Thunderbird) read-only.
"""
import argparse
import ast
import json
import os
import pickle
import re
import sys
import tarfile
import time

sys.path.insert(0, ".")
import numpy as np
import torch
from torch.utils.data import DataLoader

from logadempirical.logdeep.dataset.log import log_dataset
from logadempirical.logdeep.dataset.sample import sliding_window
from logadempirical.logdeep.models.cnn import TextCNN
from logadempirical.logdeep.models.lstm import deeplog, loganomaly, robustlog

ROOT = "experimental_results/full/random/{}/20/"
KAGGLE = "../../results_week/loganomaly_tbird_kaggle/model/"
# the log that holds the reported result of each row (member of run_logs.tar.gz) -------------------------
LOGS = {
    ("bgl", "deeplog"): "deeplog_20261001_152226.log",
    ("bgl", "loganomaly"): "loganomaly_20261003_235349.log",
    ("bgl", "logrobust"): "logrobust_20261001_160459.log",
    ("bgl", "cnn"): "cnn_20261001_215920.log",
    ("tbird", "deeplog"): "deeplog_tbird_20261008_214639.log",
    ("tbird", "logrobust"): "logrobust_tbird_20261009_231613.log",
    ("tbird", "cnn"): "eval_cnn_tbird.log",
}
CHUNK = 2000  # unique windows per inference chunk (keeps memory low; windows are independent)
CHUNK_SEM = 400  # smaller chunks for models that use 300-d template embeddings (python lists, memory heavy)


def read_params(path):
    p = {}
    for line in open(path, encoding="utf8"):
        if ": " not in line:
            continue
        k, v = line.rstrip("\n").split(": ", 1)
        try:
            p[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            p[k] = v
    return p


def log_result(name):
    """(TP, TN, FP, FN) and 'Best threshold' of the last result in a log of run_logs.tar.gz."""
    with tarfile.open("run_logs.tar.gz") as t:
        txt = t.extractfile("run_logs/" + name).read().decode("utf8", "ignore")
    m = re.findall(r"TP: (\d+), TN: (\d+), FP: (\d+), FN: (\d+)", txt)[-1]
    th = re.findall(r"Best threshold (\d+)", txt)
    return tuple(int(x) for x in m), (int(th[-1]) if th else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["bgl", "tbird"])
    ap.add_argument("--model", required=True, choices=["deeplog", "loganomaly", "logrobust", "cnn"])
    ap.add_argument("--out", default="results_week/baseline_manifest/predictions/")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--exp_dir", default=None, help="folder with test.pkl and <model>_vocab.pkl (default: experimental_results/...)")
    ap.add_argument("--model_dir", default=None, help="folder with <model>.pth and parameters.txt (default: next to exp_dir)")
    ap.add_argument("--data_dir", default=None, help="folder with embeddings.json (default: data_dir of parameters.txt)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    kaggle = (a.dataset, a.model) == ("tbird", "loganomaly")
    D = a.exp_dir or ROOT.format(a.dataset)
    mdir = a.model_dir or (KAGGLE if kaggle else D + a.model + "/")
    opt = read_params(mdir + "parameters.txt")
    vocab = pickle.load(open(D + a.model + "_vocab.pkl", "rb"))
    data_dir = a.data_dir or opt["data_dir"]
    ckpt = mdir + a.model + ".pth"
    print("config:", mdir + "parameters.txt", "| checkpoint:", ckpt, "| vocab size", len(vocab), flush=True)

    if a.model in ("deeplog", "loganomaly"):
        net = (deeplog if a.model == "deeplog" else loganomaly)(
            input_size=opt["input_size"], hidden_size=opt["hidden_size"], num_layers=opt["num_layers"],
            vocab_size=len(vocab), embedding_dim=opt["embedding_dim"])
    elif a.model == "logrobust":
        net = robustlog(input_size=opt["input_size"], hidden_size=opt["hidden_size"],
                        num_layers=opt["num_layers"], vocab_size=len(vocab), embedding_dim=opt["embedding_dim"])
    else:
        net = TextCNN(opt["dim_model"], opt["seq_len"], 128)
    net = net.to(a.device)
    net.load_state_dict(torch.load(ckpt, map_location=a.device)["state_dict"])
    net.eval()

    test = pickle.load(open(D + "test.pkl", "rb"))
    labels = np.array([int(np.max(s["Label"])) for s in test], dtype=np.int8)
    keys = [tuple(s["EventId"]) for s in test]
    uniq = sorted(set(keys))
    print("test windows", len(test), "unique", len(uniq), "abnormal", int(labels.sum()), flush=True)

    score = {}
    t0 = time.time()
    step = CHUNK_SEM if opt["semantics"] else CHUNK
    for c0 in range(0, len(uniq), step):
        chunk = uniq[c0:c0 + step]
        data = [(k, 0) for k in chunk]
        if a.model in ("deeplog", "loganomaly"):
            seqs, lab = sliding_window(data, vocab, window_size=opt["history_size"], is_train=False,
                                       data_dir=data_dir, semantics=opt["semantics"])
        else:
            seqs, lab = sliding_window(data, vocab, window_size=opt["history_size"], is_train=False,
                                       data_dir=data_dir, semantics=opt["semantics"], is_predict_logkey=False,
                                       e_name=opt["embeddings"])
        dl = DataLoader(log_dataset(logs=seqs, labels=lab), batch_size=512, shuffle=False)
        worst = [0.0] * len(chunk)
        with torch.no_grad():
            for log, label in dl:
                idx = log["idx"].tolist()
                del log["idx"]
                feats = [x.to(a.device) for x in log["features"]]
                out, _ = net(feats, a.device) if a.model not in ("deeplog", "loganomaly") else \
                    net(features=feats, device=a.device)
                out = out.softmax(dim=-1)
                if a.model in ("deeplog", "loganomaly"):
                    order = torch.argsort(out, dim=1, descending=True)
                    lb = torch.as_tensor(label).view(-1).to(order.device)
                    hit = order == lb[:, None]
                    # rank of the next template; a template index outside the output (unseen template that the
                    # vocabulary maps to index len(vocab)) is never among the candidates -> worst rank
                    rank = torch.where(hit.any(dim=1), hit.int().argmax(dim=1) + 1,
                                       torch.full_like(lb, order.shape[1] + 1))
                    val = rank.cpu().numpy()
                else:
                    val = out[:, 1].cpu().numpy()  # P(abnormal) of the sub-window
                for i, v in enumerate(val):
                    worst[idx[i]] = max(worst[idx[i]], float(v))
        for k, w in zip(chunk, worst):
            score[k] = w
        print("  {}/{} windows done ({:.0f}s)".format(min(c0 + step, len(uniq)), len(uniq), time.time() - t0),
              flush=True)

    sc = np.array([score[k] for k in keys])
    if a.model in ("deeplog", "loganomaly"):
        # same rule as the original: flagged iff next template not in the first (Best threshold + 1) candidates,
        # and only num_candidates are kept by the original code
        if kaggle:  # result reported from the Kaggle run (10 test parts, "Best threshold 9" in every part log)
            ref, th = (48, 55663, 44286, 0), 9
        else:
            ref, th = log_result(LOGS[(a.dataset, a.model)])
        g = min(th + 1, opt["num_candidates"]) if th is not None else opt["num_candidates"]
        flag = (sc > g).astype(np.int8)
        meta = dict(rule="flag = score(max rank of next template over sub-windows) > g", g=g,
                    best_threshold_in_log=th)
    else:
        flag = (sc >= 0.5).astype(np.int8)  # argmax over 2 classes == P(abnormal) >= 0.5
        meta = dict(rule="flag = any sub-window argmax==abnormal (score = max P(abnormal) >= 0.5)")
        ref = log_result(LOGS[(a.dataset, a.model)])[0] if not kaggle else None
    tp = int(((flag == 1) & (labels == 1)).sum()); tn = int(((flag == 0) & (labels == 0)).sum())
    fp = int(((flag == 1) & (labels == 0)).sum()); fn = int(((flag == 0) & (labels == 1)).sum())
    got = (tp, tn, fp, fn)
    print("recomputed  TP/TN/FP/FN =", got)
    print("original log TP/TN/FP/FN =", ref, "->", "MATCH" if ref == got else ("n/a" if ref is None else "DIFFERENT"))

    tag = "{}_{}".format(a.dataset, a.model)
    with open(os.path.join(a.out, tag + ".csv"), "w") as f:
        f.write("window_idx,label,pred,score\n")
        for i in range(len(test)):
            f.write("{},{},{},{:.6g}\n".format(i, int(labels[i]), int(flag[i]), sc[i]))
    json.dump(dict(dataset=a.dataset, model=a.model, config=mdir + "parameters.txt", checkpoint=ckpt,
                   device=a.device, torch=torch.__version__, n_test_windows=len(test),
                   recomputed=dict(zip(["TP", "TN", "FP", "FN"], got)),
                   original_log=LOGS.get((a.dataset, a.model), "loganomaly_tbird_kaggle/test_part*.log"),
                   original=None if ref is None else dict(zip(["TP", "TN", "FP", "FN"], ref)),
                   match=(ref == got) if ref is not None else None, seconds=round(time.time() - t0, 1), **meta),
              open(os.path.join(a.out, tag + ".json"), "w"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
