#!/usr/bin/env python3
"""Train ONE RecBole route model (e.g. NCL, DiffRec) on the pre-split atomic files and dump its
per-user top-n list as `toolcache_<tool>.pkl`:

  { schema:'recbole_cache_v2', dataset, tool, model, topn,
    users:{ uid(str): {items:[iid str x topn], scores:[float x topn]} },
    metrics_valid:{recall@k, ndcg@k}, config:{...} }

* ids are the repo's own integer ids (RecBole token space == repo id space) -> no remapping.
* ranking masks only train-seen items per user, so one top-n list serves both validation and test users.
* only VALIDATION metrics are computed (used for base-route selection in assemble_route_cache.py).

Usage:
  python recbole_producer.py --ds Industrial --model NCL --tool ncl [--epochs 300] [--gpu 0]
  python recbole_producer.py --ds Industrial --model DiffRec --tool diffrec
"""
from __future__ import annotations
import argparse, hashlib, json, os, pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

# PyTorch>=2.6 defaults torch.load(weights_only=True), which RecBole's checkpoint reload cannot parse.
# Our checkpoints are locally produced/trusted -> restore the pre-2.6 behaviour globally.
_ORIG_TORCH_LOAD = torch.load
def _torch_load_compat(*a, **k):
    k.setdefault("weights_only", False)
    return _ORIG_TORCH_LOAD(*a, **k)
torch.load = _torch_load_compat

REPO = Path(__file__).resolve().parents[3]
RB_ROOT = REPO / "data" / "recbole"
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "artifacts" / "route_cache"

# Models trained without negative sampling. RecBole's default hyperparameters are kept for each model;
# only data/eval/epoch settings are overridden.
NO_NEG = {"DiffRec"}


def build_config_dict(ds, model, epochs, extra=None):
    cd = {
        "data_path": str(RB_ROOT),
        "benchmark_filename": ["train", "valid", "test"],
        "USER_ID_FIELD": "user_id",
        "ITEM_ID_FIELD": "item_id",
        "TIME_FIELD": "timestamp",
        "load_col": {"inter": ["user_id", "item_id", "timestamp"]},
        "eval_args": {"split": {"RS": [1, 0, 0]},  # ignored under benchmark_filename; files define split
                      "group_by": "user", "order": "TO", "mode": "full"},
        "metrics": ["Recall", "NDCG"],
        "topk": [10, 20, 50],
        "valid_metric": "Recall@50",
        "eval_batch_size": 4096,
        "train_batch_size": 4096,
        "epochs": epochs,
        "stopping_step": 10,
        "seed": 2020,
        "reproducibility": True,
        "checkpoint_dir": str(REPO / "outputs" / "recbole_saved"),
        "show_progress": False,
        "save_dataset": False,
        "save_dataloaders": False,
    }
    if model in NO_NEG:
        cd["train_neg_sample_args"] = None          # generative models: no negative sampling
    if extra:
        cd.update(extra)
    return cd


@torch.no_grad()
def rank_all_users(model, dataset, train_data, device, topn=200, batch=512):
    """Return {uid_token: (item_tokens[topn], scores[topn])} ranking ALL items, masking ONLY
    each user's TRAIN-seen items."""
    uid_field, iid_field = dataset.uid_field, dataset.iid_field
    n_items = dataset.item_num                      # includes [PAD]=0
    # train history in INTERNAL ids
    inter = train_data._dataset.inter_feat
    u_arr = inter[uid_field].numpy()
    i_arr = inter[iid_field].numpy()
    train_hist = defaultdict(list)
    for u, i in zip(u_arr, i_arr):
        train_hist[int(u)].append(int(i))
    model.eval()
    internal_uids = list(range(1, dataset.user_num))   # skip [PAD]=0
    out = {}
    from recbole.data.interaction import Interaction
    for s in range(0, len(internal_uids), batch):
        chunk = internal_uids[s:s + batch]
        interaction = Interaction({uid_field: torch.tensor(chunk, dtype=torch.long)}).to(device)
        scores = model.full_sort_predict(interaction)
        scores = scores.view(len(chunk), -1)           # -> [B, n_items]
        assert scores.shape[1] == n_items, (scores.shape, n_items)
        scores[:, 0] = -np.inf                          # mask [PAD] item
        for r, u in enumerate(chunk):
            h = train_hist.get(u)
            if h:
                scores[r, h] = -np.inf
        vals, idx = torch.topk(scores, topn, dim=1)     # internal iids
        idx_np = idx.cpu().numpy()
        vals_np = vals.float().cpu().numpy()
        u_tokens = dataset.id2token(uid_field, np.array(chunk))
        for r, ut in enumerate(u_tokens):
            it_tokens = dataset.id2token(iid_field, idx_np[r])
            out[str(ut)] = {"items": [str(x) for x in it_tokens],
                            "scores": [float(x) for x in vals_np[r]]}
    return out


def route_metrics(users_pred, ds, split_label=1, ks=(10, 20, 50)):
    """Recall@k / NDCG@k of a route's top-list against the VALIDATION target (label==1)."""
    import csv, math
    tgt = {}
    with open(REPO / "data" / ds / "interaction.csv") as f:
        for row in csv.DictReader(f):
            if str(row["label"]) == str(split_label):
                tgt[str(row["userid"])] = str(row["itemid"])
    out = {}
    for k in ks:
        rec = ndcg = 0.0
        n = 0
        for u, g in tgt.items():
            lst = users_pred.get(u, {}).get("items", [])
            n += 1
            if g in lst[:k]:
                rank = lst.index(g)          # 0-based
                rec += 1.0
                ndcg += 1.0 / math.log2(rank + 2)
        out[f"recall@{k}"] = rec / max(n, 1)
        out[f"ndcg@{k}"] = ndcg / max(n, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True)
    ap.add_argument("--model", required=True)        # NCL / DiffRec
    ap.add_argument("--tool", required=True)         # cache key: ncl / diffrec / lightgcn
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--topn", type=int, default=200)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out_dir", default=None)       # default: artifacts/route_cache/<ds>
    ap.add_argument("--data_path", default=str(RB_ROOT), help="Root containing prepared RecBole dataset directories")
    ap.add_argument("--extra_json", default=None)    # optional hyperparam overrides as JSON string
    args = ap.parse_args()

    torch.cuda.set_device(args.gpu)
    from recbole.config import Config
    from recbole.data import create_dataset, data_preparation
    from recbole.utils import init_seed, get_model, get_trainer

    extra = json.loads(args.extra_json) if args.extra_json else {}
    extra["gpu_id"] = str(args.gpu)
    # unique checkpoint dir per run (RecBole names checkpoints by timestamp; concurrent runs could collide)
    extra["checkpoint_dir"] = str(REPO / "outputs" / "recbole_saved" /
                                  f"{args.ds}_{args.tool}_{os.getpid()}")
    extra["data_path"] = args.data_path
    required = [Path(args.data_path) / args.ds / f"{args.ds}.{suffix}"
                for suffix in ("inter", "train.inter", "valid.inter", "test.inter")]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        ap.error("Missing prepared RecBole input files: " + ", ".join(missing))
    cd = build_config_dict(args.ds, args.model, args.epochs, extra)
    config = Config(model=args.model, dataset=args.ds, config_dict=cd)
    init_seed(config["seed"], config["reproducibility"])
    dataset = create_dataset(config)
    train_data, valid_data, _ = data_preparation(config, dataset)
    device = config["device"]
    model = get_model(config["model"])(config, train_data._dataset).to(device)
    trainer = get_trainer(config["MODEL_TYPE"], config["model"])(config, model)
    trainer.fit(train_data, valid_data, saved=True, show_progress=False)
    # load best checkpoint before ranking
    ckpt = trainer.saved_model_file
    trainer.model.load_state_dict(torch.load(ckpt, map_location=device)["state_dict"])
    preds = rank_all_users(trainer.model, dataset, train_data, device, topn=args.topn)

    mv = route_metrics(preds, args.ds, 1)

    mver = hashlib.md5((args.model + str(config["seed"])).encode()).hexdigest()[:12]
    sver = hashlib.md5(str(sorted(cd["benchmark_filename"])).encode()).hexdigest()[:12]
    blob = {
        "schema": "recbole_cache_v2", "dataset": args.ds, "tool": args.tool,
        "model": args.model, "model_version": mver, "split_version": sver, "topn": args.topn,
        "users": preds, "metrics_valid": mv,
        "config": {"epochs": args.epochs},
    }
    out_dir = Path(args.out_dir) if args.out_dir else DEFAULT_OUT / args.ds
    out_dir.mkdir(parents=True, exist_ok=True)
    out_f = out_dir / f"toolcache_{args.tool}.pkl"
    pickle.dump(blob, open(out_f, "wb"))


if __name__ == "__main__":
    main()
