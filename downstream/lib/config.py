"""Path-aware argparse for downstream MoE finetuning (replaces hard-coded home paths)."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch

_SA2GFM = Path(__file__).resolve().parents[2]
_AG = _SA2GFM / "attack_data_gen"
sys.path.insert(0, str(_AG))
from lib.paths import paths  # noqa: E402


def get_pretrain_datasets(dataset: str) -> list:
    data_name = dataset
    datasets = []
    if data_name == "cora":
        datasets = ["citeseer", "pubmed", "P-home", "wikics"]
    elif data_name == "citeseer":
        datasets = ["cora", "pubmed", "P-home", "wikics"]
    elif data_name == "pubmed":
        datasets = ["cora", "citeseer", "P-home", "wikics"]
    elif data_name == "P-tech":
        datasets = ["cora", "citeseer", "pubmed", "P-home", "wikics"]
    elif data_name == "P-home":
        datasets = ["cora", "citeseer", "pubmed", "wikics"]
    elif data_name == "wikics":
        datasets = ["cora", "citeseer", "pubmed", "P-home"]
    elif data_name == "arxiv":
        datasets = ["P-home", "P-tech", "wikics"]
    return datasets


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _torch_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _num_nodes_and_classes(data_path: str):
    data = _torch_load(data_path)
    if hasattr(data, "x") and data.x is not None:
        n = int(data.x.shape[0])
    elif hasattr(data, "enhanced_x_64") and data.enhanced_x_64 is not None:
        n = int(data.enhanced_x_64.shape[0])
    elif hasattr(data, "enhanced_x") and data.enhanced_x is not None:
        n = int(data.enhanced_x.shape[0])
    else:
        raise ValueError(f"No x / enhanced_x_64 / enhanced_x in {data_path}")
    c = int(data.y.max().item()) + 1
    return n, c


def get_args():
    parser = argparse.ArgumentParser("SA2GFM_downstream")
    parser.add_argument("--dataset", type=str, default="cora")
    parser.add_argument("--seed", type=int, default=39)
    parser.add_argument("--shot_num", type=int, default=1)
    parser.add_argument("--unify_dim", type=int, default=64)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--head_dim", type=int, default=16)
    parser.add_argument("--gamma", type=float, default=5.0)
    parser.add_argument("--tau", type=float, default=0.0)
    parser.add_argument("--lambda_var", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--gcn_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--out_channels", type=int, default=64)
    parser.add_argument("--hid_units", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Train-only optimization steps per split; test accuracy computed once after all epochs",
    )
    parser.add_argument(
        "--split_id",
        type=int,
        default=-1,
        help="If >= 0, only run this few-shot split index; -1 = all splits up to --num-splits",
    )
    parser.add_argument("--moe_weight", type=float, default=0.1)
    parser.add_argument("--structure_weight", type=float, default=0.1)
    parser.add_argument("--bucket_boundaries", type=int, nargs="+", default=[30, 100])
    parser.add_argument("--inter_cluster_optimizer", default=True)
    parser.add_argument("--appnp_alpha", type=float, default=0.1)
    parser.add_argument("--appnp_k", type=int, default=10)
    parser.add_argument("--inter_cluster_threshold", type=float, default=0.5)
    parser.add_argument("--inter_cluster_temperature", type=float, default=10.0)
    parser.add_argument("--moe_embedding_weight", type=float, default=0.1)
    parser.add_argument("--multi_embedding_weight", type=float, default=0.9)
    parser.add_argument(
        "--attack_type",
        default="none",
        choices=["none", "random", "targeted_poisoning", "targeted_evasion"],
    )
    parser.add_argument("--attack_ratio", type=float, default=0.1)
    parser.add_argument("--p", type=int, default=1)
    parser.add_argument("--random_attack_type", default="feature", choices=["feature", "structure"])
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument(
        "--num-splits",
        type=int,
        default=-1,
        help="Number of few-shot splits to run (-1: 200, or 3000 if dataset is arxiv)",
    )
    parser.add_argument("--no-swanlab", action="store_true")
    args = parser.parse_args()

    dr = paths.data_root
    ds = args.dataset

    if args.attack_type == "none":
        args.data_path = str(dr / "ori" / f"{ds}.pt")
    elif args.attack_type == "targeted_poisoning":
        sub = paths.attack_post_dir / f"{ds}_p{args.p}_final"
        args.data_path = str(sub / f"{ds}_poisoning_final.pt")
    elif args.attack_type == "targeted_evasion":
        sub = paths.attack_post_dir / f"{ds}_p{args.p}_final"
        args.data_path = str(sub / f"{ds}_evasion_final.pt")
    elif args.attack_type == "random":
        if args.random_attack_type == "feature":
            args.data_path = str(paths.attack_random_dir / f"{ds}_feature_p{args.attack_ratio}.pt")
        else:
            args.data_path = str(paths.attack_random_dir / f"{ds}_structure_p{args.attack_ratio}.pt")
    else:
        raise ValueError(args.attack_type)

    args.pre_train_model_dir_single = str(paths.save_model_dir)
    args.pre_train_model_dir_many = str(dr / "save_model_many")
    args.communitys_dir = str(paths.communities_dir)
    args.community_file = str(paths.communities_dir / f"{ds}_communities.pt")
    args.down_data_dir = str(paths.few_shot_dir / ds / f"{args.shot_num}shot")

    emb_path = dr / "reduced_embeddings" / f"{ds}_reduced_embeddings.pt"
    if emb_path.is_file():
        args.txt_features = _torch_load(str(emb_path))["embeddings"]
    else:
        args.txt_features = None

    set_seed(args.seed)
    args.num_nodes, args.num_classes = _num_nodes_and_classes(args.data_path)

    if args.num_splits < 0:
        args.num_splits = 3000 if ds == "arxiv" else 200
    return args
