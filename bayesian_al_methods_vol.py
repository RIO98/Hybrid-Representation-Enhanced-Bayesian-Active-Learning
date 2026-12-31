import argparse
import os
import random
from collections import OrderedDict
from glob import glob
from itertools import chain

import numpy as np
import pandas as pd

from bal.evaluator.volume import ACTIVE_SELECTORS, ActiveEvaluator
from bal.utils.utils import get_init_parameter_names, multiprocess_agent, read_lines, write_txt


def active_iterator(*args):
    return ActiveEvaluator(*args).run()


def get_args():
    parser = argparse.ArgumentParser(description="Volume-wise Bayesian active learning selector")
    parser.add_argument("--method", type=str, required=True)
    parser.add_argument("--stage", type=int, required=True)
    parser.add_argument("--n_layers", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--mode", type=str, choices=["databank", "testing"], required=True)
    parser.add_argument("--exp", type=str, required=True)
    parser.add_argument("-t", "--threshold", type=float, default=1e-3)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--coef", type=float, default=0.25)
    parser.add_argument("--loss", type=str, default="focal")
    parser.add_argument("--structure", type=str, default="Quad")
    parser.add_argument("--metric", type=str, default="dice")
    parser.add_argument("--n_classes", type=int, default=5)
    parser.add_argument("--increment", type=int, default=1)
    parser.add_argument("--buffer_size", type=int, default=6)
    parser.add_argument("--clip", action="store_false")
    parser.add_argument("--img_vmin", type=int, default=0)
    parser.add_argument("--img_vmax", type=int, default=255)
    parser.add_argument("--iteration", type=int, default=100000)
    parser.add_argument("--eval_save_root", type=str, default="./")
    parser.add_argument("--image_root", type=str, default="./")
    parser.add_argument("--txt_save_root", type=str, default="./")
    parser.add_argument("--pred_save_root", type=str, default="./")
    return parser.parse_args()


def class_initializer(cls, args):
    """Instantiate cls using only the keys accepted by its __init__ signature."""
    parameter_names = set(get_init_parameter_names(cls))
    return cls(**{k: v for k, v in args.items() if k in parameter_names})


def testing_mode(args, save_root, exp_n):
    out = multiprocess_agent(active_iterator, args)
    df = pd.concat(out)
    df.to_excel(os.path.join(save_root, f"{exp_n.split('_')[1]}_testing.xlsx"))


def databank_mode(args, in_args, exp_n, prev_bank_cases, prev_train_cases):
    out = multiprocess_agent(active_iterator, args)
    df = pd.concat(out)
    df.to_excel(os.path.join(in_args.eval_save_root, f"{exp_n.split('_')[1]}_databank.xlsx"))

    df = df.sort_values(by=["all"], ascending=False)
    top_df = df.head(in_args.buffer_size)
    buffer_cases = list(top_df.index.values)
    uncertainties = list(top_df.values)
    print(f"Selecting {in_args.increment} case(s) from {len(buffer_cases)} candidates")

    parameters = OrderedDict(
        [
            ("file_root", in_args.image_root),
            ("buffer_cases", buffer_cases),
            ("n_outputs", in_args.increment),
            ("bank_paths", prev_bank_cases),
            ("train_paths", prev_train_cases),
            ("coef", in_args.coef),
            ("clip", in_args.clip),
            ("img_vmin", in_args.img_vmin),
            ("img_vmax", in_args.img_vmax),
            ("uncertainty", uncertainties),
        ]
    )

    selector = class_initializer(ACTIVE_SELECTORS[in_args.method], parameters)
    adding_cases = set(selector.run())
    adding_slices = [p for p in prev_bank_cases if p.split(os.sep)[-2] in adding_cases]
    adding_slice_set = set(adding_slices)
    train_slices = list(chain(prev_train_cases, adding_slices))
    bank_slices = [p for p in prev_bank_cases if p not in adding_slice_set]

    next_stage = in_args.stage + 1
    write_txt(train_slices, os.path.join(in_args.txt_save_root, f"id-list_trial-{next_stage}_training-0.txt"))
    write_txt(bank_slices, os.path.join(in_args.txt_save_root, f"id-list_trial-{next_stage}_databank-0.txt"))


def main():
    in_args = get_args()
    random.seed(in_args.seed)
    np.random.seed(in_args.seed)

    exp_n = f"stage{in_args.stage}_iter{in_args.iteration}"
    test_root = os.path.join(in_args.pred_save_root, "testing")
    bank_root = os.path.join(in_args.pred_save_root, "databank")
    os.makedirs(in_args.eval_save_root, exist_ok=True)

    prev_train_cases = read_lines(os.path.join(in_args.txt_save_root, f"id-list_trial-{in_args.stage}_training-0.txt"))
    prev_bank_cases = read_lines(os.path.join(in_args.txt_save_root, f"id-list_trial-{in_args.stage}_databank-0.txt"))

    if in_args.mode == "testing":
        test_cases = [os.path.basename(r) for r in glob(os.path.join(test_root, "*"))]
        args = [[pt, in_args.threshold, test_root, bank_root, in_args.image_root, in_args.mode, in_args.n_classes] for pt in test_cases]
        testing_mode(args, in_args.eval_save_root, exp_n)
    else:
        bank_cases = [os.path.basename(r) for r in glob(os.path.join(bank_root, "*"))]
        args = [[pt, in_args.threshold, test_root, bank_root, in_args.image_root, in_args.mode, in_args.n_classes] for pt in bank_cases]
        databank_mode(args, in_args, exp_n, prev_bank_cases, prev_train_cases)


if __name__ == "__main__":
    main()
