"""
Main entry
# UPDATED: 2022-Feb-15
##########################
"""

from utils.quick_start import quick_start
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--model", "-m", type=str, required=True, help="name of models")
parser.add_argument("--dataset", "-d", type=str, required=True, help="name of datasets")
parser.add_argument("--gpu_id", type=int, default=0, help="id of gpu to use")

args, _ = parser.parse_known_args()

config_dict = {"gpu_id": args.gpu_id}

# quick_start(
#     model=args.model, dataset=args.dataset, config_dict=config_dict, save_model=True
# )

