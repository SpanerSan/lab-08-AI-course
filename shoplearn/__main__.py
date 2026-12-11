"""Command line entry point for shoplearn."""
import argparse
import hashlib
import json
import sys

import numpy as np
from lab08_core import ShopParams, compare_strategies, greedy_policy, run_value_iteration, score_policy
from .learners import bellman_backup, epsilon_greedy, q_update
from .training import GAMMA, Settings, Training, load_checkpoint, save_checkpoint


def parser():
    root = argparse.ArgumentParser(description="Resumable shop learner")
    commands = root.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--fee", type=int, required=True)
    train.add_argument("--days", type=int, required=True)
    train.add_argument("--seed", type=int, required=True)
    train.add_argument("--out", required=True)
    train.add_argument("--resume")
    train.add_argument("--alpha", type=float)
    train.add_argument("--half-life", type=float)
    train.add_argument("--epsilon", type=float)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("file")
    compare = commands.add_parser("compare")
    compare.add_argument("--fee", type=int, required=True)
    compare.add_argument("--days", type=int, required=True)
    compare.add_argument("--n-seeds", type=int, required=True)
    return root


def train_command(args):
    if args.days < 1:
        raise ValueError("days must be positive")
    if args.resume is not None:
        training = load_checkpoint(args.resume)
        saved = training.settings
        for key in ("fee", "seed", "alpha", "half_life", "epsilon"):
            supplied = getattr(args, key)
            if supplied is not None and supplied != getattr(saved, key):
                raise ValueError(f"resume setting mismatch: {key}")
    else:
        defaults = Settings(args.fee, args.seed)
        training = Training(Settings(
            args.fee, args.seed,
            defaults.alpha if args.alpha is None else args.alpha,
            defaults.half_life if args.half_life is None else args.half_life,
            defaults.epsilon if args.epsilon is None else args.epsilon))
    training.advance(args.days)
    save_checkpoint(training, args.out)


def evaluate_command(args):
    training = load_checkpoint(args.file)
    policy = greedy_policy(training.q, training.mask)
    score = score_policy(training.params, policy, GAMMA)
    optimum = run_value_iteration(training.params, GAMMA, bellman_backup).score
    return dict(days_trained=training.days, fee=training.settings.fee,
                seed=training.settings.seed, score=score, optimum=optimum,
                regret=optimum-score, policy=policy.probs.argmax(axis=1).tolist(),
                q_sha256=hashlib.sha256(np.ascontiguousarray(
                    training.q, dtype="<f8").tobytes()).hexdigest())


def compare_command(args):
    if args.fee < 0 or args.days < 1 or args.n_seeds < 2:
        raise ValueError("fee must be nonnegative, days positive, n-seeds at least two")
    result = compare_strategies(ShopParams(order_fixed_cost=args.fee), GAMMA,
                                backup=bellman_backup, choose_action=epsilon_greedy,
                                update=q_update, q_steps=args.days,
                                seeds=tuple(range(args.n_seeds)))
    return dict(fee=args.fee, days=args.days, n_seeds=args.n_seeds,
                optimum=result.optimum, routes=result.rows())


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "train":
            train_command(args)
        else:
            result = evaluate_command(args) if args.command == "evaluate" else compare_command(args)
            print(json.dumps(result, allow_nan=False))
        return 0
    except (ValueError, OSError, TypeError, OverflowError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
