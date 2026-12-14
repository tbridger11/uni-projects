"""Menu for running the project without editing the scripts.

    python -m src.cli                      show the menu
    python -m src.cli list                 list every model setup
    python -m src.cli train mixed-250k     train one setup
    python -m src.cli evaluate mixed-250k  evaluate one setup
    python -m src.cli random | tune | plot

The work is still done by the original scripts. This file only picks which of
their settings to use, so running those scripts directly works as before.
"""
import argparse
import csv
import runpy
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_FILE = (
    PROJECT_ROOT / "results" / "evaluations" / "evaluation_results.csv"
)

SEEDS = [42, 123, 999]
TEST_SIZES = [5, 10, 15, 20, 30, 40]
EVAL_SEEDS = list(range(1000, 1250))


def setup(label, script, function, folder, name, algorithm, sizes, steps,
          seeds=SEEDS):
    return {
        "label": label,
        "script": script,
        "function": function,
        "folder": folder,
        "name": name,
        "algorithm": algorithm,
        "sizes": sizes,
        "steps": steps,
        "seeds": seeds,
    }


FIXED = ("ppo_baseline", "train_ppo", "baseline",
         "ppo_{size}x{size}_baseline_{k}k_seed{seed}", "PPO")
FIXED_TUNED = ("ppo_15x15_optuna", "train_ppo", "baseline_optuna",
               "ppo_{size}x{size}_optuna_{k}k_seed{seed}", "PPO_OPTUNA")
MIXED = ("ppo_mixed", "train_mixed_ppo", "mixed",
         "ppo_mixed_{k}k_seed{seed}", "PPO_MIXED")
MIXED_TUNED = ("ppo_mixed_optuna", "train_mixed_ppo", "mixed_optuna",
               "ppo_mixed_optuna_{k}k_seed{seed}", "PPO_MIXED_OPTUNA")
PLR = ("ppo_plr", "train_ppo_plr", "plr_inspired",
       "ppo_plr_inspired_{k}k_seed{seed}", "PPO_PLR_INSPIRED")

# One line for each block that used to need uncommenting.
SETUPS = {
    "fixed-250k": setup("Fixed 5x5, 10x10, 15x15 and 20x20, 250k steps",
                        *FIXED, [5, 10, 15, 20], 250_000),
    "fixed-15-500k": setup("Fixed 15x15, 500k steps",
                           *FIXED, [15], 500_000),
    "fixed-15-tuned-250k": setup("Fixed 15x15, Optuna-tuned, 250k steps",
                                 *FIXED_TUNED, [15], 250_000),
    "fixed-15-tuned-500k": setup("Fixed 15x15, Optuna-tuned, 500k steps",
                                 *FIXED_TUNED, [15], 500_000),
    "mixed-250k": setup("Mixed sizes, 250k steps",
                        *MIXED, ["mixed"], 250_000),
    "mixed-500k": setup("Mixed sizes, 500k steps",
                        *MIXED, ["mixed"], 500_000),
    "mixed-tuned-250k": setup("Mixed sizes, Optuna-tuned, 250k steps",
                              *MIXED_TUNED, ["mixed"], 250_000),
    "mixed-tuned-500k": setup("Mixed sizes, Optuna-tuned, 500k steps",
                              *MIXED_TUNED, ["mixed"], 500_000),
    "plr-50k": setup("PLR-inspired, 50k steps (2 seeds)",
                     *PLR, ["plr"], 50_000, [42, 123]),
    "plr-250k": setup("PLR-inspired, 250k steps",
                      *PLR, ["plr"], 250_000),
    "plr-500k": setup("PLR-inspired, 500k steps",
                      *PLR, ["plr"], 500_000),
}


def confirm(question, yes=False):
    """Ask yes or no. Anything except y or yes counts as no."""
    if yes:
        return True
    return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")


def choose(title, options, leave="Back"):
    """Show a numbered list and return the key picked, or None for 0."""
    print(f"\n{title}")
    for number, label in enumerate(options.values(), start=1):
        print(f"  {number:>2}) {label}")
    print(f"   0) {leave}")

    while True:
        answer = input("> ").strip()
        if answer == "0":
            return None
        if answer.isdecimal() and 1 <= int(answer) <= len(options):
            return list(options)[int(answer) - 1]
        print(f"Please type a number from 0 to {len(options)}.")


def models(chosen):
    """List (size, seed, model name, model path) for each model in a setup."""
    found = []
    for size in chosen["sizes"]:
        for seed in chosen["seeds"]:
            name = chosen["name"].format(
                size=size, seed=seed, k=chosen["steps"] // 1000
            )
            path = PROJECT_ROOT / "saved models" / chosen["folder"] / name
            found.append((size, seed, name, path))
    return found


def rows_already_saved(names):
    if not RESULTS_FILE.exists():
        return 0
    with open(RESULTS_FILE, newline="") as file:
        return sum(row["model_name"] in names for row in csv.DictReader(file))


def load(module):
    # Imported only when needed, so the menu opens without loading PyTorch.
    return __import__(f"src.{module}", fromlist=["_"])


def train(chosen, yes=False):
    todo = models(chosen)
    saved = sum(path.with_suffix(".zip").exists() for *_, path in todo)
    print(f"\n{chosen['label']}: {len(todo)} models to train.")
    if saved and not confirm(
        f"This overwrites {saved} saved models. Continue?", yes
    ):
        print("Nothing was changed.")
        return

    module = load(f"training.{chosen['script']}")
    train_model = getattr(module, chosen["function"])
    for size, seed, name, _ in todo:
        settings = {
            "timesteps": chosen["steps"],
            "model_name": name,
            "save_folder": chosen["folder"],
            "seed": seed,
        }
        if isinstance(size, int):
            settings["size"] = size
        train_model(**settings)
    print("\nTRAINING COMPLETE")


def evaluate(chosen, yes=False):
    todo = []
    for model in models(chosen):
        if model[3].with_suffix(".zip").exists():
            todo.append(model)
        else:
            print(f"Skipping missing model: {model[2]}")
    if not todo:
        print("No saved models for this setup. Train it first.")
        return

    rows = rows_already_saved({name for _, _, name, _ in todo})
    if rows and not confirm(
        f"{rows} results are already saved for these models. "
        "Add duplicate rows?", yes
    ):
        print("Nothing was changed.")
        return

    module = load("evaluation.evaluate_ppo")
    for size, seed, name, path in todo:
        print(f"Evaluating: {name}")
        for test_size in TEST_SIZES:
            results = module.evaluate_model(
                model_path=str(path),
                test_size=test_size,
                eval_seeds=EVAL_SEEDS,
            )
            module.save_result(
                algorithm=chosen["algorithm"],
                model_name=name,
                train_size=size,
                test_size=test_size,
                timesteps=chosen["steps"],
                seed=seed,
                episodes=len(EVAL_SEEDS),
                results_dict=results,
            )
            print(
                f"  Test {test_size}x{test_size}"
                f" | Success = {results['success_rate']:.3f}"
                f" | Timeout = {results['timeout_rate']:.3f}"
            )
    print("\nEVALUATION COMPLETE")


def random_baselines(yes=False):
    names = {
        f"random_{kind}_seed{seed}"
        for kind in ("action", "nav_only") for seed in SEEDS
    }
    rows = rows_already_saved(names)
    if rows and not confirm(
        f"{rows} random-agent results are already saved. "
        "Add duplicate rows?", yes
    ):
        print("Nothing was changed.")
        return
    for script in ("evaluate_random", "evaluate_random_nav_only"):
        runpy.run_module(f"src.evaluation.{script}", run_name="__main__")


def tune(yes=False):
    if confirm(
        "This runs 40 training trials and overwrites the saved Optuna "
        "results. Continue?", yes
    ):
        load("training.tune_mixed_ppo").main()
    else:
        print("Nothing was changed.")


def plot():
    load("plotting.plot_results").main()


def menu():
    actions = {
        "train": "Train models",
        "evaluate": "Evaluate saved models",
        "random": "Evaluate the random agents",
        "tune": "Retune the mixed agent with Optuna",
        "plot": "Make the plots and tables",
    }
    action = choose("What do you want to run?", actions, leave="Quit")
    if action is None:
        return
    if action in ("train", "evaluate"):
        labels = {key: value["label"] for key, value in SETUPS.items()}
        key = choose(f"{actions[action]}: which setup?", labels)
        if key is None:
            return menu()
        run(action, key)
    else:
        run(action)


def run(action, key=None, yes=False):
    if action == "train":
        train(SETUPS[key], yes)
    elif action == "evaluate":
        evaluate(SETUPS[key], yes)
    elif action == "random":
        random_baselines(yes)
    elif action == "tune":
        tune(yes)
    elif action == "plot":
        plot()


def main():
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="Train, evaluate and plot. Run with no options for a menu.",
    )
    parser.add_argument(
        "action", nargs="?",
        choices=["list", "train", "evaluate", "random", "tune", "plot"],
    )
    parser.add_argument(
        "setup", nargs="?", choices=list(SETUPS), metavar="setup",
        help="which models to train or evaluate (see: list)",
    )
    parser.add_argument(
        "--yes", action="store_true", help="answer yes to every question",
    )
    args = parser.parse_args()

    if args.action in ("train", "evaluate") and args.setup is None:
        parser.error(f"{args.action} needs a setup. See: python -m src.cli list")

    try:
        if args.action is None:
            menu()
        elif args.action == "list":
            for key, value in SETUPS.items():
                print(f"{key:<22}{value['label']}")
        else:
            run(args.action, args.setup, args.yes)
    except (KeyboardInterrupt, EOFError):
        print("\nStopped.")


if __name__ == "__main__":
    main()
