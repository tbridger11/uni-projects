# COMP1818 MiniGrid Generalisation Project

This project compares PPO models trained on fixed and mixed grid sizes, including a simplified PLR-inspired size sampler, using the existing evaluation and plotting pipeline.

| | |
| :-- | :-- |
| **Author** | Toby Michael Bridger |
| **Email** | tbridger11ongithub@gmail.com |
| **Module** | COMP1818, Term 1 |
| **Submitted** | 18th Nov 2026 |
| **Result** | 72/100 |
| **Report** | [Read the report (PDF)](Toby_Bridger_COMP1818_Report.pdf) |

> The original scripts, trained models and results are unchanged since submission. After marking, I tidied this README and added the report, the charts and a [menu](#menu) (`src/cli.py`) that runs the original scripts. See the [last version before the deadline](https://github.com/tbridger11/uni-projects/tree/808bcae3329e60278a9daabbb8734f6b42033490).
>
> The report links to `COMP1818_Project`, where this project used to live. Everything from it is now in this folder.

## Contents

- [Results](#results)
- [Disclaimer](#disclaimer)
- [Project layout](#project-layout)
- [Setup](#setup)
- [Menu](#menu)
- [Training](#training)
- [Evaluation](#evaluation)
- [Plots and tables](#plots-and-tables)
- [TensorBoard](#tensorboard)
- [Acknowledgements](#acknowledgements)
- [AI assistance](#ai-assistance)

## Results

**Training on a mix of sizes only paid off once the agent was tuned.** Tuned with Optuna, it had the best average of any agent, at 86%. Agents trained only on 15x15 grids did best on the two sizes no agent had trained on.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/success-by-size-dark.svg">
    <img src="images/success-by-size-light.svg" alt="Line chart of success rate by grid size. On 40x40 grids, which no agent trained on: fixed 15x15 65%, mixed sizes tuned 61%, random navigation 47%, mixed sizes untuned 37%" width="100%">
  </picture>
</p>

### Every agent after 250,000 steps

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/minigrid-table-dark.png">
    <img src="images/minigrid-table-light.png" alt="Results table: success rate for eight trained agents and two random ones on grids from 5x5 to 40x40. Average across all sizes: mixed sizes, Optuna-tuned 86.1%, fixed 10x10 82.4%, fixed 15x15 Optuna-tuned 79.0%, fixed 15x15 78.4%, mixed sizes PLR-inspired 75.6%, mixed sizes 74.8%, fixed 5x5 74.0%, fixed 20x20 44.5%, random navigation 60.3%, random action 34.4%" width="100%">
  </picture>
</p>

<p align="center"><sub>Success rate (%), as mean ± standard deviation over three training seeds, with 250 test episodes per seed and size. Best in each column in bold.</sub></p>

- **Bigger wasn't better.** Training only on 20x20 grids gave the worst average of any trained agent, and the three runs varied widely
- **Tuning helped the mixed agent most.** Its average on the unseen sizes rose from 47% to 67%. The same settings made the fixed 15x15 agent worse there
- **The PLR-inspired agent didn't help at this budget.** It scored about the same as plain mixed training on the unseen sizes

### Twice the training

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/training-budget-dark.svg">
    <img src="images/training-budget-light.svg" alt="Average success rate on 30x30 and 40x40 grids after 250,000 and 500,000 steps: PLR-inspired 45% to 64%, fixed 15x15 tuned 63% to 72%, fixed 15x15 70% to 72%, mixed sizes tuned 67% to 66%" width="100%">
  </picture>
</p>

<details>
<summary><b>Full results after 500,000 steps</b></summary>

| Trained on | 5x5 | 10x10 | 15x15 | 20x20 | 30x30 | 40x40 | Average |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Fixed 15x15, Optuna-tuned | 95.9&nbsp;±&nbsp;7.2 | 91.9&nbsp;±&nbsp;2.2 | **97.7&nbsp;±&nbsp;3.9** | **94.9&nbsp;±&nbsp;3.6** | 77.5&nbsp;±&nbsp;3.0 | 65.6&nbsp;±&nbsp;1.8 | **87.2** |
| Fixed 15x15 | 95.9&nbsp;±&nbsp;7.2 | 90.7&nbsp;±&nbsp;8.1 | 97.3&nbsp;±&nbsp;3.6 | 94.7&nbsp;±&nbsp;3.4 | **77.9&nbsp;±&nbsp;0.8** | **65.9&nbsp;±&nbsp;0.6** | 87.0 |
| Mixed sizes, Optuna-tuned | **100.0&nbsp;±&nbsp;0.0** | **94.9&nbsp;±&nbsp;2.2** | 88.3&nbsp;±&nbsp;5.6 | 85.1&nbsp;±&nbsp;7.5 | 71.2&nbsp;±&nbsp;5.2 | 60.1&nbsp;±&nbsp;5.0 | 83.3 |
| Mixed sizes, PLR-inspired | **100.0&nbsp;±&nbsp;0.0** | 90.8&nbsp;±&nbsp;11.1 | 90.1&nbsp;±&nbsp;14.1 | 84.9&nbsp;±&nbsp;16.6 | 70.7&nbsp;±&nbsp;11.7 | 56.8&nbsp;±&nbsp;13.9 | 82.2 |

Only these four setups were trained for 500,000 steps.

</details>

<sub>Charts and tables are redrawn from the report using `results/evaluations/evaluation_results.csv`. Averages use unrounded values, so two of them differ from the report by 0.1. The [report](Toby_Bridger_COMP1818_Report.pdf) has the full method and discussion.</sub>

## Disclaimer

Some of the results tables submitted in the report were modified from the outputs of the plotting scripts to improve formatting, clarity and readability, as well as to improve overall quality of results by calculating the mean performance across test sizes for each model for the 250k generalisation table. However, the values themselves remain consistent with the output of the evaluation and plotting scripts.

## Project layout

| Path | Contents |
| :-- | :-- |
| `src/cli.py` | Menu for running everything below |
| `src/environments` | Custom MiniGrid environments |
| `src/training` | PPO training and Optuna tuning |
| `src/evaluation` | Trained-model and random-baseline evaluation |
| `src/plotting` | Plots and result tables |
| `saved models` | Trained models |
| `results` | Evaluation results, training metadata and Optuna output |
| `images` | Charts and tables shown in this README |
| `Toby_Bridger_COMP1818_Report.pdf` | The submitted report |

The repository already contains all trained models and evaluation results. Training experiments do not need to be rerun to reproduce the reported figures and tables.

TensorBoard logs and generated plots and tables are local outputs and are excluded from Git.

## Setup

Use Python 3.13 and run commands from this project folder (`comp1818-minigrid`). These commands are for Windows PowerShell.

```powershell
git clone https://github.com/tbridger11/uni-projects.git
cd uni-projects\comp1818-minigrid
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run every script as a module, as shown below, rather than running individual `.py` files directly. This ensures package imports and relative paths resolve correctly across different IDEs and environments.

## Menu

The easiest way to run anything is the menu. Pick a number, with no need to edit the scripts:

```powershell
python -m src.cli
```

Or go straight to what you want:

| Command | What it does |
| :-- | :-- |
| `python -m src.cli list` | Lists all 11 model setups |
| `python -m src.cli train mixed-250k` | Trains one setup |
| `python -m src.cli evaluate mixed-250k` | Evaluates one setup |
| `python -m src.cli random` | Evaluates the random agents |
| `python -m src.cli tune` | Retunes the mixed agent with Optuna |
| `python -m src.cli plot` | Makes the plots and tables |

It asks before overwriting saved models or tuning results, or adding duplicate results. Add `--yes` to skip those questions.

The sections below explain how to run the original scripts directly, which still works.

## Training

Run the training scripts you need:

| Command | What it trains |
| :-- | :-- |
| `python -m src.training.ppo_baseline` | Fixed-size baselines at 5x5, 10x10, 15x15 and 20x20 |
| `python -m src.training.ppo_15x15_optuna` | Optuna-tuned fixed 15x15 PPO |
| `python -m src.training.ppo_mixed` | Mixed-size PPO |
| `python -m src.training.ppo_mixed_optuna` | Optuna-tuned mixed-size PPO |
| `python -m src.training.ppo_plr` | PLR-inspired PPO |

All of them are configured for the final 250k runs (`TIMESTEPS = 250_000`) with training seeds 42, 123 and 999. They save models under `saved models` and metadata under `results/training`. Model names update their timestep suffix from `TIMESTEPS` automatically.

### Reproducing the other saved models

Commented options in the scripts cover the other saved model groups:

- **500k comparison models:** use the commented 500k options. In `ppo_baseline.py`, also switch `TRAIN_SIZES` to `[15]` to reproduce the 500k fixed 15x15 models.
- **50k PLR validation models:** use the commented 50k configuration in `ppo_plr.py` (seeds 42 and 123).

Two test models under `saved models/test` are not covered by these settings. That folder is excluded from Git.

### Retuning

```powershell
python -m src.training.tune_mixed_ppo
```

This retunes mixed PPO. The 15x15 Optuna model uses the same tuned PPO parameters as the mixed Optuna trainer, so if tuning is rerun, update those values in both trainers and the PLR trainer.

## Evaluation

Evaluation uses training seeds 42, 123 and 999, test sizes 5, 10, 15, 20, 30 and 40, and 250 fixed evaluation seeds (1000-1249) per size.

```powershell
python -m src.evaluation.evaluate_ppo
```

`evaluate_ppo.py` evaluates one model group per run. In that file, enable the configuration matching the trained model and disable the active one. The active preset evaluates the 250k fixed-size Optuna model. Other presets, including PLR, are available in the file.

Run the random baselines if needed:

```powershell
python -m src.evaluation.evaluate_random
python -m src.evaluation.evaluate_random_nav_only
```

> [!IMPORTANT]
> Results are added to the end of `results/evaluations/evaluation_results.csv`. Move or remove that file before a clean rerun to avoid duplicate rows.

## Plots and tables

Generate plots and tables from the evaluation CSV:

```powershell
python -m src.plotting.plot_results
```

Outputs are saved under `plots_all_models` and `tables_all_models`.

- The 250k plots include PLR and the 15x15 Optuna model.
- The 500k comparison chart is for previous 500k runs and includes the fixed-size PPO, Optuna-tuned fixed 15x15 PPO, mixed Optuna PPO and PLR-inspired PPO.
- Each model needs evaluation results for all six test sizes.

## TensorBoard

```powershell
tensorboard --logdir logs/tensorboard
```

Open http://localhost:6006 to view training logs. Logs are created when you run a training script.

## Acknowledgements

This project builds upon several open-source reinforcement learning projects:

- [MiniGrid](https://github.com/Farama-Foundation/Minigrid)
- [Gymnasium](https://github.com/Farama-Foundation/Gymnasium)
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)
- [Optuna](https://github.com/optuna/optuna)

The project uses these frameworks under their respective licences. Custom environments, training pipelines, evaluation procedures and experiments were developed as part of COMP1818 coursework.

## AI assistance

AI tools assisted with drafting and editing this README to ensure there would be no issues with running this locally. AI tools were also used after marking, to tidy this README and add the menu.
