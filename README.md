# FedEdge Codebase

This repository contains the code corresponding to `main.tex`, whose paper title is **FedEdge: Communication and Data Efficient Federated Learning for Edge Computing**. The implementation studies federated learning with physical-layer transmission latency and user-to-user edge relaying. It includes standard baselines and FedEdge variants for both communication-efficient and data-efficient/personalized federated learning on MNIST, Omniglot, and a traffic-prediction surrogate dataset.

## Completeness Assessment

The original code was not fully self-contained for paper reproduction. The main training logic, algorithms, model definitions, plotting utilities, saved example results, and paper figures were present, but the MNIST federated JSON data required by `read_data("Mnist")` was missing. The manuscript also mentioned traffic prediction and Omniglot without providing corresponding data loaders or commands. Without these components, the paper's experiments could not be launched from a clean checkout. The README also referred to an older `Fed_Fog` project, used remote image links, and did not document how `main.tex` maps to the code.

The current version improves the repository by adding automatic MNIST and Omniglot federated-split generation, a deterministic traffic-prediction surrogate, data-directory notes, reproducibility scripts, and this detailed README. The code now has the essential components needed to run the experiments described in the paper, assuming Python dependencies and network access for the first MNIST/Omniglot downloads are available.

## Paper-to-Code Mapping

`main.tex` describes two FedEdge settings. The communication-efficient setting compares standard FedAvg with a FedEdge/Fog variant that lets selected users transmit either directly to the server or through D2D relaying, then accounts for round latency before aggregation. This is implemented by `FLAlgorithms/servers/serveravg.py`, `FLAlgorithms/servers/serveravg_fog.py`, `FLAlgorithms/users/useravg.py`, `FLAlgorithms/users/useravg_fog.py`, and `utils/phy_utils.py`.

The data-efficient/personalized setting compares Per-FedAvg, pFedMe, and a FedEdge/Fog personalized variant that passes locally adapted models across selected neighboring users before query-step training and aggregation. This is implemented by `FLAlgorithms/servers/serverperavg.py`, `FLAlgorithms/servers/serverperavg_fog.py`, `FLAlgorithms/servers/serverpFedMe.py`, `FLAlgorithms/users/userperavg.py`, `FLAlgorithms/users/userperavg_fog.py`, and `FLAlgorithms/users/userpFedMe.py`.

The numerical results in `main.tex` use MNIST with 20 users, where each user owns samples from two labels. The implementation now creates this non-IID split automatically in `utils/model_utils.py` when `--dataset Mnist` is used and no JSON split exists. The same file also provides `--dataset Omniglot` for few-shot character recognition, `--dataset METRLA` for real traffic-state prediction, and `--dataset TrafficSynthetic` for a small synthetic traffic smoke-test benchmark.

## Repository Structure

```text
FedEdge-main/
  main.py                         Main training entry point.
  main_plot.py                    Plotting entry point for saved HDF5 results.
  run.sh                          Original SLURM example script.
  requirements.txt                Python package requirements.
  data/README.md                  Explains generated federated datasets.
  scripts/smoke_test.sh           Short CPU test run for installation checks.
  scripts/reproduce_mnist.sh      Commands for the main MNIST paper runs.
  scripts/reproduce_extra_datasets.sh Commands for Omniglot, METR-LA, and synthetic traffic runs.
  FLAlgorithms/
    optimizers/fedoptimizer.py    Custom optimizers for pFedMe and Per-FedAvg.
    servers/serverbase.py         Shared server aggregation/evaluation logic.
    servers/serveravg.py          FedAvg baseline server.
    servers/serveravg_fog.py      Communication-efficient FedEdge server.
    servers/serverperavg.py       Per-FedAvg baseline server.
    servers/serverperavg_fog.py   Data-efficient personalized FedEdge server.
    servers/serverpFedMe.py       pFedMe baseline server.
    trainmodel/models.py          MNIST/CIFAR model definitions.
    users/userbase.py             Shared client logic and local dataloaders.
    users/useravg.py              FedAvg client.
    users/useravg_fog.py          FedEdge/Fog FedAvg client.
    users/userperavg.py           Per-FedAvg client.
    users/userperavg_fog.py       FedEdge/Fog personalized client.
    users/userpFedMe.py           pFedMe client.
  utils/
    model_utils.py                Data loading and automatic MNIST/Omniglot/METR-LA/TrafficSynthetic split generation.
    phy_utils.py                  Uplink and D2D latency calculations.
    plot_utils.py                 HDF5 readers and paper-figure plotting helpers.
  results/                        Example HDF5 result files.
  images/                         Example generated plots.
  models/                         Example saved server checkpoint.
```

## Algorithms Implemented

The `--algorithm` argument in `main.py` supports five options:

```text
FedAvg       Standard federated averaging baseline.
FedAvg_Fog   FedEdge communication-efficient variant with D2D/uplink latency.
PerAvg       Per-FedAvg personalized FL baseline.
PerAvg_Fog   FedEdge data-efficient/personalized variant.
pFedMe       Personalized FL baseline using Moreau-envelope local updates.
```

In the code, the suffix `_Fog` corresponds to the FedEdge mechanisms described in the manuscript. The paper text uses the FedEdge name, while some inherited source files still use `Fog` in class and filename names.

## Environment Setup

Use Python 3.8 or newer. A virtual environment is recommended.

```bash
cd FedEdge-main/FedEdge-main
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

If you use a CUDA GPU, install a PyTorch build compatible with your CUDA version before or after `requirements.txt` according to the official PyTorch instructions. CPU execution is supported by passing `--gpu -1`.

## Data

For MNIST, no manual dataset preparation is required. On the first run, `utils/model_utils.py` downloads raw MNIST through `torchvision`, combines train and test images, and creates a 20-user non-IID split under:

```text
data/Mnist/data/train/all_data_0.json
data/Mnist/data/test/all_data_0.json
```

Each user receives two labels in a cyclic assignment. The split is deterministic with the default seed in `generate_mnist_data()`. If you delete `data/Mnist/data/`, the next MNIST run regenerates the split.

Omniglot is also generated automatically. On the first run with `--dataset Omniglot`, the code downloads `torchvision.datasets.Omniglot`, resizes each character image to 28 by 28, maps each user to a small set of character classes, and relabels the local classes into the ten-class output space used by the existing models. The generated files are:

```text
data/Omniglot/data/train/all_data_0.json
data/Omniglot/data/test/all_data_0.json
```

Real traffic prediction is supported through METR-LA. Place the raw METR-LA speed matrix under `data/METRLA/raw/` using one of the following filenames: `metr-la.h5`, `METR-LA.h5`, `metr-la.csv`, `METR-LA.csv`, `metr-la.npy`, `METR-LA.npy`, `metr-la.npz`, `METR-LA.npz`, `metr-la.pkl`, or `METR-LA.pkl`. On the first run with `--dataset METRLA`, the loader treats sensors as federated clients, uses past 12 five-minute speed readings plus time-of-day/week features, pads the feature vector to 60 dimensions, and discretizes future speed at a 15-minute horizon into ten traffic-state classes. This keeps the experiment compatible with the existing classification-oriented FedAvg, Per-FedAvg, pFedMe, and FedEdge code. The generated files are:

```text
data/METRLA/data/train/all_data_0.json
data/METRLA/data/test/all_data_0.json
```

The older synthetic traffic generator remains available as `--dataset TrafficSynthetic` for smoke tests when no real traffic data are available. It creates 20 heterogeneous clients with 60-dimensional traffic-like time-window features and ten discretized next-load classes under `data/TrafficSynthetic/data/`.

CIFAR-10 can also be selected with `--dataset Cifar10`; the code downloads CIFAR-10 and creates a synthetic federated split inside `utils/model_utils.py`. The manuscript's displayed figures are still MNIST-based, so Omniglot and METR-LA should be treated as newly completed experiment paths unless the manuscript is updated with their results.

## Quick Smoke Test

Run a short CPU smoke test before starting long experiments:

```bash
cd FedEdge-main/FedEdge-main
./scripts/smoke_test.sh
```

This executes `FedAvg_Fog` for two global rounds on MNIST. It verifies imports, dataset generation, server/client construction, latency calculation, result writing, and model checkpoint writing.

## Reproducing the MNIST Experiments

The helper script runs the main paper algorithms using the same core settings shown in the original `run.sh`: MNIST, logistic model, 5 sampled users per round, batch size 20, learning rate 0.005, and 800 global rounds.

```bash
cd FedEdge-main/FedEdge-main
./scripts/reproduce_mnist.sh
```

The script launches:

```bash
python3 main.py --dataset Mnist --model mclr --batch_size 20 --learning_rate 0.005 --beta 1.0 --lamda 15 --num_global_iters 800 --local_epochs 1 --algorithm FedAvg --numusers 5 --times 2 --gpu 0
python3 main.py --dataset Mnist --model mclr --batch_size 20 --learning_rate 0.005 --beta 1.0 --lamda 15 --num_global_iters 800 --local_epochs 1 --algorithm FedAvg_Fog --numusers 5 --times 2 --gpu 0
python3 main.py --dataset Mnist --model mclr --batch_size 20 --learning_rate 0.005 --beta 0.001 --lamda 15 --num_global_iters 800 --local_epochs 1 --algorithm PerAvg --numusers 5 --times 2 --gpu 0
python3 main.py --dataset Mnist --model mclr --batch_size 20 --learning_rate 0.005 --beta 0.001 --lamda 15 --num_global_iters 800 --local_epochs 1 --algorithm PerAvg_Fog --numusers 5 --times 2 --gpu 0
python3 main.py --dataset Mnist --model mclr --batch_size 20 --learning_rate 0.005 --beta 1.0 --lamda 15 --num_global_iters 800 --local_epochs 1 --algorithm pFedMe --numusers 5 --times 2 --K 5 --personal_learning_rate 0.1 --gpu 0
```

For CPU-only reproduction, replace `--gpu 0` with `--gpu -1`. For faster debugging, reduce `--num_global_iters` and `--times`.

## Running Omniglot and METR-LA

The extra-dataset helper script launches FedAvg, FedAvg_Fog, PerAvg, and PerAvg_Fog for Omniglot and METR-LA, plus one synthetic traffic smoke run:

```bash
cd FedEdge-main/FedEdge-main
./scripts/reproduce_extra_datasets.sh
```

Equivalent individual commands are:

```bash
python3 main.py --dataset Omniglot --model cnn --batch_size 20 --learning_rate 0.005 --beta 1.0 --lamda 15 --num_global_iters 400 --local_epochs 1 --algorithm FedAvg_Fog --numusers 5 --times 2 --gpu 0
python3 main.py --dataset METRLA --model dnn --batch_size 20 --learning_rate 0.005 --beta 1.0 --lamda 15 --num_global_iters 400 --local_epochs 1 --algorithm FedAvg_Fog --numusers 5 --times 2 --gpu 0
python3 main.py --dataset TrafficSynthetic --model dnn --batch_size 20 --learning_rate 0.005 --beta 1.0 --lamda 15 --num_global_iters 100 --local_epochs 1 --algorithm FedAvg_Fog --numusers 5 --times 1 --gpu 0
```

Use `--gpu -1` for CPU-only runs. Omniglot requires network access on its first run. METR-LA requires a raw file in `data/METRLA/raw/`. TrafficSynthetic does not require any external download.

## Important Arguments

```text
--dataset                  Dataset name: Mnist, Omniglot, METRLA, TrafficSynthetic, Cifar10, or Synthetic.
--model                    Model architecture: mclr, cnn, or dnn.
--algorithm                FedAvg, FedAvg_Fog, PerAvg, PerAvg_Fog, or pFedMe.
--num_global_iters         Number of global communication rounds.
--local_epochs             Number of local training epochs/steps per round.
--numusers                 Number of users sampled in each global round.
--learning_rate            Local learning rate.
--beta                     Per-FedAvg outer learning rate or pFedMe averaging parameter.
--lamda                    pFedMe regularization parameter.
--K                        Number of pFedMe personalized inner steps.
--personal_learning_rate   pFedMe personalized learning rate.
--times                    Number of repeated runs; averaged after training.
--gpu                      GPU index; use -1 for CPU.
```

## Outputs

Training writes HDF5 files to `results/`. Each file stores:

```text
rs_glob_acc       Global test accuracy per round.
rs_train_acc      Training accuracy per round.
rs_train_loss     Training loss per round.
global_latency    Accumulated physical-layer latency per round.
```

Model checkpoints are saved under `models/<Dataset>/server.pt`.

## Plotting Results

`main_plot.py` is a command-line tool that reads averaged HDF5 files from `results/` (produced automatically by `average_data()` at the end of each `main.py` run) and generates training-loss, test-accuracy, and total-latency comparison figures.

```bash
# MNIST: all four algorithms with latency plot
python3 main_plot.py --dataset Mnist --numusers 5 --num_glob_iters 800 \
    --algorithms FedAvg FedAvg_Fog PerAvg PerAvg_Fog --plot_latency

# METR-LA: four algorithms with latency plot
python3 main_plot.py --dataset METRLA --numusers 5 --num_glob_iters 400 \
    --algorithms FedAvg FedAvg_Fog PerAvg PerAvg_Fog --plot_latency

# Omniglot
python3 main_plot.py --dataset Omniglot --numusers 5 --num_glob_iters 400 \
    --algorithms FedAvg FedAvg_Fog PerAvg PerAvg_Fog

# TrafficSynthetic (smoke test)
python3 main_plot.py --dataset TrafficSynthetic --numusers 5 --num_glob_iters 100 \
    --algorithms FedAvg_Fog
```

The `--learning_rate`, `--beta`, `--lamda`, `--batch_size`, `--loc_ep`, `--K`, and `--personal_learning_rate` arguments must match the values used during training so the script can locate the correct HDF5 files. The `--algorithms` list accepts any subset. If a result file is missing, the script prints a warning and skips that curve. Figures are saved as `<DATASET>_<dataset>_<numusers>u_{train_loss,test_acc,latency}.png`.

Existing example plots and HDF5 outputs are included for reference, but new runs may differ slightly because user sampling is random unless all seeds and runtime libraries are fixed.

## Physical-Layer Model

The latency model is in `utils/phy_utils.py`. `uplink_latency()` computes direct user-to-base-station latency, and `D2D_latency()` computes user-to-user latency. `serveravg.py` accumulates uplink latency for FedAvg, while `serveravg_fog.py` chooses the smaller of D2D and uplink latency for neighboring selected users and only aggregates when the round latency is below `Server.latency_threshold` in `FLAlgorithms/servers/serverbase.py`.

The default physical constants are:

```text
Bandwidth = 1e6 Hz
Noise = 1e-13 mW
PowerTran = 0.1 W
Path-loss exponent = 2 through dist^-2
```

These values are simple simulation defaults and can be changed in `utils/phy_utils.py` if the paper's wireless setting is revised.

## Known Limitations

This repository now contains runnable code paths for MNIST, Omniglot, METR-LA, and TrafficSynthetic, but it is still a research prototype. The Omniglot path is based on the public `torchvision` dataset and a documented few-shot client split. The METR-LA path uses real traffic speeds, but the current adapter formulates traffic prediction as ten-class traffic-state classification rather than continuous-speed regression; if the manuscript claims standard forecasting metrics, extend the client/server evaluation to MAE, RMSE, and MAPE. TrafficSynthetic is only a smoke-test surrogate and should not be reported as a real-world traffic benchmark. The provided plotting script contains older hard-coded experiment blocks; verify filenames in `results/` before using it for new figures. Several class and file names still use `Fog` because the code appears to have been adapted from an earlier FedFog implementation.

## Verification Performed

The Python source files were checked with:

```bash
python3 -m py_compile main.py main_plot.py FLAlgorithms/optimizers/fedoptimizer.py FLAlgorithms/servers/*.py FLAlgorithms/trainmodel/models.py FLAlgorithms/users/*.py utils/*.py
```

This validates Python syntax. A full smoke run additionally requires installing dependencies and, on first use, downloading MNIST.