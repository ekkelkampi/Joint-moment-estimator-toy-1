This package includes Python code to implement the temporal convolutional network (TCN) used in "Task-Agnostic Exoskeleton Control via Biological Joint Moment Estimation" by Dean D. Molinaro, Keaton L. Scherpereel, Ethan B. Schonhaut, Georgios Evangelopoulos, Max K. Shepherd, and Aaron J. Young.
Prepared by Dean D. Molinaro (contact: molinarodean@gmail.com)
Last Modified: 3/5/2024

///// Package Contents /////
config_utils.py: a script used for loading config files

dataloader.py: an implementation of a dataset class that dynamically loads trials from our available dataset

example.py: an example script, which loads trials available from our dataset and runs them through the pretrained TCN. This file supports a few additional command line arguments:
--config_path: specify a different config for loading data/pretrained models.
--device: specify a different device aside from the CPU (default) for deploying the model.

train_tcn.py: a basic standalone script for training a TCN on the able-bodied Van Criekinge workbook. It uses ankle, knee, hip, and pelvis angles plus vertical ground reaction force (`GRF_vert`) as inputs, and ankle, knee, and hip moments as targets. Subjects are split into 70% training, 15% validation, and 15% test sets. Only training subjects update model weights; validation subjects select the best checkpoint; test subjects are recorded but not evaluated during training. Training stops early if validation MSE fails to improve by at least `EARLY_STOPPING_MIN_DELTA` for `EARLY_STOPPING_PATIENCE` epochs (defaults: 1e-4 and 20). A live plot shows validation MSE after each epoch, and the curve is saved next to the checkpoint. Run it from the code directory with `python train_tcn.py`. It saves a new checkpoint named `models/vancriekinge_ablebodied_angles_grf_tcn_three_split.tar`, preserving the angles-only model. Edit INPUT_COLUMNS, TARGET_COLUMNS, and the training constants at the top of the script to use different signals or settings. The script expects equal-length, complete time series in Excel sheets.

The workbook path and output checkpoint can be changed with `--data-path` and `--output`. The project setup installs openpyxl for Excel input. To evaluate a new checkpoint with example.py, use a config whose input and target columns match the training selections.

Training prepends each time series' final TCN-history input samples as circular context by default, so the loss covers the full cycle, including its start. Use `--no-circular-context` to disable this and exclude the initial TCN history from the loss; `--circular-context` explicitly enables it. The checkpoint records this choice and `example.py` applies the matching preprocessing during evaluation; older checkpoints without that metadata retain their original inference behavior. Circular context assumes each worksheet is a cyclic sequence whose end directly precedes its start.

After retraining, run `python example.py --vancriekinge` to evaluate only the held-out test subjects using the angles-plus-GRF model. The checkpoint stores the subject names for all three splits. The older checkpoints do not have the new GRF input and are not overwritten. Optionally use `--model_path` or `--data_path` to select different files. Add `--plot` to save a 0–100% gait-cycle overview, a separate figure for every test subject with ankle/knee/hip estimates and an overlaid signed error plot for all joints across the full sequence, and an RMSE bar chart with per-subject and pooled overall RMSEs. Individual curves are translucent and across-subject means are bold in the overview. Files are saved to the `figures` folder by default; use `--figure_dir` to choose another folder. Evaluate the test set only after model selection is complete.

tcn.py: the implementation of the TCN class

./configs/default_config.py: the default config for deploying the TCN trained with all sensor inputs

./configs/sensor_selection: a collection of configs for deploying the TCN with varying sets of input sensors

./data: a sample of data from our available dataset

./models: a set of pretrained TCNs used in this study with varying model inputs

///// Required Python Modules /////
This package was prepared using Python 3.7.1. The Python modules and corresponding versions used during the preparation of this package are provided below.

pandas: 1.3.5
torch: 1.6.0
matplotlib: 3.5.3
