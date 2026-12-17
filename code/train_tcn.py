import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

from tcn import TCN, prepend_circular_context


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = ROOT_DIR / "vanCriekinge" / "MovementData_AbleBodied.xlsx"
DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parent / "models" / "vancriekinge_ablebodied_angles_grf_tcn_three_split.tar"
INPUT_COLUMNS = ["AnkleAngles", "KneeAngles", "HipAngles", "GroundReactionForce_z"]
TARGET_COLUMNS = ["AnkleMoment", "KneeMoment", "HipMoment"]

CHANNELS = [35, 35, 35]
KERNEL_SIZE = 3
DROPOUT = 0.15
EPOCHS = 200
EARLY_STOPPING_PATIENCE = 20
EARLY_STOPPING_MIN_DELTA = 5e-5
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
TRAIN_FRACTION = 0.7
VALIDATION_FRACTION = 0.15
TEST_FRACTION = 0.15
SEED = 42


def split_subjects(subject_count):
	if subject_count < 3:
		raise ValueError("Training requires at least three subjects for train/validation/test splits.")

	order = torch.randperm(subject_count).tolist()
	validation_count = max(1, round(subject_count * VALIDATION_FRACTION))
	test_count = max(1, round(subject_count * TEST_FRACTION))
	training_count = subject_count - validation_count - test_count
	if training_count < 1:
		raise ValueError("Not enough subjects for the selected split fractions.")

	training_indices = order[:training_count]
	validation_indices = order[training_count:training_count + validation_count]
	test_indices = order[training_count + validation_count:]
	return training_indices, validation_indices, test_indices


def load_data(path):
	"""Load one time series per worksheet, skipping sheets without selected columns."""
	required_columns = INPUT_COLUMNS + TARGET_COLUMNS
	series = []

	for sheet_name, frame in pd.read_excel(path, sheet_name=None).items():
		if not all(column in frame.columns for column in required_columns):
			continue

		values = frame[required_columns].to_numpy(dtype=np.float32)
		if not np.isfinite(values).all():
			raise ValueError(f"Sheet '{sheet_name}' contains missing or non-numeric data.")
		series.append((sheet_name, values))

	if not series:
		raise ValueError("No worksheet contains all selected input and target columns.")

	lengths = {len(values) for _, values in series}
	if len(lengths) != 1:
		raise ValueError("All selected worksheets must have the same number of rows.")
	print(f"Loaded {len(series)} worksheets with {lengths.pop()} rows each.")
	return series


def _predict_valid_region(model, inputs, targets, history, circular_context):
	model_inputs = (
		prepend_circular_context(inputs, history)
		if circular_context else inputs
	)
	predictions = model(model_inputs)[:, :, history:]
	loss_targets = targets if circular_context else targets[:, :, history:]
	return predictions, loss_targets


def main():
	parser = argparse.ArgumentParser(description="Train a TCN on an Excel workbook.")
	parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
	parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
	context_options = parser.add_mutually_exclusive_group()
	context_options.add_argument(
		"--circular-context",
		dest="circular_context",
		action="store_true",
		help="Prepend each sequence's final TCN-history samples (the default)."
	)
	context_options.add_argument(
		"--no-circular-context",
		dest="circular_context",
		action="store_false",
		help="Do not prepend samples; exclude the initial TCN history from the loss."
	)
	parser.set_defaults(circular_context=True)
	args = parser.parse_args()

	torch.manual_seed(SEED)

	series = load_data(args.data_path)
	print(f"Loaded {len(series)} subjects; inputs: {INPUT_COLUMNS}; targets: {TARGET_COLUMNS}")

	training_indices, validation_indices, test_indices = split_subjects(len(series))
	training_subjects = [series[index][0] for index in training_indices]
	validation_subjects = [series[index][0] for index in validation_indices]
	test_subjects = [series[index][0] for index in test_indices]
	print(
		f"Split subjects: {len(training_subjects)} train, "
		f"{len(validation_subjects)} validation, {len(test_subjects)} test."
	)

	values = torch.tensor(np.stack([values for _, values in series]))
	input_count = len(INPUT_COLUMNS)
	inputs = values[:, :, :input_count].transpose(1, 2)
	targets = values[:, :, input_count:].transpose(1, 2)

	training_inputs = inputs[training_indices]
	training_targets = targets[training_indices]
	validation_inputs = inputs[validation_indices]
	validation_targets = targets[validation_indices]

	center = training_inputs.mean().item()
	scale = training_inputs.std(unbiased=False).item()
	scale = scale if scale > 1e-8 else 1.

	effective_history = 2 * (KERNEL_SIZE - 1) * (2 ** len(CHANNELS) - 1)
	minimum_length = effective_history if args.circular_context else effective_history + 1
	if inputs.shape[2] < minimum_length:
		required_length = (
			f"at least {effective_history} samples for circular context"
			if args.circular_context
			else f"more than {effective_history} samples to train without circular context"
		)
		raise ValueError(
			f"Each time series must contain {required_length}."
		)

	model = TCN(
		input_size=input_count,
		output_size=len(TARGET_COLUMNS),
		num_channels=CHANNELS,
		ksize=KERNEL_SIZE,
		dropout=DROPOUT,
		eff_hist=effective_history,
		center=center,
		scale=scale
	)
	optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
	training_loader = DataLoader(
		TensorDataset(training_inputs, training_targets),
		batch_size=BATCH_SIZE,
		shuffle=True
	)

	best_loss = float("inf")
	stopping_best_loss = float("inf")
	epochs_without_improvement = 0
	best_state = None
	validation_losses = []
	interactive_plot = plt.get_backend().lower() not in (
		"agg", "cairo", "pdf", "pgf", "ps", "svg", "template"
	)
	if interactive_plot:
		plt.ion()
	figure, axis = plt.subplots()
	line, = axis.plot([], [], marker="o")
	axis.set_xlabel("Epoch")
	axis.set_ylabel("Validation MSE")
	axis.set_title("Validation MSE during training")

	for epoch in range(EPOCHS):
		model.train()
		for batch_inputs, batch_targets in training_loader:
			optimizer.zero_grad()
			predictions, loss_targets = _predict_valid_region(
				model,
				batch_inputs,
				batch_targets,
				effective_history,
				args.circular_context
			)
			loss = torch.nn.functional.mse_loss(
				predictions,
				loss_targets
			)
			loss.backward()
			optimizer.step()

		model.eval()
		with torch.no_grad():
			predictions, loss_targets = _predict_valid_region(
				model,
				validation_inputs,
				validation_targets,
				effective_history,
				args.circular_context
			)
			validation_loss = torch.nn.functional.mse_loss(
				predictions,
				loss_targets
			).item()

		validation_losses.append(validation_loss)
		print(f"Epoch {epoch + 1}/{EPOCHS}: validation MSE = {validation_loss:.6f}")
		line.set_data(range(1, epoch + 2), validation_losses)
		axis.relim()
		axis.autoscale_view()
		axis.set_ylim(bottom=0)
		if interactive_plot:
			figure.canvas.draw_idle()
			plt.pause(0.001)

		if validation_loss < best_loss:
			best_loss = validation_loss
			best_state = copy.deepcopy(model.state_dict())

		if validation_loss < stopping_best_loss - EARLY_STOPPING_MIN_DELTA:
			stopping_best_loss = validation_loss
			epochs_without_improvement = 0
		else:
			epochs_without_improvement += 1
			if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
				print(
					f"Early stopping after {epoch + 1} epochs: validation MSE "
					f"has not improved by {EARLY_STOPPING_MIN_DELTA} for "
					f"{EARLY_STOPPING_PATIENCE} epochs."
				)
				break

	model.load_state_dict(best_state)
	args.output.parent.mkdir(parents=True, exist_ok=True)
	validation_plot_path = args.output.with_name(args.output.stem + "_validation_mse.png")
	figure.savefig(validation_plot_path, dpi=300)
	print(f"Saved validation MSE plot to {validation_plot_path}")
	torch.save({
		"input_size": input_count,
		"output_size": len(TARGET_COLUMNS),
		"num_channels": CHANNELS,
		"ksize": KERNEL_SIZE,
		"dropout": DROPOUT,
		"eff_hist": effective_history,
		"circular_context": args.circular_context,
		"center": center,
		"scale": scale,
		"training_subjects": training_subjects,
		"validation_subjects": validation_subjects,
		"test_subjects": test_subjects,
		"training_fraction": TRAIN_FRACTION,
		"validation_fraction": VALIDATION_FRACTION,
		"test_fraction": TEST_FRACTION,
		"seed": SEED,
		"state_dict": model.state_dict()
	}, args.output)
	print(f"Saved model to {args.output}")
	if interactive_plot:
		plt.ioff()
		plt.show()
	else:
		plt.close(figure)


if __name__ == "__main__":
	main()
