import argparse
from pathlib import Path
from typing import List
import numpy as np
import torch
import pandas as pd
from config_utils import load_config
from tcn import TCN, prepend_circular_context
from dataloader import TcnDataset
import matplotlib.pyplot as plt

CODE_DIR = Path(__file__).resolve().parent
ROOT_DIR = CODE_DIR.parent
VANCRIEKINGE_DATA_PATH = ROOT_DIR / "vanCriekinge" / "MovementData_AbleBodied.xlsx"
VANCRIEKINGE_MODEL_PATH = CODE_DIR / "models" / "vancriekinge_ablebodied_angles_grf_tcn_three_split.tar"
VANCRIEKINGE_INPUT_NAMES = ["AnkleAngles", "KneeAngles", "HipAngles", "GroundReactionForce_z"]
VANCRIEKINGE_LABEL_NAMES = ["AnkleMoment", "KneeMoment", "HipMoment"]

# parse CLI arguments
parser = argparse.ArgumentParser()
parser.add_argument("--config_path", type = str, default = "configs.default_config", help = "File path to config file for loading and testing pretrained TCN model.")
parser.add_argument("--device", type = str, default = "cpu", help = "Device to host model and data.")
parser.add_argument("--vancriekinge", action = "store_true", help = "Run the trained Van Criekinge model on its able-bodied workbook.")
parser.add_argument("--model_path", type = str, default = None, help = "Optional model checkpoint override.")
parser.add_argument("--data_path", type = str, default = None, help = "Optional Van Criekinge workbook path override.")
parser.add_argument("--plot", action = "store_true", help = "Save overview and individual test-subject plots.")
parser.add_argument("--figure_dir", type = Path, default = ROOT_DIR / "figures", help = "Folder for saved plots.")
args = parser.parse_args()

# load config
config = load_config(args.config_path)


def load_model(device: torch.device, model_path: str = None):
	'''Creates TCN and loads pretrained weights.'''
	model_path = model_path or config.model_path
	model_info = torch.load(model_path, map_location = device)
	state_dict = model_info["state_dict"]
	del model_info["state_dict"]
	checkpoint_metadata = {}
	for key in (
		"training_subjects", "validation_subjects", "test_subjects",
		"training_fraction", "validation_fraction", "test_fraction", "seed",
		"circular_context"
	):
		if key in model_info:
			checkpoint_metadata[key] = model_info.pop(key)
	tcn = TCN(**model_info).to(device)
	tcn.load_state_dict(state_dict)
	return tcn, checkpoint_metadata


def get_test_subjects(workbook_sheets: List[str], checkpoint_metadata):
	'''Return the saved test subjects and reject incomplete or overlapping splits.'''
	split_keys = ("training_subjects", "validation_subjects", "test_subjects")
	if any(key not in checkpoint_metadata for key in split_keys):
		raise ValueError(
			"This checkpoint has no recorded train/validation/test split. Retrain it with train_tcn.py "
			"before evaluating test performance."
		)

	training_list = checkpoint_metadata["training_subjects"]
	validation_list = checkpoint_metadata["validation_subjects"]
	test_list = checkpoint_metadata["test_subjects"]
	if any(len(values) != len(set(values)) for values in (training_list, validation_list, test_list)):
		raise ValueError("Checkpoint subject splits contain duplicate subjects.")

	training_subjects = set(training_list)
	validation_subjects = set(validation_list)
	test_subjects = set(test_list)
	if (training_subjects & validation_subjects
			or training_subjects & test_subjects
			or validation_subjects & test_subjects):
		raise ValueError("Checkpoint train, validation, and test subjects must be disjoint.")

	missing_subjects = test_subjects - set(workbook_sheets)
	if missing_subjects:
		raise ValueError(
			"Some test subjects saved in the checkpoint are missing from the workbook: "
			+ ", ".join(sorted(missing_subjects))
		)
	if not test_subjects:
		raise ValueError("The checkpoint does not identify any test subjects.")
	return test_list


def load_vancriekinge_data(data_path: str, device: torch.device, subject_names: List[str]):
	'''Loads only the requested subject worksheets.'''
	columns = VANCRIEKINGE_INPUT_NAMES + VANCRIEKINGE_LABEL_NAMES
	series = []
	for sheet_name in subject_names:
		frame = pd.read_excel(data_path, sheet_name = sheet_name)
		if not all(column in frame.columns for column in columns):
			raise ValueError(f"Sheet '{sheet_name}' is missing required angle or moment columns.")

		values = torch.tensor(frame[columns].values, dtype = torch.float32, device = device)
		if not torch.isfinite(values).all():
			raise ValueError(f"Sheet '{sheet_name}' contains missing or non-numeric data.")
		series.append((sheet_name, values))

	if not series:
		raise ValueError("No worksheet contains all selected angle and moment columns.")

	sequence_lengths = [len(values) for _, values in series]
	if len(set(sequence_lengths)) != 1:
		raise ValueError("All selected worksheets must have the same number of rows.")

	input_count = len(VANCRIEKINGE_INPUT_NAMES)
	input_data = torch.stack([values[:, :input_count].transpose(0, 1) for _, values in series])
	label_data = torch.stack([values[:, input_count:].transpose(0, 1) for _, values in series])
	trial_names = [sheet_name for sheet_name, _ in series]
	return trial_names, input_data, label_data, sequence_lengths


def calculate_rmse(estimate: torch.FloatTensor,
					label: torch.FloatTensor,
					model_history: int,
					sequence_length: int,
					model_delay: int = 0):
	'''Calculates RMSE while excluding padding, configured delays, and NaNs.'''
	estimate = estimate[model_history:sequence_length]
	label = label[model_history:sequence_length]

	if model_delay != 0:
		estimate = estimate[model_delay:]
		label = label[:-model_delay]

	valid_index = torch.where(~torch.isnan(estimate) & ~torch.isnan(label))
	estimate = estimate[valid_index]
	label = label[valid_index]

	return torch.sqrt(torch.mean((estimate - label)**2))


def print_results(trial_names: List[str],
					label_names: List[str],
					estimates: torch.FloatTensor,
					labels: torch.FloatTensor,
					model_history: int,
					trial_sequence_lengths: List[float],
					model_delays: List[int]):
	'''Prints model RMSE relative to ground-truth.'''
	for i, trial_name in enumerate(trial_names):
		print(f"{trial_name} results:")
		for j, label_name in enumerate(label_names):
			rmse = calculate_rmse(estimates[i, j], labels[i, j],
									model_history, trial_sequence_lengths[i], model_delays[j])
			print(f"{label_name} RMSE: {rmse} Nm/kg")

def plot_results(trial_names: List[str],
					label_names: List[str],
					estimates: torch.FloatTensor,
					labels: torch.FloatTensor,
					model_history: int,
					trial_sequence_lengths: List[float],
					model_delays: List[int]):
	for trial_idx in range(len(trial_names)):
		seq_len = trial_sequence_lengths[trial_idx]
		plt.figure(figsize=(12, 4 * len(label_names)))
		for label_idx, label_name in enumerate(label_names):
			estimate = estimates[trial_idx, label_idx, :seq_len].cpu().numpy()
			label = labels[trial_idx, label_idx, :seq_len].cpu().numpy()
			rmse = calculate_rmse(
				estimates[trial_idx, label_idx],
				labels[trial_idx, label_idx],
				model_history,
				seq_len,
				model_delays[label_idx]
			)

			plt.subplot(len(label_names), 1, label_idx + 1)
			plt.plot(label, label = "Ground Truth")
			plt.plot(estimate, label = "TCN Estimate")
			plt.title(f"{trial_names[trial_idx]} - {label_name} (RMSE: {rmse.item():.3f} Nm/kg)")
			plt.ylabel("Nm/kg")
			plt.legend()

		plt.xlabel("Samples")

		plt.tight_layout()
		plt.show()


def plot_test_subjects(trial_names: List[str],
						label_names: List[str],
						estimates: torch.FloatTensor,
						labels: torch.FloatTensor,
						model_delays: List[int],
						figure_dir: Path):
	'''Save per-joint estimates and an overlaid joint-error plot per test subject.'''
	gait_cycle = torch.linspace(0., 100., estimates.shape[-1]).cpu().numpy()

	for trial_idx, trial_name in enumerate(trial_names):
		seq_len = estimates.shape[-1]
		fig, axes = plt.subplots(
			len(label_names) + 1,
			1,
			figsize=(12, 4 * (len(label_names) + 1)),
			sharex=True
		)
		for moment_idx, label_name in enumerate(label_names):
			axis = axes[moment_idx]
			axis.plot(
				gait_cycle,
				labels[trial_idx, moment_idx].detach().cpu().numpy(),
				color = "tab:blue",
				label = "Ground truth"
			)
			axis.plot(
				gait_cycle,
				estimates[trial_idx, moment_idx].detach().cpu().numpy(),
				color = "tab:orange",
				label = "Prediction"
			)
			axis.set_title(label_name)
			axis.set_ylabel("Moment (Nm/kg)")
			axis.set_xlim(0, 100)
			axis.legend()

		error_axis = axes[-1]
		for moment_idx, label_name in enumerate(label_names):
			estimate = estimates[trial_idx, moment_idx, :seq_len]
			label = labels[trial_idx, moment_idx, :seq_len]
			model_delay = model_delays[moment_idx]
			if model_delay != 0:
				estimate = estimate[model_delay:]
				label = label[:-model_delay]
			error = (estimate - label).detach().cpu().numpy()
			error_axis.plot(
				gait_cycle[:len(error)],
				error,
				label=label_name
			)

		error_axis.axhline(0, color="black", linewidth=0.8, linestyle="--")
		error_axis.set_title("Joint moment error (prediction - ground truth)")
		error_axis.set_ylabel("Error (Nm/kg)")
		error_axis.set_xlim(0, 100)
		error_axis.legend()

		axes[-1].set_xlabel("Gait cycle (%)")
		fig.suptitle(f"{trial_name} joint moment estimates")
		fig.tight_layout(rect = (0, 0, 1, 0.97))
		fig.savefig(figure_dir / f"{trial_name}.png", dpi = 300)
		plt.close(fig)


def plot_test_overview(label_names: List[str],
						estimates: torch.FloatTensor,
						labels: torch.FloatTensor,
						figure_dir: Path):
	'''Plot each test subject and the across-subject mean over the gait cycle.'''
	gait_cycle = torch.linspace(0., 100., estimates.shape[-1]).cpu().numpy()
	fig, axes = plt.subplots(len(label_names), 1, figsize=(12, 4 * len(label_names)), sharex=True)

	for moment_idx, label_name in enumerate(label_names):
		axis = axes[moment_idx]
		subject_estimates = estimates[:, moment_idx].detach().cpu().numpy()
		subject_labels = labels[:, moment_idx].detach().cpu().numpy()

		for subject_idx in range(len(subject_estimates)):
			axis.plot(
				gait_cycle,
				subject_labels[subject_idx],
				color = "tab:blue",
				alpha = 0.2,
				linewidth = 0.8,
				label = "Subject ground truths" if subject_idx == 0 else None
			)
			axis.plot(
				gait_cycle,
				subject_estimates[subject_idx],
				color = "tab:orange",
				alpha = 0.2,
				linewidth = 0.8,
				label = "Subject predictions" if subject_idx == 0 else None
			)

		axis.plot(
			gait_cycle,
			subject_labels.mean(axis = 0),
			color = "tab:blue",
			linewidth = 3,
			label = "Mean ground truth",
			zorder = 5
		)
		axis.plot(
			gait_cycle,
			subject_estimates.mean(axis = 0),
			color = "tab:orange",
			linewidth = 3,
			label = "Mean prediction",
			zorder = 5
		)
		axis.set_title(label_name)
		axis.set_ylabel("Moment (Nm/kg)")
		axis.set_xlim(0, 100)
		axis.legend()

	axes[-1].set_xlabel("Gait cycle (%)")
	fig.suptitle("Joint moment estimates across held-out test subjects")
	fig.tight_layout(rect = (0, 0, 1, 0.97))
	fig.savefig(figure_dir / "test_subjects_overview.png", dpi = 300)
	plt.show()
	plt.close(fig)


def plot_rmse_barchart(trial_names: List[str],
						label_names: List[str],
						estimates: torch.FloatTensor,
						labels: torch.FloatTensor,
						model_history: int,
						trial_sequence_lengths: List[float],
						model_delays: List[int],
						figure_dir: Path):
	'''Save per-subject and pooled RMSEs for each moment output.'''
	subject_rmse = torch.stack([
		torch.stack([
			calculate_rmse(
				estimates[subject_idx, label_idx],
				labels[subject_idx, label_idx],
				model_history,
				trial_sequence_lengths[subject_idx],
				model_delays[label_idx]
			)
			for label_idx in range(len(label_names))
		])
		for subject_idx in range(len(trial_names))
	])

	overall_rmse = []
	squared_errors = []
	for label_idx in range(len(label_names)):
		estimate = estimates[:, label_idx, model_history:]
		label = labels[:, label_idx, model_history:]
		if model_delays[label_idx] != 0:
			estimate = estimate[:, model_delays[label_idx]:]
			label = label[:, :-model_delays[label_idx]]

		valid = torch.isfinite(estimate) & torch.isfinite(label)
		errors = (estimate - label)[valid].pow(2)
		if errors.numel() == 0:
			raise ValueError(f"No valid samples available for {label_names[label_idx]} RMSE.")
		squared_errors.append(errors)
		overall_rmse.append(torch.sqrt(errors.mean()))

	total_rmse = torch.sqrt(torch.cat(squared_errors).mean())
	print("Overall pooled RMSE:")
	for label_name, rmse in zip(label_names, overall_rmse):
		print(f"{label_name}: {rmse.item():.4f} Nm/kg")
	print(f"All moments: {total_rmse.item():.4f} Nm/kg")

	positions = np.arange(len(trial_names) + 1)
	bar_width = 0.24
	fig, axis = plt.subplots(figsize=(max(14, len(trial_names) * 0.7), 7))
	for label_idx, label_name in enumerate(label_names):
		values = torch.cat((subject_rmse[:, label_idx], overall_rmse[label_idx].reshape(1)))
		offset = (label_idx - (len(label_names) - 1) / 2) * bar_width
		axis.bar(positions + offset, values.cpu().numpy(), bar_width, label=label_name)

	axis.set_xticks(positions)
	axis.set_xticklabels(trial_names + ["Overall"], rotation=60, ha="right")
	axis.set_ylabel("RMSE (Nm/kg)")
	axis.set_title(f"Test-set RMSE by subject and moment (all-moment pooled RMSE: {total_rmse.item():.4f} Nm/kg)")
	axis.legend()
	fig.tight_layout()
	fig.savefig(figure_dir / "test_subjects_rmse.png", dpi=300)
	plt.close(fig)


def main():
	# Load TCN
	device = torch.device(args.device)
	if args.vancriekinge:
		model_path = args.model_path or str(VANCRIEKINGE_MODEL_PATH)
		data_path = args.data_path or str(VANCRIEKINGE_DATA_PATH)
		if not Path(model_path).is_file():
			raise FileNotFoundError(
				f"Three-split model checkpoint not found: {model_path}. "
				"Run train_tcn.py to train it first."
			)
		tcn, checkpoint_metadata = load_model(device, model_path)
		expected_input_count = len(VANCRIEKINGE_INPUT_NAMES)
		expected_output_count = len(VANCRIEKINGE_LABEL_NAMES)
		if tcn.linear.out_features != expected_output_count:
			raise ValueError(
				f"The model outputs {tcn.linear.out_features} values, but the selected "
				f"Van Criekinge data has {expected_output_count} target columns."
			)
		if tcn.tcn.network[0].conv1.in_channels != expected_input_count:
			raise ValueError(
				f"The model expects {tcn.tcn.network[0].conv1.in_channels} inputs, but "
				f"the selected Van Criekinge data has {expected_input_count} input columns."
			)
		workbook_sheets = pd.ExcelFile(data_path).sheet_names
		test_subjects = get_test_subjects(workbook_sheets, checkpoint_metadata)
		trial_names, input_data, label_data, trial_sequence_lengths = load_vancriekinge_data(
			data_path, device, test_subjects
		)
		print(f"Evaluating {len(trial_names)} held-out test subjects: {trial_names}")
		label_names = VANCRIEKINGE_LABEL_NAMES
		model_delays = [0] * len(label_names)
		plotfigures = args.plot
	else:
		tcn, checkpoint_metadata = load_model(device, args.model_path)
		input_names = [name.replace("*", config.side) for name in config.input_names]
		label_names = [name.replace("*", config.side) for name in config.label_names]
		dataset = TcnDataset(data_dir = config.data_dir,
								input_names = input_names,
								label_names = label_names,
								side = config.side,
								participant_masses = config.participant_masses,
								device = device)
		trial_names = dataset.get_trial_names()
		print(trial_names)
		input_data, label_data, trial_sequence_lengths = dataset[:]
		model_delays = config.model_delays
		plotfigures = True

	# Disable gradient tracking and training parameters
	tcn.train(False)
	model_history = tcn.get_effective_history()

	# Compute model estimates
	with torch.no_grad():
		if checkpoint_metadata.get("circular_context", False):
			extended_inputs = prepend_circular_context(
				input_data,
				model_history,
				trial_sequence_lengths
			)
			out = tcn(extended_inputs)[
				:,
				:,
				model_history:model_history + input_data.shape[-1]
			]
			model_history = 0
		else:
			out = tcn(input_data)
		if plotfigures:
			if args.vancriekinge:
				args.figure_dir.mkdir(parents = True, exist_ok = True)
				plot_test_subjects(
					trial_names,
					label_names,
					out,
					label_data,
					model_delays,
					args.figure_dir
				)
				plot_test_overview(label_names, out, label_data, args.figure_dir)
				plot_rmse_barchart(
					trial_names,
					label_names,
					out,
					label_data,
					model_history,
					trial_sequence_lengths,
					model_delays,
					args.figure_dir
				)
				print(f"Saved overview and individual subject plots to {args.figure_dir}")
			else:
				plot_results(trial_names, label_names, out, label_data,
							model_history, trial_sequence_lengths, model_delays)

		# Compute RMSE per trial and print
		print_results(trial_names, label_names, out, label_data,
					model_history, trial_sequence_lengths, model_delays)


if __name__=="__main__":
	main()
