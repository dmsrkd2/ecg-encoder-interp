# --------------------------------------------------------
# Reading Your Heart: Learning ECG Words and Sentences via Pre-training ECG Language Model
# By Jiarui Jin and Haoyu Wang
# ---------------------------------------------------------
from wfdb import processing
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os
import argparse
from a0prime_tokenizer import A0PrimeConfig, load_prime_config, prime_record, spatial_detection

class QRSTokenizer(nn.Module):

    def __init__(
        self, fs, max_len, token_len, save_path, stage, used_channels,
        tokenizer_variant=None, config=None, *, variant=None
    ):
        super(QRSTokenizer, self).__init__()
        self.fs = fs
        self.max_len = max_len
        self.token_len = token_len
        self.save_path = save_path
        self.device = None
        self.stage = stage
        self.used_channels = used_channels
        if tokenizer_variant is not None and variant is not None and tokenizer_variant != variant:
            raise ValueError("tokenizer_variant and variant disagree")
        self.tokenizer_variant = tokenizer_variant or variant or "A0"
        if self.tokenizer_variant not in ("A0", "A0prime", "A0prime_v2"):
            raise ValueError("unknown tokenizer variant: " + str(self.tokenizer_variant))
        self.config = load_prime_config(self.tokenizer_variant, config)

    def tokenize_record(self, signal, invalid_fractions=None, saturation_fractions=None):
        """Tokenize one prepared record (all input leads × samples)."""
        selected = np.asarray(signal)[self.used_channels, :]
        if self.tokenizer_variant != "A0":
            def select_fractions(fractions):
                if fractions is None:
                    return None
                return np.take(fractions, self.used_channels)
            return prime_record(selected, self.used_channels, self.fs, self.max_len,
                                self.token_len, self.config, select_fractions(invalid_fractions),
                                select_fractions(saturation_fractions))
        peaks = self.qrs_detection(selected)
        segments = self.extract_qrs_segments(selected, peaks)
        data, chans, times = self.qrs_to_sequence(segments, peaks)
        return dict(data=data.astype(np.float32), in_chans=chans.astype(np.int32),
                    in_times=times.astype(np.int32), qrs_indices=peaks)

    def qrs_detection(self, ecg_signal):
        if self.tokenizer_variant != "A0":
            return spatial_detection(ecg_signal, self.fs, self.config)[0]
        channels, _ = ecg_signal.shape

        lead_signal = ecg_signal[0, :]
        qrs_inds = processing.xqrs_detect(sig=lead_signal, fs=self.fs, verbose=False)

        return qrs_inds

    def extract_qrs_segments(self, ecg_signal, qrs_inds):
        channels, _ = ecg_signal.shape
        channel_qrs_segments = []

        for channel_index in range(channels):
            qrs_segments = []
            for i in range(len(qrs_inds)):
                if i == 0:
                    center = qrs_inds[i]
                    start = max(center - self.token_len // 2, 0)
                    if (i + 1) < len(qrs_inds):
                        end = (qrs_inds[i] + qrs_inds[i + 1]) // 2
                    else:
                        end = min(
                            start + self.token_len, len(ecg_signal[channel_index])
                        )
                elif i == len(qrs_inds) - 1:
                    center = qrs_inds[i]
                    end = min(
                        center + self.token_len // 2, len(ecg_signal[channel_index])
                    )
                    start = (qrs_inds[i] + qrs_inds[i - 1]) // 2
                else:
                    center = qrs_inds[i]
                    start = (qrs_inds[i] + qrs_inds[i - 1]) // 2
                    end = (qrs_inds[i] + qrs_inds[i + 1]) // 2

                start = max(start, 0)
                end = min(end, len(ecg_signal[channel_index]))
                actual_len = end - start

                if actual_len > self.token_len:
                    center = qrs_inds[i]
                    start = max(center - self.token_len // 2, 0)
                    end = min(start + self.token_len, len(ecg_signal[channel_index]))

                segment = np.zeros(self.token_len)
                segment_start = max(self.token_len // 2 - (center - start), 0)
                segment_end = segment_start + (end - start)

                if segment_end > self.token_len:
                    end -= segment_end - self.token_len
                    segment_end = self.token_len


                segment[segment_start:segment_end] = ecg_signal[channel_index][
                    start:end
                ]

                qrs_segments.append(segment)

            channel_qrs_segments.append(qrs_segments)

        return channel_qrs_segments

    def assign_time_blocks(self, qrs_inds, interval_length=100):
        in_time = [(ind // interval_length) + 1 for ind in qrs_inds]
        return in_time

    def qrs_to_sequence(self, channel_qrs_segments, qrs_inds):
        qrs_sequence = []
        in_chans = []
        in_times = []

        for channal_index, channel in enumerate(channel_qrs_segments):
            in_times.extend(self.assign_time_blocks(qrs_inds))
            for segments in channel:
                qrs_sequence.append(segments)
                in_chans.append(self.used_channels[channal_index] + 1)

        current_patch_size = len(qrs_sequence)
        if current_patch_size < self.max_len:
            padding_needed = self.max_len - current_patch_size
            for _ in range(padding_needed):
                qrs_sequence.append(np.zeros(self.token_len))
                in_chans.append(0)
                in_times.append(0)

        elif current_patch_size > self.max_len:
            qrs_sequence = qrs_sequence[: self.max_len]
            in_chans = in_chans[: self.max_len]
            in_times = in_times[: self.max_len]

        return np.stack(qrs_sequence), np.array(in_chans), np.array(in_times)

    def plot_qrs_segments(self, qrs_segments, data_path, index):

        save_path = os.path.dirname(data_path) + f"/figs/QRS_Segments_{index}.png"
        if not os.path.exists(os.path.dirname(save_path)):
            os.makedirs(os.path.dirname(save_path))

        channel = len(qrs_segments)

        if channel == 1:
            fig, axs = plt.subplots(
                channel, figsize=(12, 2 * channel), constrained_layout=True
            )
            axs = [axs]
        else:
            fig, axs = plt.subplots(
                channel, figsize=(12, 2 * channel), constrained_layout=True
            )

        for i, segments in enumerate(qrs_segments):
            offset = 0
            for segment in segments:
                segment_length = len(segment)
                axs[i].plot(
                    range(offset, offset + segment_length), segment, color="blue"
                )
                offset += segment_length

            axs[i].set_title(f"Channel {i + 1}")
            axs[i].set_xlabel("Sample Points")
            axs[i].set_ylabel("Amplitude")

        plt.suptitle("ECG Channels with Sequentially Plotted QRS Segments")
        plt.savefig(save_path)
        plt.close()

    def forward(self, x, plot=False, workers=1, invalid_fractions=None, labels=None, saturation_fractions=None):
        from scripts.a0prime.cache import write_cache
        write_cache(self, x, plot=plot, workers=workers, invalid_fractions=invalid_fractions,
                    labels=labels, saturation_fractions=saturation_fractions)


def select_dataset(dataset_name):
    if dataset_name == "PTBXL":
        data_category = [
            "all",
            "diagnostic",
            "form",
            "rhythm",
            "subdiagnostic",
            "superdiagnostic",
        ]
        data_type = ["train", "val", "test"]

    elif dataset_name == "MIMIC-IV":
        data_category = [
            "batch_0",
            "batch_1",
            "batch_2",
            "batch_3",
            "batch_4",
            "batch_5",
            "batch_6",
            "batch_7",
        ]
        data_type = ["train", "val"]

    elif dataset_name == 'CSN':
        data_category = ['data']
        data_type = ["train", "val", "test"]

    elif dataset_name == "CPSC2018":
        data_category = ["data"]
        data_type = ["train", "val", "test"]
    
    elif dataset_name == "PhysioNet2021":
        data_category = ["data"]
        data_type = ["train", "val", "test"]

    else:
        raise ValueError("No such dataset available.")

    return data_category, data_type

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset_name",
        type=str,
        required=True,
        help="Name of the dataset (e.g., PTBXL, MIMIC-IV, CSN, CPSC2018).",
    )
    parser.add_argument(
        "--used_channels",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        help="List of channel indices to use (e.g., 0 1 2 for leads I, II, III).Default corresponds to the order: ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6'].",
    )
    # In Exp we use the following channels:
    # used_channels = [0]   # ["I"]
    # used_channels = [0,1]   # ["I","II"]
    # used_channels = [0,1,7]   # ["I","II","V2"]
    # used_channels = [0,1,2,3,4,5] # ["I","II","III","aVR","aVL","aVF"]
    # used_channels = [0,1,2,3,4,5,6,7,8,9,10,11] # ["I","II","III","aVR","aVL","aVF","V1","V2","V3","V4","V5","V6"]

    parser.add_argument("--tokenizer_variant", "--variant", choices=["A0", "A0prime", "A0prime_v2"], default="A0")
    parser.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "configs", "a0prime.yaml"),
                        help="A0prime YAML parameters")
    parser.add_argument("--paths", default="configs/paths.yaml", help="Dataset path configuration")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--category", help="Process one existing dataset category")
    parser.add_argument("--stage", choices=["train", "val", "test"])
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    from pathlib import Path
    import yaml
    paths = yaml.safe_load(Path(args.paths).read_text()) or {}
    base = Path(args.paths).resolve().parent
    source = (base / Path(paths.get("prepared_root") or "../datasets/ecg_datasets").expanduser()).resolve()
    destination = (base / Path(paths.get("cache_root") or source).expanduser()).resolve()
    overrides = (yaml.safe_load(Path(args.config).read_text())
                 if args.tokenizer_variant != "A0" else None)
    dataset = args.dataset_name
    categories, stages = select_dataset(dataset)
    if (args.category and args.category not in categories) or (args.stage and args.stage not in stages):
        parser.error("Unknown category or stage for this dataset")
    suffix = "_QRS" if args.tokenizer_variant == "A0" else "_QRS_" + args.tokenizer_variant
    for category in [args.category] if args.category else categories:
        for stage in [args.stage] if args.stage else stages:
            directory = source / dataset / category
            data = np.load(directory / f"{stage}_data.npy", mmap_mode="r")
            if data.shape[1] > 12:
                data = data.transpose(0, 2, 1)
            fraction_file = directory / f"{stage}_invalid_fractions.npy"
            fractions = np.load(fraction_file, mmap_mode="r") if fraction_file.exists() else None
            saturation_file = directory / f"{stage}_saturation_fractions.npy"
            saturation = np.load(saturation_file, mmap_mode="r") if saturation_file.exists() else None
            label_file = directory / f"{stage}_labels.npy"
            # The upstream CSN/CPSC preprocessors also save object-typed label arrays.
            labels = np.load(label_file, allow_pickle=True) if label_file.exists() else None
            tokenizer = QRSTokenizer(100, 256, 96, destination / (dataset + suffix) / category,
                                     stage, args.used_channels, tokenizer_variant=args.tokenizer_variant,
                                     config=overrides)
            tokenizer(data, plot=not args.no_plot, workers=args.workers,
                      invalid_fractions=fractions, labels=labels, saturation_fractions=saturation)
