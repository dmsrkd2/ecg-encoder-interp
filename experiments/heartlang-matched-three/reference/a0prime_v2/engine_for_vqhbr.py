# --------------------------------------------------------
# Reading Your Heart: Learning ECG Words and Sentences via Pre-training ECG Language Model
# By Jiarui Jin and Haoyu Wang
# Based on BEiT-v2, timm, DeiT, DINO and LaBraM code bases
# https://github.com/microsoft/unilm/tree/master/beitv2
# https://github.com/rwightman/pytorch-image-models/tree/master/timm
# https://github.com/facebookresearch/deit/
# https://github.com/facebookresearch/dino
# https://github.com/935963004/LaBraM
# ---------------------------------------------------------

import time
import math
import sys
from typing import Iterable
import torch
import utils.utils as utils
import numpy as np


def train_one_epoch(
    model: torch.nn.Module,
    data_loader_list: Iterable,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    loss_scaler,
    clip_grad: float = 0,
    log_writer=None,
    lr_scheduler=None,
    start_steps=None,
    lr_schedule_values=None,
    args=None,
):
    model.train()
    module = getattr(model, "module", model)
    accumulation = args.gradient_accumulation_steps
    optimizer.zero_grad()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", utils.SmoothedValue(window_size=1, fmt="{value:.6f}"))
    metric_logger.add_meter(
        "min_lr", utils.SmoothedValue(window_size=1, fmt="{value:.6f}")
    )
    header = "Epoch: [{}]".format(epoch)
    print_freq = 10

    if hasattr(module, "quantize"):
        try:
            module.quantize.reset_cluster_size(device)
            print("Reset the codebook statistic info in quantizer before each epoch")
        except:
            pass
    step_loader = 0
    for data_loader in data_loader_list:
        updates = len(data_loader) // accumulation
        for step, (batch) in enumerate(
            metric_logger.log_every(data_loader, print_freq * accumulation, header)
        ):
            # assign learning rate & weight decay for each step
            if step >= updates * accumulation:
                break
            batch_start = time.perf_counter()
            update_grad = (step + 1) % accumulation == 0
            module.quantize.update_after_forward = update_grad
            it = start_steps + step_loader + step // accumulation
            if lr_schedule_values is not None:
                for i, param_group in enumerate(optimizer.param_groups):
                    if lr_schedule_values is not None:
                        param_group["lr"] = lr_schedule_values[it] * param_group.get(
                            "lr_scale", 1.0
                        )

            # notice here
            ECG = batch[0].float().to(device, non_blocking=True)
            in_chan_matrix = batch[1].to(device, non_blocking=True)
            in_time_matrix = batch[2].to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                loss, log_loss = model(
                    ECG, in_chan_matrix=in_chan_matrix, in_time_matrix=in_time_matrix,
                    own_mask=batch[3].to(device) if args.recon_mask == "own" else None,
                )

            loss_value = loss.item()

            if not math.isfinite(loss_value):
                raise FloatingPointError(f"Non-finite VQ-HBR loss at epoch {epoch}, update {it}: {loss_value}")

            # this attribute is added by timm on one optimizer (adahessian)
            is_second_order = (
                hasattr(optimizer, "is_second_order") and optimizer.is_second_order
            )
            grad_norm = loss_scaler(
                loss / accumulation,
                optimizer,
                clip_grad=clip_grad,
                parameters=model.parameters(),
                create_graph=is_second_order,
                update_grad=update_grad,
            )
            if update_grad:
                optimizer.zero_grad()
            loss_scale_value = loss_scaler.state_dict().get("scale", 1.0)

            if device.type == "cuda":
                torch.cuda.synchronize()
            metric_logger.update(batch_seconds=time.perf_counter()-batch_start)

            metric_logger.update(loss=loss_value)

            new_log_loss = {
                k.split("/")[-1]: v
                for k, v in log_loss.items()
                if k not in ["total_loss"]
            }
            metric_logger.update(**new_log_loss)

            min_lr = 10.0
            max_lr = 0.0
            for group in optimizer.param_groups:
                min_lr = min(min_lr, group["lr"])
                max_lr = max(max_lr, group["lr"])

            metric_logger.update(lr=max_lr)
            metric_logger.update(min_lr=min_lr)
            weight_decay_value = None
            for group in optimizer.param_groups:
                if group["weight_decay"] > 0:
                    weight_decay_value = group["weight_decay"]
            metric_logger.update(weight_decay=weight_decay_value)
            metric_logger.update(grad_norm=grad_norm)

            if log_writer is not None:
                log_writer.update(**new_log_loss, head="train/loss")

                log_writer.update(lr=max_lr, head="opt")
                log_writer.update(min_lr=min_lr, head="opt")
                log_writer.update(weight_decay=weight_decay_value, head="opt")
                log_writer.update(grad_norm=grad_norm, head="opt")
                log_writer.update(loss_scale=loss_scale_value, head="opt")

                log_writer.set_step()

            if lr_scheduler is not None and update_grad:
                lr_scheduler.step_update(it)
        step_loader += updates
    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)

    # stat the codebook usage information
    if hasattr(module, "quantize"):
        try:
            codebook_cluster_size = module.quantize._codebook.cluster_size
        except:
            codebook_cluster_size = module.quantize.cluster_size
        zero_cnt = (codebook_cluster_size == 0).sum().item()
        train_stat = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
        train_stat["Unused_code"] = zero_cnt
        print(f"Unused code in codebook: {zero_cnt}")
        return train_stat
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(data_loader_list, model, device, log_writer=None, epoch=None, args=None):
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = "Validation:"

    # switch to evaluation mode
    model.eval()
    module = getattr(model, "module", model)

    if hasattr(module, "quantize"):
        try:
            module.quantize.reset_cluster_size(device)
            print("Reset the codebook statistic info in quantizer before testing")
        except:
            pass

    if args.codebook_visualization:
        data_list = []
        quantize_list = []
        labels_list = []

    for data_loader in data_loader_list:
        for step, (batch) in enumerate(
            metric_logger.log_every(data_loader, 10, header)
        ):
            ECG = batch[0].float().to(device, non_blocking=True)
            in_chan_matrix = batch[1].to(device, non_blocking=True)
            in_time_matrix = batch[2].to(device, non_blocking=True)

            loss, log_loss = model(
                ECG, in_chan_matrix=in_chan_matrix, in_time_matrix=in_time_matrix,
                    own_mask=batch[3].to(device) if args.recon_mask == "own" else None,
            )
            metric_logger.update(loss=loss.item())
            new_log_loss = {
                k.split("/")[-1]: v
                for k, v in log_loss.items()
                if k not in ["total_loss"]
            }
            metric_logger.update(**new_log_loss)

            if args.codebook_visualization:
                # Generate t-SNE visualization for the entire batch
                quantize = module.get_codebook_quantize(
                    ECG, in_chan_matrix, in_time_matrix
                )
                labels = module.get_codebook_indices(
                    ECG, in_chan_matrix, in_time_matrix
                )


                ECG_flat = ECG.cpu().detach().numpy().reshape(-1, ECG.size(-1))
                quantize_flat = (
                    quantize.cpu().detach().numpy().reshape(-1, quantize.size(-1))
                )
                labels_flat = labels.cpu().detach().numpy().reshape(-1)
                
                data_list.extend(ECG_flat)
                quantize_list.extend(quantize_flat)
                labels_list.extend(labels_flat)

    if args.codebook_visualization:
        flat_data = np.array(data_list)
        flat_quantize = np.array(quantize_list)
        flat_labels = np.array(labels_list)
        print(flat_data.shape, flat_quantize.shape, flat_labels.shape)

        target_indexs = [2448]  # 1193, 1785, 5171
        utils.visualize_beats_around_target(
            flat_data,
            flat_labels,
            target_indexs,
        )

        module.visualize_codebook(
            flat_data, flat_quantize, flat_labels, target_indexs
        )

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)

    # stat the codebook usage information
    if hasattr(module, "quantize"):
        try:
            codebook_cluster_size = module.quantize._codebook.cluster_size
        except:
            codebook_cluster_size = module.quantize.cluster_size
        zero_cnt = (codebook_cluster_size == 0).sum().item()
        test_stat = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
        test_stat["unused_code"] = zero_cnt
        print(f"Unused code in codebook: {zero_cnt}")
        return test_stat

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}

