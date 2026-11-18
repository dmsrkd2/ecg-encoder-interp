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

import copy
from pathlib import Path
import os
import numpy as np
import time
import math
import sys
from typing import Iterable, Optional
import torch
from timm.utils import ModelEma
import utils.utils as utils
from einops import rearrange
import torch.distributed as dist


def train_class_batch(
    model, samples, target, criterion, in_chan_matrix, in_time_matrix
):
    outputs = model(
        samples, in_chan_matrix=in_chan_matrix, in_time_matrix=in_time_matrix
    )
    loss = criterion(outputs, target)
    return loss, outputs


def get_loss_scale_for_deepspeed(model):
    optimizer = model.optimizer
    return (
        optimizer.loss_scale
        if hasattr(optimizer, "loss_scale")
        else optimizer.cur_scale
    )


def train_one_epoch(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    data_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    loss_scaler,
    max_norm: float = 0,
    model_ema: Optional[ModelEma] = None,
    log_writer=None,
    start_steps=None,
    lr_schedule_values=None,
    wd_schedule_values=None,
    num_training_steps_per_epoch=None,
    update_freq=None,
    is_binary=True,
):
    model.train(True)
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", utils.SmoothedValue(window_size=1, fmt="{value:.6f}"))
    metric_logger.add_meter(
        "min_lr", utils.SmoothedValue(window_size=1, fmt="{value:.6f}")
    )
    header = "Epoch: [{}]".format(epoch)
    print_freq = 10

    if loss_scaler is None:
        model.zero_grad()
        model.micro_steps = 0
    else:
        optimizer.zero_grad()



    for data_iter_step, (samples, targets, in_chan_matrix, in_time_matrix) in enumerate(
        metric_logger.log_every(data_loader, print_freq, header)
    ):
        step = data_iter_step // update_freq
        if step >= num_training_steps_per_epoch:
            continue
        batch_start = time.perf_counter()
        it = start_steps + step  # global training iteration
        # Update LR & WD for the first acc
        if (
            lr_schedule_values is not None
            or wd_schedule_values is not None
            and data_iter_step % update_freq == 0
        ):
            for i, param_group in enumerate(optimizer.param_groups):
                if lr_schedule_values is not None:
                    param_group["lr"] = lr_schedule_values[it] * param_group.get(
                        "lr_scale", 1.0
                    )
                if wd_schedule_values is not None and param_group["weight_decay"] > 0:
                    param_group["weight_decay"] = wd_schedule_values[it]

        samples = samples.float().to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        in_chan_matrix = in_chan_matrix.to(device, non_blocking=True)
        in_time_matrix = in_time_matrix.to(device, non_blocking=True)

        if is_binary:
            targets = targets.float()

        if loss_scaler is None:
            samples = samples.half()
            loss, output = train_class_batch(
                model, samples, targets, criterion, in_chan_matrix, in_time_matrix
            )
        else:
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                loss, output = train_class_batch(
                    model, samples, targets, criterion, in_chan_matrix, in_time_matrix
                )

        # utils.save_tensor_to_file(
        #     output, "log/temp/outputs_train.txt", append=True
        # )

        if is_binary:
            output = torch.sigmoid(output) # Compute Sigmoid Results for AUC-ROC Calculation
        else:
            output = torch.softmax(output,dim=-1)

        loss_value = loss.item()

        # if not math.isfinite(loss_value):
        #     print("Loss is {}, stopping training".format(loss_value))
        #     sys.exit(1)

        if loss_scaler is None:
            loss /= update_freq
            model.backward(loss)
            model.step()

            if (data_iter_step + 1) % update_freq == 0:
                # model.zero_grad()
                # Deepspeed will call step() & model.zero_grad() automatic
                if model_ema is not None:
                    model_ema.update(model)
            grad_norm = None
            loss_scale_value = get_loss_scale_for_deepspeed(model)
        else:
            # this attribute is added by timm on one optimizer (adahessian)
            is_second_order = (
                hasattr(optimizer, "is_second_order") and optimizer.is_second_order
            )
            loss /= update_freq
            grad_norm = loss_scaler(
                loss,
                optimizer,
                clip_grad=max_norm,
                parameters=model.parameters(),
                create_graph=is_second_order,
                update_grad=(data_iter_step + 1) % update_freq == 0,
            )
            if (data_iter_step + 1) % update_freq == 0:
                optimizer.zero_grad()
                if model_ema is not None:
                    model_ema.update(model)
            loss_scale_value = loss_scaler.state_dict().get("scale",1.0)



        if device.type == "cuda":
            torch.cuda.synchronize()
        metric_logger.update(batch_seconds=time.perf_counter()-batch_start)

        if is_binary:
            class_acc = utils.analyze_ecg_classification(
                output.detach().cpu().numpy(),
                targets.detach().cpu().numpy(),
                is_binary,
            )["accuracy"]
        else:
            class_acc = (output.max(-1)[-1] == targets.squeeze()).float().mean()

        metric_logger.update(loss=loss_value)
        metric_logger.update(class_acc=class_acc)
        metric_logger.update(loss_scale=loss_scale_value)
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
            log_writer.update(loss=loss_value, head="train")
            log_writer.update(class_acc=class_acc, head="train")
            log_writer.update(loss_scale=loss_scale_value, head="opt")
            log_writer.update(lr=max_lr, head="opt")
            log_writer.update(min_lr=min_lr, head="opt")
            log_writer.update(weight_decay=weight_decay_value, head="opt")
            log_writer.update(grad_norm=grad_norm, head="opt")

            log_writer.set_step()

    # all_outputs = torch.cat(all_outputs, dim=0)
    # all_targets = torch.cat(all_targets, dim=0)

    # gather_all_outputs = utils.gather_tensor(all_outputs)
    # gather_all_targets = utils.gather_tensor(all_targets)
    # roc_auc = utils.compute_roc_auc(
    #     gather_all_outputs.cpu().numpy(),
    #     gather_all_targets.cpu().numpy(),
    # )
    # metric_logger.update(roc_auc=roc_auc)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(
    data_loader,
    model,
    device,
    header="Test:",
    metrics=["acc"],
    is_binary=True,
    dataset_dir="",
    prediction_path=None,
):
    if is_binary:
        criterion = torch.nn.BCEWithLogitsLoss()
    else:
        criterion = torch.nn.CrossEntropyLoss()

    metric_logger = utils.MetricLogger(delimiter="  ")

    # switch to evaluation mode
    model.eval()
    pred = []
    true = []
    for step, batch in enumerate(metric_logger.log_every(data_loader, 10, header)):
        ECG = batch[0]
        target = batch[1]
        in_chan_matrix = batch[2].to(device, non_blocking=True)
        in_time_matrix = batch[3].to(device, non_blocking=True)
        ECG = ECG.float().to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        if is_binary:
            target = target.float()

        # compute output
        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            output = model(
                ECG, in_chan_matrix=in_chan_matrix, in_time_matrix=in_time_matrix
            )
            loss = criterion(output, target)

        if is_binary:
            output = torch.sigmoid(output).cpu()
        else:
            output = torch.softmax(output,dim=-1).cpu()

        target = target.cpu()

        pred.append(output)
        true.append(target)

        results = utils.analyze_ecg_classification(
            output.numpy(), target.numpy(), is_binary, threshold=0.5
        )

        batch_size = ECG.shape[0]
        metric_logger.update(loss=loss.item())
        for key, value in results.items():
            metric_logger.meters[key].update(value, n=batch_size)
        # metric_logger.meters['acc5'].update(acc5.item(), n=batch_size)

    # print when running
    all_outputs = torch.cat(pred, dim=0).to(device)
    all_targets = torch.cat(true, dim=0).to(device)

    dataset_rows = torch.as_tensor(list(data_loader.sampler),device=device,dtype=torch.long)[:,None]
    if utils.get_world_size() > 1:
        dataset_rows = utils.gather_tensor(dataset_rows)
        gather_all_outputs = utils.gather_tensor(all_outputs)
        gather_all_targets = utils.gather_tensor(all_targets)
        print(f"gather_all_outputs shape: {gather_all_outputs.shape}")
        print(f"gather_all_targets shape: {gather_all_targets.shape}")
    else:
        gather_all_outputs = copy.deepcopy(all_outputs)
        gather_all_targets = copy.deepcopy(all_targets)

    # DistributedSampler may append duplicate validation/test rows for even shards.
    rows, keep = np.unique(dataset_rows.cpu().numpy().ravel(),return_index=True)
    if not np.array_equal(rows,np.arange(len(data_loader.dataset))):
        raise ValueError("Incomplete evaluation split")
    keep = torch.as_tensor(keep,device=device)
    gather_all_outputs = gather_all_outputs[keep]
    gather_all_targets = gather_all_targets[keep]
    if prediction_path and utils.is_main_process():
        ds = data_loader.dataset
        ids = np.load(ds.folder/f"{ds.stage}_record_ids.npy",allow_pickle=False).astype(str)[ds.rows.numpy()]
        classes = np.load(ds.folder/"class_names.npy",allow_pickle=False).astype(str)
        probs = gather_all_outputs.float().cpu().numpy()
        labels = gather_all_targets.long().cpu().numpy()
        if len(set(ids.tolist())) != len(rows) or probs.shape != (len(ids),len(classes)):
            raise ValueError("Predictions do not align with test record IDs and class names")
        path=Path(prediction_path)
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f,record_ids=ids,labels=labels,probabilities=probs,class_names=classes)
        os.replace(tmp,path)
    if header == "Test:" and not prediction_path and utils.is_main_process():
        parts = dataset_dir.strip("/").split("/")
        if len(parts) >= 2:
            dataset_name = "_".join(parts[-2:])
        else:
            dataset_name = "_".join(parts)

        output_file_path = f"results/pred/{dataset_name}_outputs.csv"
        target_file_path = f"results/pred/{dataset_name}_targets.csv"

        utils.save_tensor_to_csv(gather_all_outputs, output_file_path)
        utils.save_tensor_to_csv(gather_all_targets, target_file_path)

    roc_auc = utils.compute_roc_auc(
        gather_all_outputs.cpu().numpy(),
        gather_all_targets.cpu().numpy(),
    )
    metric_logger.update(roc_auc=roc_auc)
    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("* loss {losses.global_avg:.3f}".format(losses=metric_logger.loss))

    ret = utils.analyze_ecg_classification(
        all_outputs.cpu().numpy(), all_targets.cpu().numpy(), is_binary, 0.5
    )
    ret["loss"] = metric_logger.loss.global_avg
    ret["roc_auc"] = roc_auc
    return ret
