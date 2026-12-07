import os
import numpy as np
import subprocess
import logging

import yaml
from sklearn.metrics import roc_auc_score
from tensorboardX import SummaryWriter
import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau

from dataset.mydataset import DeepfakeVideoDataset, get_dataloader
from sequence.models.STFlow.models.model import STFlow
from sequence.torch_utils import train_logging, Metrics
from sequence.runjobs_utils import init_logger,Saver,DataConfig
from sequence.loss import (
    compute_fcg_mask_loss,
    compute_orth_loss, compute_loc_loss,
    compute_query_mask_loss, compute_patch_map_loss,
    compute_aux_align_loss,
)

## Record the start time of the training
starting_time = datetime.datetime.now()


## Deterministic training
_seed_id = 100
torch.backends.cudnn.deterministic = True
torch.manual_seed(_seed_id)


## TF32 Accelerate the training speed
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32      = True


## Define experiment name and model output path
exp_name = 'STFlow'
model_name = exp_name
model_path = './checkpoints'
model_path = os.path.join(model_path, model_name)  # ./checkpoints/stage_1/stage_1_SpaceAndTime_bs13_2gpu
if not os.path.exists(model_path):
    subprocess.call(f"mkdir -p {model_path}", shell=True)


## train log
logger = init_logger(__name__)
logger.setLevel(logging.INFO)
out_handler = logging.FileHandler(filename=os.path.join(model_path, 'train.log'))
out_handler.setLevel(level=logging.INFO)
logger.addHandler(out_handler)


## Set the hyperparameters
hparams = {
            'epochs': 20,
            'batch_size': 4,
            'basic_lr': 3e-4,         # Base learning rate.
            'step_factor': 0.4,       # Learning-rate decay factor
            'patience': 6,            # Early-stopping patience: reduce LR after 6 epochs without validation loss improvement
            'weight_decay': 1e-06,    # L2 regularization coefficient

            # Training control parameters
            'valid_step': 1000,       # Validation frequency: validate every 1000 iterations
            'display_step': 50,       # Logging frequency: log every 50 iterations
            'save_epoch': 2,          # Checkpoint save frequency: every 2 epochs

            # Loss weights
            'lambda_cls': 1.0,   # lambda_head

            'lambda_fcg': 0.15,  # lambda_cag

            'lambda_pta': 0.5,  # lambda_cl

            'lambda_orth': 0.5,  # lambda_fag
            'lambda_aux_cls': 0.5,

            'lambda_loc': 0.5,  # lambda_loc
            'lambda_mask_q': 0.5,
            'lambda_patch_map': 0.5,
            'lambda_loc_cls': 0.5,
            'lambda_aux_align': 0.5,

            # Prediction fusion weights
            'fusion_alpha': 0.4,  # main
            'fusion_loc':   0.3,  # loc
            #fusion_aux :   0.3   # aux = 1 - alpha - loc = 0.3

}
batch_size = hparams['batch_size']
basic_lr = hparams['basic_lr']
step_factor = hparams['step_factor']
patience = hparams['patience']
weight_decay = hparams['weight_decay']
valid_step = hparams['valid_step']
LAMBDA_CLS = hparams['lambda_cls']
LAMBDA_FCG = hparams['lambda_fcg']
LAMBDA_PTA = hparams['lambda_pta']
LAMBDA_ORTH = hparams.get('lambda_orth', 0.05)
LAMBDA_AUX_CLS = hparams.get('lambda_aux_cls', 0.3)
LAMBDA_LOC = hparams.get('lambda_loc', 1.0)
LAMBDA_MASK_Q = hparams.get('lambda_mask_q', 0.5)
LAMBDA_PATCH_MAP = hparams.get('lambda_patch_map', 0.5)
LAMBDA_LOC_CLS = hparams.get('lambda_loc_cls', 0.5)
LAMBDA_AUX_ALIGN = hparams.get('lambda_aux_align', 0.1)
FUSION_ALPHA = hparams.get('fusion_alpha', 0.4)
FUSION_LOC = hparams.get('fusion_loc', 0.3)
BRANCH_W = (2.0, 1.0, 1.0, 1.0, 1.0)  # The weights of the 5 classification branches

logger.info(hparams)


## dataset
# FF++ train dataset
with open('./config/train.yaml', 'r') as f:
    config = yaml.safe_load(f)

# CDF test dataset
test_config = dict(config)
test_config['mode'] = 'test'
test_config['test_dataset'] = config['cdf_test_dataset']
test_config['dataset_json_folder'] = config['cdf_test_json_folder']
test_config['frame_num'] = dict(config['frame_num'])
test_config['frame_num']['test'] = config.get(
    'cdf_test_frame_num', test_config['frame_num']['test'])
test_config['hop'] = config.get('cdf_test_hop', 4)
test_config['use_data_augmentation'] = False
test_config['with_mask'] = False
test_config['with_xray'] = False
test_config['with_patch_labels'] = False

num_workers = 4

train_dataset = DeepfakeVideoDataset(config=config, mode='train', clip_vision_encoder_name='clip')
train_generator = get_dataloader(train_dataset, batch_size=batch_size, pin_memory=False, num_workers=num_workers)

val_dataset = DeepfakeVideoDataset(config=config, mode='val', clip_vision_encoder_name='clip')
val_generator = get_dataloader(val_dataset, batch_size=batch_size, pin_memory=False, num_workers=num_workers)

# CDF：mode='test', no data_aug，no component mask
test_dataset = DeepfakeVideoDataset(config=test_config, mode='test', clip_vision_encoder_name='clip')
test_generator = get_dataloader(test_dataset, batch_size=batch_size, pin_memory=False, num_workers=2, shuffle=False, drop_last=False)


## Model definition
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = STFlow(
    clip_vision_encoder_name="clip",
)
print("STFlow model init succ.")

# Llava weight replacement clip visual encoder weight
llava_vision_tower = torch.load('./utils/weights/vision_tower.pth', weights_only=True)
vision_tower_dict = {}
for k, v in llava_vision_tower.items():
    vision_tower_dict[k.replace("vision_tower.", "")] = v
if model.clip_vision_encoder is not None:   
    model.clip_vision_encoder.model.load_state_dict(vision_tower_dict, strict=True)
    print('Load Llava Vision Tower.')

model.fcg2.gamma = 1.0  # The area compensation index during component attention pooling

# model = torch.nn.DataParallel(model)  # Multi-GPU training
model = model.to(device)


## Attention!!! Only the parameters that is declared in the models "assign_lr_dict_list()" will be optimized.
params_dict_list = model.assign_lr_dict_list(lr=basic_lr)

# Adam optimizer
optimizer = torch.optim.Adam(params_dict_list, weight_decay=weight_decay)

# lr_scheduler
lr_scheduler = ReduceLROnPlateau(
    optimizer, mode='min', factor=step_factor,
    min_lr=1e-08, patience=patience, cooldown=5, verbose=True
)
class FocalLoss(nn.Module):
    def __init__(self, gamma=4.0, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        logp = F.log_softmax(logits, dim=-1)
        lp = logp.gather(1, targets[:, None]).squeeze(1)   # log p_t
        pt = lp.exp()                                       # p_t
        loss = -(1.0 - pt) ** self.gamma * lp
        return loss.mean() if self.reduction == 'mean' else loss.sum()

criterion = FocalLoss(gamma=4.0).cuda()


## Training auxiliary function
def fuse_probs(p_main, aux_logits, alpha, loc_logits=None, loc_w=0.0):
    """main / aux / loc merge。

    p_main:    [B, 2], 5-branch weighted probability
    """
    p_aux = F.softmax(aux_logits, dim=-1)

    if loc_logits is None:
        p_fused = alpha * p_main + (1.0 - alpha) * p_aux
        return p_main, p_aux, p_fused

    p_loc = F.softmax(loc_logits, dim=-1)
    aux_w = max(0.0, 1.0 - alpha - loc_w)
    p_fused = alpha * p_main + aux_w * p_aux + loc_w * p_loc
    return p_main, p_aux, p_loc, p_fused

def _safe_acc(labels, scores, thr=0.5):
    """Predict fake when probability >= thr; returns accuracy in [0, 1]."""
    if len(labels) == 0:
        return float('nan')
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(scores, dtype=np.float32)
    return float(((p >= thr).astype(np.int64) == y).mean())

def _aggregate_video_auc(scores, labels, img_ids):
    """Clip probabilities -> aggregate by video directory (trim1).

    Returns (video_auc, clip_auc, video_acc, clip_acc, n_videos, n_clips).
    """
    video_preds, video_gts = {}, {}
    clip_probs, clip_labels = [], []

    for p, y, vid in zip(scores, labels, img_ids):
        key = os.path.dirname(vid)
        video_preds.setdefault(key, []).append(float(p))
        video_gts[key] = int(y)
        clip_probs.append(float(p))
        clip_labels.append(int(y))

    video_scores, video_labels = [], []
    for key, preds in video_preds.items():
        preds_sorted = sorted(preds)
        if len(preds_sorted) > 10:
            preds_sorted = preds_sorted[1:-1]   # trim1
        video_scores.append(float(np.mean(preds_sorted)))
        video_labels.append(video_gts[key])

    video_auc = (float(roc_auc_score(video_labels, video_scores))
                 if len(set(video_labels)) >= 2 else float('nan'))
    clip_auc = (float(roc_auc_score(clip_labels, clip_probs))
                if len(set(clip_labels)) >= 2 else float('nan'))
    video_acc = _safe_acc(video_labels, video_scores)
    clip_acc = _safe_acc(clip_labels, clip_probs)
    return (video_auc, clip_auc, video_acc, clip_acc,
            len(video_labels), len(clip_probs))

def evaluate_cdf(model, generator, device, branch_w, alpha, loc_w=0.3):
    """CDF test: video-level and clip-level AUC for main / aux / loc / fused.

    Returns a dict:
      {'main': (video_auc, clip_auc, n_videos, n_clips),
       'aux': (...), 'loc': (...), 'fused': (...)}
    best_test_auc.pth uses ['fused'][0].
    """
    model.eval()
    scores = {'main': [], 'aux': [], 'loc': [], 'fused': []}
    labels_all, ids_all = [], []

    with torch.no_grad():
        for img_batch, labels, img_ids, _ in generator:
            img_batch = img_batch.float().to(device)
            out = model(img_batch, return_dict=True, labels=None)

            logits5 = out['pred']  # [5, B, 2]
            w = logits5.new_tensor(branch_w).view(-1, 1, 1)
            p_main = (F.softmax(logits5, dim=-1) * w).sum(dim=0) / w.sum()  # [B,2]

            p_main, p_aux, p_loc, p_fused = fuse_probs(
                p_main, out['aux_logits'], alpha,
                loc_logits=out['loc_logits'], loc_w=loc_w)

            scores['main'].extend(p_main[:, 1].cpu().tolist())
            scores['aux'].extend(p_aux[:, 1].cpu().tolist())
            scores['loc'].extend(p_loc[:, 1].cpu().tolist())
            scores['fused'].extend(p_fused[:, 1].cpu().tolist())
            labels_all.extend(labels.tolist())
            ids_all.extend(img_ids)

    res = {}
    for name, s in scores.items():
        res[name] = _aggregate_video_auc(s, labels_all, ids_all)

    model.train()
    return res


## Train
epoch_init=epoch=ib=ib_off=before_train=0
val_loss = np.inf

# Saver object and data config
data_config = DataConfig(model_path, model_name)  # ./checkpoints/stage_1
saver = Saver(model, optimizer, lr_scheduler, data_config, starting_time, hours_limit=23, mins_limit=0)

# # 1. Resume training
# print('Skip Loading the pre-trained weights!!!!!')
# # Load the initialization training state
# load_model_path = os.path.join(model_path,'SpaceAndTime_model_3.pth')
#
# # Check if there are any previously saved models
# if os.path.exists(load_model_path):
#     logger.info(f'Loading weights, optimizer and scheduler from {load_model_path}...')
#     # Restore model weights, optimizer states, learning rate scheduler and training progress
#     ib_off, epoch_init, scheduler, val_loss = torch_load_model(model, optimizer, load_model_path)
#     lr_scheduler = scheduler

# 2. Start training from the beginning
print('start train from epoch 0.')
epoch_init=epoch=ib=ib_off=before_train=0
best_val_auc = -1.0
best_test_auc = -1.0


## Writer summary for tb
# Create a TensorBoard writer named writer
tb_folder = os.path.join(model_path, 'new',model_name)  # ./checkpoints/stage_1/tb_logs/stage_1
writer = SummaryWriter(tb_folder)

# Record hyperparameters to Tensoroard
log_string_config = '  '.join([k+':'+str(v) for k,v in hparams.items()])
writer.add_text('config : %s' % model_name, log_string_config, 0)


## Reset gradients at the first training session
if epoch_init == 0:
    model.zero_grad()

## Start training
print("Start training")
tot_iter = 0  # Total number of global iterations
for epoch in range(epoch_init,hparams['epochs']):
    logger.info(f'Epoch ############: {epoch}')
    total_loss = 0   # classification loss
    total_accu = 0   # accumulated accuracy for this epoch
    total_fcg = 0    # FCG2 component localization loss
    total_pta = 0    # PTA contrastive loss
    total_orth = 0      # auxiliary mask orthogonality loss
    total_aux = 0       # auxiliary branch classification loss
    total_loc = 0       # whole-mask loss for aggregated M_loc
    total_mask_q = 0    # whole-mask loss for each aux query
    total_patch_map = 0 # patch-level anomaly map loss
    total_loc_cls = 0   # localization-weighted classification loss
    total_aux_align = 0 # constrain aux attention inside the mask
    total_train = 0     # weighted total loss
    # main uses the original Metrics; separate aux/loc/fused metrics accumulate video-level AUC
    train_metrics = Metrics()
    train_metrics_aux = Metrics()
    train_metrics_loc = Metrics()
    train_metrics_fused = Metrics()
    total_accu_aux = 0.0
    total_accu_loc = 0.0
    total_accu_fused = 0.0

    print("train_generator: ", len(train_generator))
    for ib, (img_batch, true_labels, img_ids, component_masks) in enumerate(train_generator, 1):
        # img_batch: [B, T, 3, 336, 336]
        # true: [B]  0/1 tabke
        # img_ids: ['image1 path', 'inage2 path']
        # component_mask: [dict, dict] dict = {eye: array, nose: array, ...}
        if (ib % 100 == 0):
            print("ib: ", ib)
            print("img_batch: ", img_batch.shape)
            print("rue_labels: ", true_labels.shape)

        img_batch = img_batch.float().cuda()
        B, T, C, H, W = img_batch.shape
        true_labels = true_labels.long().cuda()

        # forward
        pred_out = model(img_batch, return_dict=True, labels=true_labels)  # True: return dict; true_labels are passed in
        logits5 = pred_out['pred']       # [5, B, 2] (0=total branch, 1-4=component branches)
        attn_fcg = pred_out['fcg_attn']  # four [B*T, 4, 576] component attention maps, one per FCG2 block
        pta_loss = pred_out['pta_loss']  # scalar PTA contrastive loss computed inside the model
        aux_scores = pred_out['aux_scores']   # list: four [B*T, 4, 576] aux-query mask scores used by the orthogonality loss
        aux_logits = pred_out['aux_logits']   # [B, 2] auxiliary branch classification output


        # ===== loss =====
        if component_masks is not None and 'loc_frac' in component_masks[0]:
            loc_frac = torch.from_numpy(
                np.stack([m['loc_frac'] for m in component_masks])
            ).float().to(true_labels.device)          # [B*T, 24, 24]

            loc_valid = torch.tensor(
                [m['loc_valid'] for m in component_masks],
                dtype=torch.float32, device=true_labels.device
            )                                          # [B*T]

            # each aux query predicts the whole mask
            mask_q_loss = compute_query_mask_loss(
                pred_out['mask_logits'], loc_frac, loc_valid)

            # aggregated M_loc also predicts the whole mask
            loc_loss = compute_loc_loss(
                pred_out['M_loc'], loc_frac, loc_valid)

            # patch-level anomaly map
            patch_map_loss = compute_patch_map_loss(
                pred_out['patch_logits'],
                loc_frac.view(B * T, -1),             # [M,576]
                loc_valid)

            # localization-weighted classification
            loc_cls_loss = criterion(pred_out['loc_logits'], true_labels)

            # encourage aux softmax attention to stay inside the mask (fake frames only)
            aux_align_loss = compute_aux_align_loss(
                aux_scores[-1], loc_frac, loc_valid)
        else:
            mask_q_loss = logits5.new_zeros(())
            loc_loss = logits5.new_zeros(())
            patch_map_loss = logits5.new_zeros(())
            loc_cls_loss = logits5.new_zeros(())
            aux_align_loss = logits5.new_zeros(())

        optimizer.zero_grad()

        # cls loss
        # compute component classification loss (cls loss)
        # FocalLoss for each of the 5 branches, then weighted average (total branch x2)
        cls_loss = sum(BRANCH_W[k] * criterion(logits5[k], true_labels)
                       for k in range(logits5.shape[0])) / sum(BRANCH_W)

        # fcg loss
        if component_masks is not None:
            fcg_loss = sum(compute_fcg_mask_loss(a, component_masks)
                           for a in attn_fcg) / len(attn_fcg)  # average over 4 blocks
        else:
            fcg_loss = 0.0

        # other loss
        orth_loss = compute_orth_loss([aux_scores[-1]])

        # aux_cls_loss
        aux_cls_loss = criterion(aux_logits, true_labels)

        train_loss = (LAMBDA_CLS * cls_loss
                      + LAMBDA_FCG * fcg_loss
                      + LAMBDA_PTA * pta_loss
                      + LAMBDA_ORTH * orth_loss
                      + LAMBDA_AUX_CLS * aux_cls_loss
                      + LAMBDA_LOC * loc_loss
                      + LAMBDA_MASK_Q * mask_q_loss
                      + LAMBDA_PATCH_MAP * patch_map_loss
                      + LAMBDA_LOC_CLS * loc_cls_loss
                      + LAMBDA_AUX_ALIGN * aux_align_loss)


        _w = logits5.new_tensor(BRANCH_W).view(-1, 1, 1)
        log_probs = (F.softmax(logits5, dim=-1) * _w).sum(dim=0) / _w.sum()  # [B, 2]
        res_probs = torch.argmax(log_probs, dim=-1)

        # compute video-level acc/AUC for each prediction branch
        with torch.no_grad():
            p_aux = F.softmax(aux_logits, dim=-1)          # [B,2]
            p_loc = F.softmax(pred_out['loc_logits'], dim=-1)  # [B,2]
            aux_w = max(0.0, 1.0 - FUSION_ALPHA - FUSION_LOC)
            p_fused = (FUSION_ALPHA * log_probs
                       + aux_w * p_aux
                       + FUSION_LOC * p_loc)

            res_aux = torch.argmax(p_aux, dim=-1)
            res_loc = torch.argmax(p_loc, dim=-1)
            res_fused = torch.argmax(p_fused, dim=-1)

            total_accu_aux += float((res_aux == true_labels).float().mean())
            total_accu_loc += float((res_loc == true_labels).float().mean())
            total_accu_fused += float((res_fused == true_labels).float().mean())

            train_metrics_aux.roc.pred_proba.extend(p_aux[:, 1].cpu().tolist())
            train_metrics_aux.roc.gt.extend(true_labels.cpu().tolist())
            train_metrics_loc.roc.pred_proba.extend(p_loc[:, 1].cpu().tolist())
            train_metrics_loc.roc.gt.extend(true_labels.cpu().tolist())
            train_metrics_fused.roc.pred_proba.extend(p_fused[:, 1].cpu().tolist())
            train_metrics_fused.roc.gt.extend(true_labels.cpu().tolist())

        train_metrics.roc.pred_proba.extend(log_probs[:, 0].detach().cpu().tolist())
        train_metrics.roc.gt.extend((1 - true_labels).detach().cpu().tolist())

        summation = torch.sum(res_probs == true_labels)
        accu = summation / true_labels.shape[0]
        # accumulate training loss and accuracy
        total_accu += accu
        total_loss += cls_loss.item()
        total_fcg  += float(fcg_loss)
        total_pta  += float(pta_loss)
        total_orth += float(orth_loss)
        total_aux  += float(aux_cls_loss)
        total_loc  += float(loc_loss)
        total_mask_q += float(mask_q_loss)
        total_patch_map += float(patch_map_loss)
        total_loc_cls += float(loc_cls_loss)
        total_aux_align += float(aux_align_loss)
        total_train += train_loss.item()


        train_loss.backward()
        optimizer.step()

        ## Record training metrics
        if tot_iter % hparams['display_step'] == 0:
            avg_loss = total_loss / hparams['display_step']
            avg_accu = total_accu / hparams['display_step']
            avg_fcg = total_fcg / hparams['display_step']
            avg_pta  = total_pta / hparams['display_step']
            avg_train = total_train / hparams['display_step']

            # training-set cumulative AUC (with a guard for tot_iter=0)
            _gt = train_metrics.roc.gt
            if len(_gt) > 1 and 0 < sum(_gt) < len(_gt):
                train_metrics.roc.eval()
                train_auc = train_metrics.roc.auc_proba
            else:
                train_auc = float('nan')
            train_auc_main = train_auc

            def _metric_auc(metric):
                gt = metric.roc.gt
                if len(gt) > 1 and 0 < sum(gt) < len(gt):
                    metric.roc.eval()
                    return float(metric.roc.auc_proba)
                return float('nan')

            train_auc_aux = _metric_auc(train_metrics_aux)
            train_auc_loc = _metric_auc(train_metrics_loc)
            train_auc_fused = _metric_auc(train_metrics_fused)

            avg_accu_aux = total_accu_aux / hparams['display_step']
            avg_accu_loc = total_accu_loc / hparams['display_step']
            avg_accu_fused = total_accu_fused / hparams['display_step']

            train_logging(
                'loss/train_cls',
                writer, logger, epoch, saver, tot_iter,
                avg_loss,
                avg_accu,
                lr_scheduler
            )
            writer.add_scalar('Metrics/Train_Accuracy', avg_accu, tot_iter)
            writer.add_scalar('Metrics/Train_AUC', train_auc, tot_iter)
            writer.add_scalar('Metrics/Train_Accuracy_main', avg_accu, tot_iter)
            writer.add_scalar('Metrics/Train_Accuracy_aux', avg_accu_aux, tot_iter)
            writer.add_scalar('Metrics/Train_Accuracy_loc', avg_accu_loc, tot_iter)
            writer.add_scalar('Metrics/Train_Accuracy_fused', avg_accu_fused, tot_iter)
            writer.add_scalar('Metrics/Train_AUC_main', train_auc_main, tot_iter)
            writer.add_scalar('Metrics/Train_AUC_aux', train_auc_aux, tot_iter)
            writer.add_scalar('Metrics/Train_AUC_loc', train_auc_loc, tot_iter)
            writer.add_scalar('Metrics/Train_AUC_fused', train_auc_fused, tot_iter)
            writer.add_scalar('loss/train_fcg', avg_fcg, tot_iter)
            writer.add_scalar('loss/train_pta', avg_pta, tot_iter)
            writer.add_scalar('loss/train_total', avg_train, tot_iter)

            avg_orth = total_orth / hparams['display_step']
            avg_aux = total_aux / hparams['display_step']
            avg_loc = total_loc / hparams['display_step']
            avg_mask_q = total_mask_q / hparams['display_step']
            avg_patch_map = total_patch_map / hparams['display_step']
            avg_loc_cls = total_loc_cls / hparams['display_step']
            avg_aux_align = total_aux_align / hparams['display_step']
            writer.add_scalar('loss/train_loc', avg_loc, tot_iter)
            writer.add_scalar('loss/train_mask_q', avg_mask_q, tot_iter)
            writer.add_scalar('loss/train_patch_map', avg_patch_map, tot_iter)
            writer.add_scalar('loss/train_loc_cls', avg_loc_cls, tot_iter)
            writer.add_scalar('loss/train_aux_align', avg_aux_align, tot_iter)
            _w = (LAMBDA_CLS * avg_loss + LAMBDA_FCG * avg_fcg
                  + LAMBDA_PTA * avg_pta + LAMBDA_ORTH * avg_orth
                  + LAMBDA_AUX_CLS * avg_aux + LAMBDA_LOC * avg_loc
                  + LAMBDA_MASK_Q * avg_mask_q
                  + LAMBDA_PATCH_MAP * avg_patch_map
                  + LAMBDA_LOC_CLS * avg_loc_cls
                  + LAMBDA_AUX_ALIGN * avg_aux_align + 1e-8)
            logger.info(f'[iter {tot_iter}] cls={avg_loss:.4f}({LAMBDA_CLS * avg_loss / _w:.0%})  '
                        f'fcg={avg_fcg:.4f}({LAMBDA_FCG * avg_fcg / _w:.0%})  '
                        f'pta={avg_pta:.4f}({LAMBDA_PTA * avg_pta / _w:.0%})  '
                        f'orth={avg_orth:.4f}({LAMBDA_ORTH * avg_orth / _w:.0%})  '
                        f'aux={avg_aux:.4f}({LAMBDA_AUX_CLS * avg_aux / _w:.0%})  '
                        f'loc={avg_loc:.4f}({LAMBDA_LOC * avg_loc / _w:.0%})  '
                        f'mask_q={avg_mask_q:.4f}({LAMBDA_MASK_Q * avg_mask_q / _w:.0%})  '
                        f'patch_map={avg_patch_map:.4f}({LAMBDA_PATCH_MAP * avg_patch_map / _w:.0%})  '
                        f'loc_cls={avg_loc_cls:.4f}({LAMBDA_LOC_CLS * avg_loc_cls / _w:.0%})  '
                        f'aux_align={avg_aux_align:.4f}({LAMBDA_AUX_ALIGN * avg_aux_align / _w:.0%})')

            print(f'iter {tot_iter:6d} | cls {avg_loss:.4f} | fcg {avg_fcg:.4f} '
                  f'| pta {avg_pta:.4f}', flush=True)
            print(f'  train video acc main/aux/loc/fused: '
                  f'{avg_accu:.3f}/{avg_accu_aux:.3f}/'
                  f'{avg_accu_loc:.3f}/{avg_accu_fused:.3f}', flush=True)
            print(f'  train video auc main/aux/loc/fused: '
                  f'{train_auc_main:.4f}/{train_auc_aux:.4f}/'
                  f'{train_auc_loc:.4f}/{train_auc_fused:.4f}', flush=True)
            logger.info(
                f'[iter {tot_iter}] train video acc main/aux/loc/fused='
                f'{avg_accu:.4f}/{avg_accu_aux:.4f}/'
                f'{avg_accu_loc:.4f}/{avg_accu_fused:.4f}  '
                f'train video auc main/aux/loc/fused='
                f'{train_auc_main:.4f}/{train_auc_aux:.4f}/'
                f'{train_auc_loc:.4f}/{train_auc_fused:.4f}'
            )

            total_loss = 0
            total_accu = 0
            total_accu_aux = 0.0
            total_accu_loc = 0.0
            total_accu_fused = 0.0
            total_fcg = 0
            total_pta = 0
            total_train = 0
            total_orth = 0
            total_aux = 0
            total_loc = 0
            total_mask_q = 0
            total_patch_map = 0
            total_loc_cls = 0
            total_aux_align = 0

        tot_iter += 1


        # val
        if (tot_iter + 1) % hparams['valid_step'] == 0:
            model.eval()
            with torch.no_grad():
                frame_metrics = Metrics()
                v_cls = v_fcg = v_pta = v_tot = v_orth = v_aux = v_loc = 0.0
                v_mask_q = v_patch_map = v_loc_cls = v_aux_align = 0.0
                n_val = 0

                val_scores_aux, val_scores_fused = [], []
                val_scores_loc = []
                val_labels_list = []
                for idx, (val_img_batch, val_true_labels, img_ids, component_masks) in enumerate(val_generator, 1):
                    if (idx % 100 == 0):
                        print("idx: ", idx)
                        print("val_img_batch: ", val_img_batch.shape)
                        print("val_true_labels: ", val_true_labels.shape)
                    B, T, C, H, W = val_img_batch.shape
                    val_img_batch = val_img_batch.float().cuda()
                    val_true_labels = val_true_labels.long().cuda()

                    val_out = model(val_img_batch, return_dict=True, labels=val_true_labels)
                    logits5_val = val_out['pred']

                    val_loss = sum(BRANCH_W[k] * criterion(logits5_val[k], val_true_labels)
                                   for k in range(logits5_val.shape[0])) / sum(BRANCH_W)

                    if component_masks is not None:
                        val_fcg_loss = sum(compute_fcg_mask_loss(a, component_masks)
                                           for a in val_out['fcg_attn']) / len(val_out['fcg_attn'])

                    else:
                        val_fcg_loss = 0.0
                    val_pta_loss = val_out['pta_loss']
                    val_total_loss = (LAMBDA_CLS * val_loss
                                      + LAMBDA_FCG * val_fcg_loss
                                      + LAMBDA_PTA * val_pta_loss)

                    val_aux_logits = val_out['aux_logits']
                    val_aux_loss = criterion(val_aux_logits, val_true_labels)
                    val_orth = compute_orth_loss([val_out['aux_scores'][-1]])
                    v_orth += float(val_orth)
                    v_aux += float(val_aux_loss)

                    if component_masks is not None and 'loc_frac' in component_masks[0]:
                        val_loc_frac = torch.from_numpy(
                            np.stack([m['loc_frac'] for m in component_masks])
                        ).float().to(val_true_labels.device)      # [B*T, 24, 24]
                        val_loc_valid = torch.tensor(
                            [m['loc_valid'] for m in component_masks],
                            dtype=torch.float32, device=val_true_labels.device
                        )                                          # [B*T]

                        val_mask_q_loss = compute_query_mask_loss(
                            val_out['mask_logits'], val_loc_frac, val_loc_valid)
                        val_loc_loss = compute_loc_loss(
                            val_out['M_loc'], val_loc_frac, val_loc_valid)
                        val_patch_map_loss = compute_patch_map_loss(
                            val_out['patch_logits'],
                            val_loc_frac.view(B * T, -1),
                            val_loc_valid)
                        val_loc_cls_loss = criterion(
                            val_out['loc_logits'], val_true_labels)
                        val_aux_align_loss = compute_aux_align_loss(
                            val_out['aux_scores'][-1],
                            val_loc_frac, val_loc_valid)
                    else:
                        val_mask_q_loss = logits5_val.new_zeros(())
                        val_loc_loss = logits5_val.new_zeros(())
                        val_patch_map_loss = logits5_val.new_zeros(())
                        val_loc_cls_loss = logits5_val.new_zeros(())
                        val_aux_align_loss = logits5_val.new_zeros(())

                    v_mask_q += float(val_mask_q_loss)
                    v_loc += float(val_loc_loss)
                    v_patch_map += float(val_patch_map_loss)
                    v_loc_cls += float(val_loc_cls_loss)
                    v_aux_align += float(val_aux_align_loss)

                    v_cls += val_loss.item()
                    v_fcg += float(val_fcg_loss)
                    v_pta += float(val_pta_loss)
                    v_tot += float(val_total_loss)
                    n_val += 1

                    _wv = logits5_val.new_tensor(BRANCH_W).view(-1, 1, 1)
                    val_log_probs = (F.softmax(logits5_val, dim=-1) * _wv).sum(dim=0) / _wv.sum()
                    val_res = torch.argmax(val_log_probs, dim=-1)

                    _, val_p_aux, val_p_loc, val_p_fused = fuse_probs(
                        val_log_probs, val_aux_logits, FUSION_ALPHA,
                        loc_logits=val_out['loc_logits'], loc_w=FUSION_LOC)
                    val_scores_aux.extend(val_p_aux[:, 1].cpu().tolist())
                    val_scores_loc.extend(val_p_loc[:, 1].cpu().tolist())
                    val_scores_fused.extend(val_p_fused[:, 1].cpu().tolist())
                    val_labels_list.extend(val_true_labels.cpu().tolist())


                    frame_matching_num = (val_res == val_true_labels).sum().item()
                    frame_samples = B

                    frame_metrics.roc.predictions.extend(val_res.tolist())
                    frame_metrics.roc.pred_proba.extend(val_log_probs[:, 0].tolist())

                    frame_fixed_labels = 1 - val_true_labels
                    frame_metrics.roc.gt.extend(frame_fixed_labels.tolist())
                    frame_metrics.update(frame_matching_num, val_loss.item(), frame_samples)


            ## Setting the model back to train mode
            model.train()
            video_val_loss = frame_metrics.get_avg_loss()
            frame_metrics.roc.eval()
            frame_metrics.roc.get_average_precision()
            lr_scheduler.step(video_val_loss)

            val_auc = frame_metrics.roc.auc_proba
            val_ap = frame_metrics.roc.ap

            def _safe_auc(y, p):
                return (float(roc_auc_score(y, p))
                        if len(set(y)) >= 2 else float('nan'))

            val_auc_main = val_auc
            val_auc_aux = _safe_auc(val_labels_list, val_scores_aux)
            val_auc_loc = _safe_auc(val_labels_list, val_scores_loc)
            val_auc_fused = _safe_auc(val_labels_list, val_scores_fused)

            val_acc_main = frame_metrics.get_acc()
            val_acc_aux = _safe_acc(val_labels_list, val_scores_aux)
            val_acc_loc = _safe_acc(val_labels_list, val_scores_loc)
            val_acc_fused = _safe_acc(val_labels_list, val_scores_fused)

            if n_val > 0:
                v_cls /= n_val
                v_fcg /= n_val
                v_pta /= n_val
                v_tot /= n_val
                v_orth /= n_val
                v_aux /= n_val
                v_loc /= n_val
                v_mask_q /= n_val
                v_patch_map /= n_val
                v_loc_cls /= n_val
                v_aux_align /= n_val

            writer.add_scalar('Metrics/Val_Accuracy', frame_metrics.get_acc(), tot_iter)  # new
            writer.add_scalar('Metrics/Val_Accuracy_main', val_acc_main, tot_iter)
            writer.add_scalar('Metrics/Val_Accuracy_aux', val_acc_aux, tot_iter)
            writer.add_scalar('Metrics/Val_Accuracy_loc', val_acc_loc, tot_iter)
            writer.add_scalar('Metrics/Val_Accuracy_fused', val_acc_fused, tot_iter)
            writer.add_scalar('Metrics/Val_AUC', val_auc, tot_iter)
            writer.add_scalar('Metrics/Val_AUC_main', val_auc_main, tot_iter)
            writer.add_scalar('Metrics/Val_AUC_aux', val_auc_aux, tot_iter)
            writer.add_scalar('Metrics/Val_AUC_loc', val_auc_loc, tot_iter)
            writer.add_scalar('Metrics/Val_AUC_fused', val_auc_fused, tot_iter)
            writer.add_scalar('Metrics/Val_AP', val_ap, tot_iter)
            # ---------------------------------------------
            writer.add_scalar('loss/val_cls', v_cls, tot_iter)
            writer.add_scalar('loss/val_fcg', v_fcg, tot_iter)
            writer.add_scalar('loss/val_pta', v_pta, tot_iter)
            writer.add_scalar('loss/val_orth', v_orth, tot_iter)
            writer.add_scalar('loss/val_aux', v_aux, tot_iter)
            writer.add_scalar('loss/val_loc', v_loc, tot_iter)
            writer.add_scalar('loss/val_mask_q', v_mask_q, tot_iter)
            writer.add_scalar('loss/val_patch_map', v_patch_map, tot_iter)
            writer.add_scalar('loss/val_loc_cls', v_loc_cls, tot_iter)
            writer.add_scalar('loss/val_aux_align', v_aux_align, tot_iter)
            writer.add_scalar('loss/val_total', v_tot, tot_iter)

            logger.info(f'Val loss: {video_val_loss}')
            logger.info(f'Val acc main: {frame_metrics.get_acc():.4f}')
            logger.info(f'Val auc main: {frame_metrics.roc.auc_proba}')
            logger.info(f'Val ap main:  {frame_metrics.roc.ap}')
            logger.info(
                f'Val video acc main/aux/loc/fused: '
                f'{val_acc_main:.4f} / {val_acc_aux:.4f} / '
                f'{val_acc_loc:.4f} / {val_acc_fused:.4f}'
            )
            logger.info(
                f'Val video auc main/aux/loc/fused: '
                f'{val_auc_main:.4f} / {val_auc_aux:.4f} / '
                f'{val_auc_loc:.4f} / {val_auc_fused:.4f}'
            )
            print(
                f'Val video acc main/aux/loc/fused: '
                f'{val_acc_main:.4f}/{val_acc_aux:.4f}/'
                f'{val_acc_loc:.4f}/{val_acc_fused:.4f} | '
                f'Val video auc main/aux/loc/fused: '
                f'{val_auc_main:.4f}/{val_auc_aux:.4f}/'
                f'{val_auc_loc:.4f}/{val_auc_fused:.4f}',
                flush=True
            )
            logger.info(
                f'Val cls/fcg/pta/orth/aux/loc/mask_q/patch_map/loc_cls/aux_align/total: '
                f'{v_cls:.4f} / {v_fcg:.4f} / {v_pta:.4f} / '
                f'{v_orth:.4f} / {v_aux:.4f} / {v_loc:.4f} / '
                f'{v_mask_q:.4f} / {v_patch_map:.4f} / {v_loc_cls:.4f} / '
                f'{v_aux_align:.4f} / {v_tot:.4f}'
            )
            logger.info(f'Patience: {lr_scheduler.num_bad_epochs} / {patience}')

            ## Save model
            # force save if AUC > 0.93
            if frame_metrics.roc.auc_proba > 0.93:
                saver.save_model(epoch,tot_iter,total_loss,before_train,force_saving=True)
                print("AUC > 0.93, forcing save")

            ## Select best_val_auc.pth by fused AUC
            if val_auc_fused > best_val_auc:
                best_val_auc = val_auc_fused
                best_path = os.path.join(model_path, 'best_val_auc.pth')
                torch.save({'epoch': epoch,
                            'model_state_dict': model.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(),
                            'iter': tot_iter,
                            'scheduler': lr_scheduler,
                            'val_loss': video_val_loss,
                            'val_auc': val_auc_fused,
                            'val_auc_main': val_auc_main,
                            'val_auc_aux': val_auc_aux,
                            'val_auc_loc': val_auc_loc,
                            'fusion_alpha': FUSION_ALPHA,
                            'fusion_loc': FUSION_LOC},
                           best_path)
                print(f'>>> New best fused val AUC {val_auc_fused:.4f}, saved to {best_path}')

            # CDF test: video-level AUC for main/aux/loc/fused
            test_res = evaluate_cdf(
                model, test_generator, device, BRANCH_W,
                FUSION_ALPHA, FUSION_LOC)

            test_auc, test_clip_auc, test_video_acc, test_clip_acc, \
                n_test_videos, n_test_clips = test_res['fused']
            test_auc_main = test_res['main'][0]
            test_auc_aux = test_res['aux'][0]
            test_auc_loc = test_res['loc'][0]
            test_acc_main = test_res['main'][2]
            test_acc_aux = test_res['aux'][2]
            test_acc_loc = test_res['loc'][2]

            writer.add_scalar('Metrics/Test_CDF_AUC_fused', test_auc, tot_iter)
            writer.add_scalar('Metrics/Test_CDF_AUC_main', test_auc_main, tot_iter)
            writer.add_scalar('Metrics/Test_CDF_AUC_aux', test_auc_aux, tot_iter)
            writer.add_scalar('Metrics/Test_CDF_AUC_loc', test_auc_loc, tot_iter)
            writer.add_scalar('Metrics/Test_CDF_Acc_main', test_acc_main, tot_iter)
            writer.add_scalar('Metrics/Test_CDF_Acc_aux', test_acc_aux, tot_iter)
            writer.add_scalar('Metrics/Test_CDF_Acc_loc', test_acc_loc, tot_iter)
            writer.add_scalar('Metrics/Test_CDF_Acc_fused', test_video_acc, tot_iter)
            writer.add_scalar('Metrics/Test_CDF_ClipAUC_fused', test_clip_auc, tot_iter)

            logger.info(
                f'CDF test video acc main/aux/loc/fused: '
                f'{test_acc_main:.4f} / {test_acc_aux:.4f} / '
                f'{test_acc_loc:.4f} / {test_video_acc:.4f}'
            )
            logger.info(
                f'CDF test video auc main/aux/loc/fused: '
                f'{test_auc_main:.4f} / {test_auc_aux:.4f} / '
                f'{test_auc_loc:.4f} / {test_auc:.4f} | '
                f'clip AUC fused: {test_clip_auc:.4f} | '
                f'clip acc fused: {test_clip_acc:.4f} | '
                f'videos: {n_test_videos} | clips: {n_test_clips}'
            )
            print(
                f'CDF test video acc main/aux/loc/fused: '
                f'{test_acc_main:.4f}/{test_acc_aux:.4f}/'
                f'{test_acc_loc:.4f}/{test_video_acc:.4f} | '
                f'CDF test video auc main/aux/loc/fused: '
                f'{test_auc_main:.4f}/{test_auc_aux:.4f}/'
                f'{test_auc_loc:.4f}/{test_auc:.4f}',
                flush=True
            )

            # Select best_test_auc.pth by fused CDF video AUC
            if test_auc > best_test_auc:
                best_test_auc = test_auc
                test_path = os.path.join(model_path, 'best_test_auc.pth')
                torch.save({'epoch': epoch,
                            'model_state_dict': model.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(),
                            'iter': tot_iter,
                            'scheduler': lr_scheduler,
                            'val_loss': video_val_loss,
                            'val_auc': val_auc_fused,
                            'val_auc_main': val_auc_main,
                            'val_auc_aux': val_auc_aux,
                            'test_auc': test_auc,
                            'test_auc_main': test_auc_main,
                            'test_auc_aux': test_auc_aux,
                            'test_auc_loc': test_auc_loc,
                            'test_acc_main': test_acc_main,
                            'test_acc_aux': test_acc_aux,
                            'test_acc_loc': test_acc_loc,
                            'test_acc_fused': test_video_acc,
                            'fusion_alpha': FUSION_ALPHA},
                           test_path)
                print(f'>>> New best fused CDF test AUC {test_auc:.4f}, saved to {test_path}')


    # save the model every save_epoch=2 epochs
    if epoch % hparams['save_epoch'] == 0:
        saver.save_model(epoch,tot_iter,total_loss,before_train,force_saving=True)
        print("Forcing save at the 2-epoch interval")