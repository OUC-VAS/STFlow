import os
import csv
import argparse
import numpy as np
import logging
import datetime
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from tqdm import tqdm
from dataset.mydataset import get_dataloader
from dataset.mydataset import DeepfakeVideoDataset
from sequence.models.STFlow.models.model import STFlow
from sequence.runjobs_utils import init_logger


## start time
starting_time = datetime.datetime.now()


## Deterministic training
_seed_id = 100
torch.backends.cudnn.deterministic = True
torch.manual_seed(_seed_id)


torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def parse_args():
    parser = argparse.ArgumentParser(description='Stage-1 STFlow video test')
    parser.add_argument(
        '--ckpt', type=str,
        default='/path/to/checkpoints/STFlow/best_test_auc.pth'
    )
    parser.add_argument(
        '--config', type=str, default='./config/test.yaml'
    )
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument(
        '--fusion-alpha', type=float, default=None
    )
    parser.add_argument(
        '--fusion-loc', type=float, default=None
    )
    parser.add_argument(
        '--out-csv', type=str, default=None,
        help='Result CSV path; default: ./result_<experiment>_<ckpt>_video.csv'
    )

    return parser.parse_args()

args = parse_args()


## Define experiment name and model output path
ckpt_path = os.path.abspath(os.path.expanduser(args.ckpt))
model_path = os.path.dirname(ckpt_path)
exp_name = os.path.basename(model_path)
ckpt_tag = os.path.splitext(os.path.basename(ckpt_path))[0]
os.makedirs(model_path, exist_ok=True)


# Fusion weights for the component branches
BRANCH_W = (2.0, 1.0, 1.0, 1.0, 1.0)


# logger for training
logger = init_logger(__name__)
logger.setLevel(logging.INFO)
out_handler = logging.FileHandler(filename=os.path.join(model_path, f'test_{ckpt_tag}.log'))
out_handler.setLevel(level=logging.INFO)
logger.addHandler(out_handler)


## Dataset configuration: define the dataset root and split file paths
def build_test_config(config_path):
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)

    def resolve_json_folder(folder, dataset_names):
        if os.path.isdir(folder):
            return folder
        for name in dataset_names:
            local = os.path.join('./dataset_json', name)
            if os.path.isdir(local):
                print(f'Warning: configured JSON directory does not exist: {folder}')
                print(f'   Using local directory instead: {local}')
                return local
        return folder

    if 'cdf_test_dataset' not in cfg:
        cfg['dataset_json_folder'] = resolve_json_folder(
            cfg['dataset_json_folder'], cfg['test_dataset'])
        return cfg

    test_cfg = dict(cfg)
    test_cfg['mode'] = 'test'
    test_cfg['test_dataset'] = cfg['cdf_test_dataset']
    test_cfg['dataset_json_folder'] = resolve_json_folder(
        cfg['cdf_test_json_folder'], cfg['cdf_test_dataset'])
    test_cfg['frame_num'] = dict(cfg['frame_num'])
    test_cfg['frame_num']['test'] = cfg.get(
        'cdf_test_frame_num', test_cfg['frame_num']['test'])
    test_cfg['hop'] = cfg.get('cdf_test_hop', 4)
    test_cfg['use_data_augmentation'] = False
    test_cfg['with_mask'] = False
    test_cfg['with_xray'] = False
    test_cfg['with_patch_labels'] = False
    return test_cfg


# dataset
config = build_test_config(args.config)
print(f'Test dataset: {config["test_dataset"]} | json: {config["dataset_json_folder"]}')
num_workers = args.num_workers
test_dataset = DeepfakeVideoDataset(config=config, mode='test', clip_vision_encoder_name='clip')
test_generator = get_dataloader(test_dataset, batch_size=args.batch_size, pin_memory=False, shuffle=False, drop_last=False, num_workers=num_workers)


## Model definition
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = STFlow(
    clip_vision_encoder_name="clip",
)
print("STFlow init ok")
llava_vision_tower = torch.load('./utils/weights/vision_tower.pth', weights_only=True)
vision_tower_dict = {}
for k, v in llava_vision_tower.items():
    vision_tower_dict[k.replace("vision_tower.", "")] = v
if model.clip_vision_encoder is not None:   
    model.clip_vision_encoder.model.load_state_dict(vision_tower_dict, strict=True)
    print('Load Llava Vision Tower.')

# logger.info(model)
# model = torch.nn.DataParallel(model)
model = model.cuda()
model.fcg2.gamma = 1.0


## Load weights
print('start test')
load_model_path = ckpt_path
logger.info(f'Loading weights from {load_model_path}...')
ckpt = torch.load(load_model_path, map_location='cpu', weights_only=False)
if isinstance(ckpt, dict):
    state_dict = ckpt.get('model_state_dict', ckpt)
else:
    state_dict = ckpt
model.load_state_dict(state_dict, strict=True)
print(f'Weights loaded successfully: {load_model_path}')

if isinstance(ckpt, dict):
    logger.info(
        'checkpoint: epoch=%s iter=%s test_auc(fused)=%s '
        'test_auc main/aux/loc=%s/%s/%s fusion_alpha=%s',
        ckpt.get('epoch'), ckpt.get('iter'), ckpt.get('test_auc'),
        ckpt.get('test_auc_main'), ckpt.get('test_auc_aux'),
        ckpt.get('test_auc_loc'), ckpt.get('fusion_alpha'))
    ckpt_fusion_alpha = ckpt.get('fusion_alpha', 0.4)
else:
    ckpt_fusion_alpha = 0.4

FUSION_ALPHA = args.fusion_alpha if args.fusion_alpha is not None else ckpt_fusion_alpha
FUSION_LOC = args.fusion_loc if args.fusion_loc is not None else 0.3
AUX_W = max(0.0, 1.0 - FUSION_ALPHA - FUSION_LOC)
print(f'Fusion weights main/aux/loc = {FUSION_ALPHA:.2f}/{AUX_W:.2f}/{FUSION_LOC:.2f}')


model.eval()
SCORE_KEYS = ('main', 'aux', 'loc', 'fused')
video_preds = {}
video_gts = {}
video_ids = []

def predict_probs(x):
    out = model(x, return_dict=True)

    logits5 = out['pred']  # [5, B, 2]
    _w = logits5.new_tensor(BRANCH_W).view(-1, 1, 1)
    p_main = (F.softmax(logits5, dim=-1) * _w).sum(dim=0) / _w.sum()
    p_aux = F.softmax(out['aux_logits'], dim=-1)
    p_loc = F.softmax(out['loc_logits'], dim=-1)
    p_fused = FUSION_ALPHA * p_main + AUX_W * p_aux + FUSION_LOC * p_loc

    return (p_main.detach(), p_aux.detach(),
            p_loc.detach(), p_fused.detach())


with torch.no_grad():
    for ib, (img_batch, true_labels, img_ids, _) in tqdm(
            enumerate(test_generator, 1), total=len(test_generator), desc='test'):
        original = img_batch.float().to(device)
        true_labels = true_labels.long().to(device)
        B = original.shape[0]

        p_main, p_aux, p_loc, p_fused = predict_probs(original)

        for b in range(B):
            video_id = os.path.dirname(img_ids[b])
            gt = (1 - true_labels[b]).item()

            if video_id not in video_preds:
                video_preds[video_id] = {k: [] for k in SCORE_KEYS}
                video_gts[video_id] = gt
                video_ids.append(video_id)

            video_preds[video_id]['main'].append(p_main[b, 0].item())
            video_preds[video_id]['aux'].append(p_aux[b, 0].item())
            video_preds[video_id]['loc'].append(p_loc[b, 0].item())
            video_preds[video_id]['fused'].append(p_fused[b, 0].item())


def aggregate_video_scores(preds):
    preds_sorted = sorted(preds)
    if len(preds_sorted) > 10:
        preds_sorted = preds_sorted[1:-1]
    return float(np.mean(preds_sorted))


video_scores = {k: [] for k in SCORE_KEYS}
gt_lst = []
for video_id in video_ids:
    gt_lst.append(video_gts[video_id])
    for k in SCORE_KEYS:
        video_scores[k].append(aggregate_video_scores(video_preds[video_id][k]))

from sklearn.metrics import roc_auc_score


def auc_of(scores):
    if len(set(gt_lst)) < 2:
        return float('nan')
    return float(roc_auc_score(gt_lst, scores))


def acc_at(scores, threshold):
    if not scores:
        return float('nan')
    correct = sum(1 for gt, p in zip(gt_lst, scores) if (p >= threshold) == (gt == 1))
    return correct / len(gt_lst)


def best_acc_of(scores):
    best_acc, best_thr = -1.0, 0.5
    for threshold in np.arange(0.0, 1.001, 0.001):
        acc = acc_at(scores, threshold)
        if acc > best_acc:
            best_acc, best_thr = acc, threshold
    return best_acc, best_thr


results = {}
for k in SCORE_KEYS:
    auc = auc_of(video_scores[k])
    acc_05 = acc_at(video_scores[k], 0.5)
    best_acc, best_thr = best_acc_of(video_scores[k])
    results[k] = {'auc': auc, 'acc': acc_05,
                  'best_acc': best_acc, 'best_thr': best_thr}
    print(f'[{k:5s}] Video AUC: {auc:.4f} | acc@0.5: {acc_05:.4f} | '
          f'best acc: {best_acc:.4f} (threshold={best_thr:.3f})')

num_clips = sum(len(v['fused']) for v in video_preds.values())
print(f'Number of videos: {len(video_ids)}, total clips: {num_clips}')


if args.out_csv:
    result_csv = args.out_csv
else:
    result_csv = f'./result_{exp_name}_{ckpt_tag}_video.csv'


with open(result_csv, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['video_id', 'ground_truth', 'prediction', 'num_clips',
                     'prediction_main', 'prediction_aux', 'prediction_loc'])
    for i, video_id in enumerate(video_ids):
        writer.writerow([
            video_id, gt_lst[i], video_scores['fused'][i],
            len(video_preds[video_id]['fused']),
            video_scores['main'][i], video_scores['aux'][i],
            video_scores['loc'][i],
        ])
logger.info(f'Results saved to {result_csv}')

for k in SCORE_KEYS:
    logger.info(f'Test Video-level [{k}] AUC-ROC: {results[k]["auc"]:.4f} | '
                f'acc@0.5: {results[k]["acc"]:.4f} | '
                f'best acc: {results[k]["best_acc"]:.4f} '
                f'(threshold={results[k]["best_thr"]:.3f})')