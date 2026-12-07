import torch
import torch.nn.functional as F
import numpy as np

def compute_fcg_loss(attn_fcg, P_last, component_masks, tau=0.07):
    """
    InfoNCE contrastive loss for FCG.
    Args:
        attn_fcg: [B*T, 4, 576] component attention from FCG
        P_last: [B*T, 576, 1024] patch tokens from the last layer
        component_masks: dict, four masks per sample (eye/nose/mouth/skin)
        tau: temperature
    Returns:
        L_fcg: scalar
    """
    B_total, _, N = attn_fcg.shape   # B_total = B*T; _ = 4 components (discarded); N = 576 patches
    D = P_last.shape[-1]

    losses = []  # loss values for each sample and component

    # iterate over frames
    for b in range(B_total):
        # compute the true feature phi_i for each of the 4 components
        mask = component_masks[b]    # mask for frame b
        phi = {}
        for i, name in enumerate(["eye", "nose", "mouth", "skin"]):
            indices = mask[name]  # patch indices for this component
            if len(indices) > 0:
                phi[name] = P_last[b, indices].mean(dim=0)  # [1024] mean feature of this component
            else:
                phi[name] = torch.zeros(D, device=P_last.device)

        # InfoNCE: for each query q_i, positive phi_i, negatives phi_j (j != i)
        for i, name_i in enumerate(["eye", "nose", "mouth", "skin"]):
            # q_i: FCG weighted feature for this component
            q_i = (attn_fcg[b, i].unsqueeze(-1) * P_last[b]).sum(dim=0)
            q_i = F.normalize(q_i, dim=-1)  # L2 normalization

            # similarity between the eye query and the true eye feature
            sim_pos = torch.dot(q_i, F.normalize(phi[name_i], dim=-1)) / tau
            # eye query
            sim_neg = torch.stack([
                torch.dot(q_i, F.normalize(phi[name_j], dim=-1)) / tau
                for j, name_j in enumerate(["eye", "nose", "mouth", "skin"]) if name_j != name_i
            ])

            loss_i = -torch.log(torch.exp(sim_pos) / (torch.exp(sim_pos) + torch.exp(sim_neg).sum()))
            losses.append(loss_i)

    return torch.stack(losses).mean()

def compute_fcg_mask_loss(attn_fcg, component_masks, names=("eye", "nose", "mouth", "skin"), eps=1e-30):
    """Directly supervise the attention distribution with the true 2D-FAN mask:
    target = uniform distribution over the component mask.

    attn_fcg: [M, 4, 576], M = B*T, each row is softmax-normalized
    component_masks: list of length M, each {eye/nose/mouth/skin: patch index array}
    WARNING: names order must match the 4 component query order in FCG.

    Returns cross-entropy normalized by ln(576), range [0.36, 1.0]:
        1.00  = completely uniform (nothing learned)      <- training start
        ~0.45 = perfect (each component covers its own mask)
    Two reasons for CE instead of InfoNCE:
      1) gradient = (p - t), still large when attention saturates to one-hot
         (InfoNCE collapses to 1e-19 when saturated)
      2) optimum is "cover the whole region", not "pick the patch most similar
         to the region mean" -> avoids donut artifacts
    """
    M, C, N = attn_fcg.shape  # B*T, 4, 576

    # tgt: target distribution [B*T, 4, 576], initialized to zero
    tgt   = torch.zeros(M, C, N, device=attn_fcg.device)
    # valid: validity flags [B*T, 4], initialized to zero
    valid = torch.zeros(M, C, device=attn_fcg.device)

    for b, mk in enumerate(component_masks):  # iterate over frames
        for i, name in enumerate(names):  # iterate over components
            idx = np.asarray(mk[name])  # patch indices for this frame and component
            if len(idx) == 0:          # occasionally empty after augmentation; skip instead of dividing by zero
                continue
            tgt[b, i, torch.as_tensor(idx, device=attn_fcg.device)] = 1.0 / len(idx)  # expected attention for frame b, component i, patch n
            valid[b, i] = 1.0
    ce = -(tgt * attn_fcg.clamp_min(eps).log()).sum(dim=-1)      # [M, C]
    return (ce * valid).sum() / valid.sum().clamp_min(1.0) / np.log(N)


def compute_orth_loss(aux_scores):
    """Orthogonality loss for auxiliary queries.

    aux_scores: list, each element [M, 4, 576]
                M = B*T, 4 = number of auxiliary queries, 576 = patches
    For each block:
      1) L2-normalize each query's 576-d mask;
      2) compute pairwise cosine similarity of the 4 queries -> [M, 4, 4];
      3) remove the diagonal (self-similarity), average abs of the remaining
         12 off-diagonal entries;
    Finally average over all blocks.

    Purpose: encourage the 4 auxiliary queries to learn different forgery cues
    instead of all looking at the same place.
    """
    total = 0.0
    n = 0
    for s in aux_scores:
        v = F.normalize(s, dim=-1)                          # [M, 4, 576]
        sim = torch.bmm(v, v.transpose(1, 2))    # [M, 4, 4]
        eye = torch.eye(sim.size(-1), device=sim.device,
                        dtype=sim.dtype).unsqueeze(0)       # [1, 4, 4]
        off_diag = sim * (1.0 - eye)                        # remove diagonal
        total = total + off_diag.abs().mean()
        n += 1
    return total / max(n, 1)


def compute_loc_loss(loc_prob, loc_frac, loc_valid):
    """mask_v2 localization loss: soft BCE + soft Dice.

    loc_prob: [M, 1, 24, 24] or [M, 24, 24], predicted M_loc (already sigmoid)
    loc_frac: [M, 24, 24] float32, mask_v2 frac (soft target 0~1)
    loc_valid: [M] float32, 1 = frame has mask_v2; 0 = real / no npz, skip
    """
    if loc_prob.dim() == 4:
        loc_prob = loc_prob.squeeze(1)          # [M, 24, 24]

    loc_prob = loc_prob.clamp(1e-6, 1.0 - 1e-6)

    # soft BCE: -(t*log(p) + (1-t)*log(1-p))
    bce = -(loc_frac * loc_prob.log()
            + (1.0 - loc_frac) * (1.0 - loc_prob).log()).mean(dim=(1, 2))

    # soft Dice
    inter = (loc_prob * loc_frac).sum(dim=(1, 2))
    dice = 1.0 - (2.0 * inter + 1.0) / (
        loc_prob.sum(dim=(1, 2)) + loc_frac.sum(dim=(1, 2)) + 1.0
    )

    per_frame = bce + dice
    valid = loc_valid.float()
    return (per_frame * valid).sum() / valid.sum().clamp_min(1.0)


def compute_query_mask_loss(mask_logits, mask_target, valid):
    """BCE + soft Dice for each aux query's whole-mask prediction.

    No boundary prediction: target is mask_v2 loc_frac (soft coverage of the whole mask).
    For real frames target is all zero and valid=1, so real is also supervised
    as "no forged region".

    mask_logits: [M, Q, 24, 24] raw logits
    mask_target: [M, 24, 24] soft mask 0~1
    valid: [M] 1=participate; 0=skip
    """
    # Expand target to every query; Dice's denominator must also count Q copies,
    # otherwise 2*inter sums the numerators of 4 queries while target.sum has only
    # 1 copy, making Dice negative when Q>1.
    target = mask_target.unsqueeze(1).expand_as(mask_logits)  # [M,Q,24,24]
    prob = torch.sigmoid(mask_logits)

    # BCE: computed for each query and pixel, then averaged over Q/H/W
    bce = F.binary_cross_entropy_with_logits(
        mask_logits, target,
        reduction='none').mean(dim=(1, 2, 3))           # [M]

    # soft Dice: overlap between each query's whole mask and target
    inter = (prob * target).sum(dim=(1, 2, 3))
    dice = 1.0 - (2.0 * inter + 1.0) / (
        prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1.0)

    per_frame = bce + dice
    return (per_frame * valid).sum() / valid.sum().clamp_min(1.0)


def compute_patch_map_loss(patch_logits, mask_target, valid):
    """BCE + soft Dice for the patch-level anomaly map.

    patch_logits: [M, 576, 2]
    mask_target: [M, 576] soft mask 0~1
    valid: [M]
    """
    logit = patch_logits[..., 1]                       # fake channel
    prob = torch.sigmoid(logit)

    bce = F.binary_cross_entropy_with_logits(
        logit, mask_target, reduction='none').mean(dim=-1)

    inter = (prob * mask_target).sum(dim=-1)
    dice = 1.0 - (2.0 * inter + 1.0) / (
        prob.sum(dim=-1) + mask_target.sum(dim=-1) + 1.0)

    per_frame = bce + dice
    return (per_frame * valid).sum() / valid.sum().clamp_min(1.0)


def compute_aux_align_loss(aux_scores, mask_target, valid):
    """Constrain the aux query softmax attention to lie inside the mask.

    Computed only for fake frames (mask_target must have non-zero area); real frames
    have no "forged region", so a zero mask cannot be used to require aux attention
    somewhere.

    aux_scores: [M, Q, 576] raw aux scores from the last block
    mask_target: [M, 24, 24] soft mask 0~1 (mask_v2 loc_frac)
    valid: [M] 1=participate; 0=skip
    """
    m = mask_target.flatten(1)                              # [M,576]
    has_mask = (m.sum(dim=-1) > 0).float()                  # fake and has mask
    target = m / m.sum(dim=-1, keepdim=True).clamp_min(1e-6)  # normalize into a distribution

    p = F.softmax(aux_scores, dim=-1)                       # [M,Q,576]
    inside = (p * target.unsqueeze(1)).sum(dim=-1).clamp_min(1e-6)

    # -log(attention mass inside mask): closer to 1 is better
    per_frame = -inside.log().mean(dim=-1)                  # [M]

    v = valid.float() * has_mask
    return (per_frame * v).sum() / v.sum().clamp_min(1.0)


