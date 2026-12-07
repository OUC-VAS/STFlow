import torch
from torch.utils.checkpoint import checkpoint

from .vision_encoder import CLIPVisionEncoder
from torch import nn
from torch.nn import functional as F
from typing import Optional


### Space Adapter
class SpaceAdapter(nn.Module):
    def __init__(self, D_in=1024, d=256, heads=8, n_comp=4, n_aux=4,
                 inject_depths=(6, 12, 18, 23), gamma=1.0):
        super().__init__()

        self.inject_depths = inject_depths
        self.gamma = gamma

        self.in_proj = nn.Linear(D_in, d)  # 1024 -> 256

        self.inject1 = nn.Linear(D_in, d)
        self.inject2 = nn.Linear(D_in, d)
        self.inject3 = nn.Linear(D_in, d)

        # 4 transformer block
        self.block0 = nn.TransformerEncoderLayer(
            d_model=d, nhead=heads, dim_feedforward=2*d,
            dropout=0.1, batch_first=True, norm_first=True
        )
        self.block1 = nn.TransformerEncoderLayer(
            d_model=d, nhead=heads, dim_feedforward=2*d,
            dropout=0.1, batch_first=True, norm_first=True
        )
        self.block2 = nn.TransformerEncoderLayer(
            d_model=d, nhead=heads, dim_feedforward=2*d,
            dropout=0.1, batch_first=True, norm_first=True
        )
        self.block3 = nn.TransformerEncoderLayer(
            d_model=d, nhead=heads, dim_feedforward=2*d,
            dropout=0.1, batch_first=True, norm_first=True
        )

        # init query
        self.queries = nn.Parameter(torch.randn(n_comp + n_aux, d) * 0.02)
        self.log_tau = nn.Parameter(torch.tensor(1.0))

        # forge query nums
        self.n_aux = n_aux

        self.mask_conv = nn.Conv2d(1, 1, kernel_size=1)
        nn.init.ones_(self.mask_conv.weight)
        nn.init.zeros_(self.mask_conv.bias)

        # com query
        self.q_proj0 = nn.Linear(d, d)
        self.k_proj0 = nn.Linear(d, d)
        self.q_proj1 = nn.Linear(d, d)
        self.k_proj1 = nn.Linear(d, d)
        self.q_proj2 = nn.Linear(d, d)
        self.k_proj2 = nn.Linear(d, d)
        self.q_proj3 = nn.Linear(d, d)
        self.k_proj3 = nn.Linear(d, d)

        # forge query
        self.k_bias_proj = nn.ModuleList([nn.Linear(d, d) for _ in range(4)])
        # loc
        self.k_loc_proj = nn.ModuleList([nn.Linear(d, d) for _ in range(4)])

        self.pix_gate = nn.Parameter(torch.zeros(1, 1, d))

    @staticmethod
    def _block_forward(blk, q, x):
        tok = torch.cat([q, x], dim=1)
        tok = blk(tok)
        return tok[:, :q.shape[1]], tok[:, q.shape[1]:]

    def init_state(self, patch_tokens):
        B_T = patch_tokens.shape[0]
        img = self.in_proj(patch_tokens)                     # [B*T, 576, d]
        q0 = self.queries.unsqueeze(0).expand(B_T, -1, -1)  # [B*T, 8, d]
        return q0, img

    def step(self, k, q, x, clip_feat=None):
        blk = (self.block0, self.block1, self.block2, self.block3)[k]
        qp = (self.q_proj0, self.q_proj1, self.q_proj2, self.q_proj3)[k]
        kp = (self.k_proj0, self.k_proj1, self.k_proj2, self.k_proj3)[k]

        if k < 3 and clip_feat is not None:
            inj = (self.inject1, self.inject2, self.inject3)[k]
            x = self.pix_gate * x + inj(clip_feat)

        if self.training:
            q, x = checkpoint(self._block_forward, blk, q, x,
                              use_reentrant=False)
        else:
            q, x = self._block_forward(blk, q, x)

        # comp attn
        s = torch.matmul(
            F.normalize(qp(q[:, :4]), dim=-1),
            F.normalize(kp(x), dim=-1).transpose(-2, -1)
        ) * self.log_tau.exp()
        Attn = F.softmax(s, dim=-1)

        s_aux = torch.matmul(
            F.normalize(qp(q[:, 4:]), dim=-1),
            F.normalize(self.k_bias_proj[k](x), dim=-1).transpose(-2, -1)
        ) * self.log_tau.exp()

        s_loc = torch.matmul(
            F.normalize(qp(q[:, 4:]), dim=-1),
            F.normalize(self.k_loc_proj[k](x), dim=-1).transpose(-2, -1)
        ) * self.log_tau.exp()

        AREA = Attn.new_tensor([9.6, 9.2, 10.7, 94.3]).view(1, 4, 1)
        w = (Attn * AREA ** self.gamma).sum(1)
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-12)

        return q, x, s, Attn, s_aux, s_loc, w



class SpaceMessageFlow(nn.Module):
    """
    SA Message Flow：Copy cls* q times, and inject the components of SpaceAdapter as attention bias into CLIP.
    """
    def __init__(
            self,
            clip_vision_encoder,
            n_comp=4,
            beta=1.0
    ):
        super().__init__()
        object.__setattr__(self, 'vm', clip_vision_encoder.model.vision_model)
        self.n_comp = n_comp
        self.beta = beta

    @property
    def num_layers(self):
        return len(self.vm.encoder.layers)  # 24

    # copy cls*
    def build_sequence(self, emb577):
        vm = self.vm
        cls = emb577[:, :1]
        x = torch.cat([
            cls.expand(-1, self.n_comp, -1),  # q cls*
            cls,  # cls
            emb577[:, 1:],  # 576 patch
        ], dim=1)
        return vm.pre_layrnorm(x)

    # norm
    def to_prior(self, s):
        p = s - s.mean(dim=-1, keepdim=True)
        p = p / (p.std(dim=-1, keepdim=True) + 1e-6)
        return p * self.beta

    # create mask matrix
    def build_attn_mask(self, prior):
        B, q, L = prior.shape
        S = q + 1 + L
        mask = prior.new_zeros(S, S)  # S*S all 0
        mask[:, :q] = -100
        mask[torch.arange(q), torch.arange(q)] = 0
        mask[:q, q] = -100
        mask = mask[None].expand(B, -1, -1).clone()
        mask[:, :q, q + 1:] = prior
        return mask.unsqueeze(1)  # [B, 1, S, S]

    # Transformer
    def spatial_forward(self, i, x, mask):
        return self.vm.encoder.layers[i](
            x, attention_mask=mask, causal_attention_mask=None
        )[0]

    def finalize(self, x):
        return self.vm.post_layernorm(x[:, :self.n_comp])


class PostClipProcess(nn.Module):
    def __init__(
            self,
            num_quires=4,
            embed_dim=1024,
            num_head=4,
            bottleneck=256,
            dropout=0.0
    ):
        super().__init__()
        self.num_quires = num_quires
        self.embed_dim = embed_dim
        self.bottleneck = bottleneck

        #
        self.frame_down = nn.Linear(embed_dim, bottleneck)
        self.frame_mha = nn.MultiheadAttention(
            embed_dim=bottleneck,
            num_heads=num_head,
            dropout=dropout,
            batch_first=True
        )
        self.frame_up = nn.Linear(bottleneck, embed_dim)
        self.frame_norm = nn.LayerNorm(embed_dim)

        # [B, 4, 1024] -> [B, 1, 1024]
        self.first_process = nn.Sequential(
            nn.Conv1d(num_quires, num_quires, 3, padding=1),  # 4->4
            nn.GroupNorm(1, num_quires),
            nn.ReLU(),
            nn.Conv1d(num_quires, 1, 3, padding=1),  # 4->1
        )

        # [B, 1024] -> [B, 2]
        self.second_process = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, embed_dim // 4),
            nn.ReLU(),
            nn.Linear(embed_dim // 4, 2)
        )

        self.comp_cls = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 2),
                nn.ReLU(),
                nn.Linear(embed_dim // 2, embed_dim // 4),
                nn.ReLU(),
                nn.Linear(embed_dim // 4, 2)
            )
            for _ in range(num_quires)      # = 4
        ])


    def forward(self, cls_q, B, T):
        BT, Q, D = cls_q.shape
        assert BT == B * T, f"B*T={BT} and B={B}, T={T} different"

        x = cls_q.view(B, T, Q, D)  # [B, T, Q, D]
        x = x.permute(0, 2, 1, 3).reshape(B * Q, T, D)  # [B*Q, T, D]

        h = self.frame_down(x)  # ★ [B*Q, T, 256]
        attn_out, _ = self.frame_mha(h, h, h)  # ★ [B*Q, T, 256]
        x = self.frame_norm(x + self.frame_up(attn_out))  # ★ [B*Q, T, D]

        x = x.mean(dim=1)  # [B*Q, D]
        x = x.view(B, Q, D)  # [B, Q, D]

        x_fused = self.first_process(x)  # [B, 1, D]
        x_fused = x_fused.squeeze(1)  # [B, D]

        logit_all = self.second_process(x_fused)  # [B, 2]

        logit_comp = [self.comp_cls[c](x[:, c]) for c in range(Q)]  # 4 [B, 2]

        return torch.stack([logit_all] + logit_comp, dim=0)  # [5, B, 2]



### TimeAdapter
class TimeAdapter(nn.Module):
    def __init__(self, D=1024, d=256, nhead=8, max_T=64,
                 dropout=0.0, zero_init_up=True, down_std=0.02):
        super().__init__()
        self.D = D
        self.d = d
        self.norm = nn.LayerNorm(D)
        self.down = nn.Linear(D, d)
        self.attn = nn.MultiheadAttention(d, nhead, batch_first=True, dropout=dropout)
        self.up = nn.Linear(d, D)

        # Time location encoding
        self.temporal_pos = nn.Parameter(torch.zeros(1, max_T, d))
        nn.init.trunc_normal_(self.temporal_pos, std=0.02)

        nn.init.trunc_normal_(self.down.weight, std=down_std)
        nn.init.zeros_(self.down.bias)
        if zero_init_up:
            nn.init.trunc_normal_(self.up.weight, std=1e-3)
            nn.init.zeros_(self.up.bias)

        else:
            nn.init.trunc_normal_(self.up.weight, std=down_std)
            nn.init.zeros_(self.up.bias)

    def forward(self, x, T):
        BT, S, D = x.shape
        B = BT // T

        # [B*T, N, D] -> [B*N, T, D]
        h = x.view(B, T, S, D).permute(0, 2, 1, 3).reshape(B * S, T, D)  # [B*S, T, D]

        # Down, Time Coding, Attention, Up
        h = self.norm(h)
        h = self.down(h)  # [B*S, T, d]
        h = h + self.temporal_pos[:, :T]
        h = self.attn(h, h, h)[0]
        h = self.up(h)   # [B*S, T, D]

        # [BT, N, D]
        return h.view(B, S, T, D).permute(0, 2, 1, 3).reshape(B * T, S, D)



class MoCoContrastive(nn.Module):
    """
    Sample contrastive loss of the MoCo-style queue
    Address the issue of imbalance in the quantity of true and false samples
    """

    def __init__(self, D=1024, hidden=256, proj_dim=128, queue_size=512, tau=0.1):
        super().__init__()

        self.proj = nn.Sequential(
            nn.Linear(D, hidden),  # 1024->256
            nn.ReLU(),
            nn.Linear(hidden, proj_dim),  # 256->128
        )
        self.tau = tau
        self.queue_size = queue_size  # queue length

        # queue
        self.register_buffer('queue',
                             F.normalize(torch.randn(queue_size, proj_dim), dim=-1),
                             persistent=False)
        self.register_buffer('queue_is_real',
                             torch.zeros(queue_size, dtype=torch.bool), persistent=False)
        self.register_buffer('queue_valid',
                             torch.zeros(queue_size, dtype=torch.bool), persistent=False)
        self.register_buffer('ptr', torch.zeros(1, dtype=torch.long), persistent=False)


    @torch.no_grad()
    def _enqueue(self, z, is_real):
        b = z.shape[0]
        if b >= self.queue_size:
            self.queue.copy_(z[-self.queue_size:])
            self.queue_is_real.copy_(is_real[-self.queue_size:])
            self.queue_valid.fill_(True)
            self.ptr[0] = 0
            return
        p = int(self.ptr[0])
        end = p + b
        if end <= self.queue_size:
            self.queue[p:end] = z
            self.queue_is_real[p:end] = is_real
            self.queue_valid[p:end] = True
        else:
            n1 = self.queue_size - p
            self.queue[p:] = z[:n1]
            self.queue_is_real[p:] = is_real[:n1]
            self.queue_valid[p:] = True
            self.queue[:b - n1] = z[n1:]
            self.queue_is_real[:b - n1] = is_real[n1:]
            self.queue_valid[:b - n1] = True
        self.ptr[0] = end % self.queue_size

    def forward(self, feats, labels):
        is_real = (labels == 0)
        z = F.normalize(self.proj(feats), dim=-1)
        b = z.shape[0]

        keys = torch.cat([z.detach(), self.queue], dim=0)
        k_real = torch.cat([is_real, self.queue_is_real], dim=0)
        k_valid = torch.cat([is_real.new_ones(b), self.queue_valid], dim=0)

        sim = z @ keys.t() / self.tau

        mask = torch.zeros_like(sim, dtype=torch.bool)
        mask[:, :b] = torch.eye(b, dtype=torch.bool, device=sim.device)
        mask |= ~k_valid.unsqueeze(0)
        sim = sim.masked_fill(mask, float('-inf'))

        log_all = torch.logsumexp(sim, dim=1)
        log_pos = torch.logsumexp(sim.masked_fill(~k_real.unsqueeze(0), float('-inf')), dim=1)
        valid = is_real & torch.isfinite(log_pos)

        if valid.sum() == 0:
            loss = feats.new_zeros(())
        else:
            loss = -(log_pos[valid] - log_all[valid]).mean()

        if self.training:
            self._enqueue(z.detach(), is_real)
        return loss



class STFlow(nn.Module):
    def __init__(
        self,
        clip_vision_encoder_name: str = "openai/clip-vit-large-patch14-336",
        clip_hidden_size: int = 1024,
        vision_dtype: torch.dtype = torch.float32,
        load_vision_encoder: bool = True,
    ):
        super(STFlow, self).__init__()

        ## load clip vision encoder
        if load_vision_encoder:
            self.clip_vision_encoder = CLIPVisionEncoder(clip_vision_encoder_name, dtype=vision_dtype)
        else:
            self.clip_vision_encoder = None


        ## SpaceAdapter
        self.fcg2 = SpaceAdapter()


        ## SAMessageFlow
        # 8 cls*：4 comp query, 4 forge query
        self.SAMessageFlow = SpaceMessageFlow(self.clip_vision_encoder, n_comp=8)


        ## TimeAdapter
        self.ta_layers = [3, 7, 11, 15, 19, 23]
        self.ta_index  = {l: k for k, l in enumerate(self.ta_layers)}
        self.pta = nn.ModuleList([
            TimeAdapter(D=1024, d=256, nhead=8, max_T=64, zero_init_up=True)
            for _ in self.ta_layers
        ])
        self.temporal_alpha = nn.Parameter(torch.tensor(0.1))


        # TimeAdapter Contrast Loss
        self.ta_contrast_layers = [3, 4, 5]
        self.pta_contrast = nn.ModuleDict({
            str(k): MoCoContrastive(D=1024, hidden=256, proj_dim=128,
                                    queue_size=512, tau=0.1)
            for k in self.ta_contrast_layers
        })


        # Classification Head
        # Pcom
        self.post_clip = PostClipProcess(num_quires=4, embed_dim=1024)
        # Pfor
        self.aux_post = PostClipProcess(num_quires=4, embed_dim=1024)

        # Ploc
        self.loc_head = nn.Sequential(
            nn.Conv2d(4, 4, kernel_size=3, padding=1),
            nn.GroupNorm(1, 4),
            nn.ReLU(),
            nn.Conv2d(4, 1, kernel_size=3, padding=1),
        )


        self.comp_bias_scale = nn.Parameter(torch.tensor(1.0))
        self.aux_bias_scale = nn.Parameter(torch.tensor(1.0))

        self.patch_head = nn.Sequential(
            nn.Linear(clip_hidden_size, 256),
            nn.GELU(),
            nn.Linear(256, 2),
        )

        self.loc_classifier = nn.Sequential(
            nn.Linear(clip_hidden_size, 512),
            nn.GELU(),
            nn.Linear(512, 2),
        )

        self.clip_hidden_size = clip_hidden_size
        self.vision_dtype = vision_dtype


    def forward(
        self,
        images: torch.tensor,
        return_dict: bool = True,
        labels: Optional[torch.tensor] = None,
    ):

        if images.dim() == 5:
            B ,T, C, H, W = images.shape
            images = images.view(B * T, C, H, W)
        else:
            B, C, H, W = images.shape
            T = 1

        new_embeds = images

        if new_embeds.dtype != self.vision_dtype:
            new_embeds = new_embeds.to(dtype=self.vision_dtype)
        device = next(self.clip_vision_encoder.parameters()).device
        new_embeds = new_embeds.to(device)

        with torch.no_grad():
            emb = self.clip_vision_encoder.model.vision_model.embeddings(
                new_embeds.to(self.clip_vision_encoder.model.device)
            )  # [B*T, 577, 1024]
        emb = emb.detach()

        GUIDE = self.SAMessageFlow
        INJECT = self.fcg2.inject_depths
        patch_from = GUIDE.n_comp + 1

        # [cls*, cls, patch]
        x = self.SAMessageFlow.build_sequence(emb)  # [B*T, 585, 1024]

        fcg_q, fcg_x = self.fcg2.init_state(emb[:, 1:, :])  # q0  img

        attn_list = []
        aux_scores = []
        loc_scores = []

        mask = self.SAMessageFlow.build_attn_mask(
            emb.new_zeros(emb.shape[0], self.SAMessageFlow.n_comp, 576)
        )

        ta_feats = {}
        for i in range(self.SAMessageFlow.num_layers):  # 24 layer
            if i in INJECT:  # SA (6, 12, 18)
                j = INJECT.index(i)
                fcg_q, fcg_x, s, Attn, s_aux, s_loc, w = self.fcg2.step(
                    j, fcg_q, fcg_x, clip_feat=x[:, patch_from:, :])
                attn_list.append(Attn)
                aux_scores.append(s_aux)
                loc_scores.append(s_loc)

                prior = torch.cat([
                    GUIDE.to_prior(s) * self.comp_bias_scale,
                    GUIDE.to_prior(s_aux) * self.aux_bias_scale,
                ], dim=1)  # prior: [B*T, 8, 576]

                mask = GUIDE.build_attn_mask(prior)

            x_in = x
            x_s = checkpoint(
                GUIDE.spatial_forward, i, x_in, mask,
                use_reentrant=False
            )
            k = self.ta_index.get(i, None)
            if k is not None:
                x_t = self.pta[k](x_in, T)
                scale = (x_s.norm(dim=-1, keepdim=True)
                         / (x_t.norm(dim=-1, keepdim=True) + 1e-6))
                x = x_s + self.temporal_alpha * scale * x_t
                if k in self.ta_contrast_layers:
                    ta_feats[k] = x_t.mean(dim=1).view(B, T, -1).mean(dim=1)  # [B, D]
            else:
                x = x_s

        n_aux = self.fcg2.n_aux
        s_loc_last = loc_scores[-1].view(B * T, n_aux, 24, 24)     # [M,4,24,24]
        mask_logits = self.fcg2.mask_conv(
            s_loc_last.reshape(B * T * n_aux, 1, 24, 24)
        ).view(B * T, n_aux, 24, 24)                              # [M,4,24,24]

        # 4 forge queries to 1 forge query
        M_loc = torch.sigmoid(self.loc_head(mask_logits))          # [M,1,24,24]

        patch_tokens = x[:, patch_from:, :]                 # [M,576,1024]
        patch_logits = self.patch_head(patch_tokens)        # [M,576,2]
        anomaly = F.softmax(patch_logits, dim=-1)[..., 1]   # [M,576]
        anomaly = anomaly.view(B * T, 24, 24)               # [M,24,24]

        attn_map = M_loc.squeeze(1) * anomaly               # [M,24,24]

        w = attn_map.flatten(1)                             # [M,576]
        pooled = (w.unsqueeze(-1) * patch_tokens).sum(dim=1)
        pooled = pooled / w.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        loc_logits = self.loc_classifier(pooled)            # [M,2]
        loc_logits = loc_logits.view(B, T, 2).mean(dim=1)   # [B,2]


        # [B*T, 8, 1024]
        cls_q = self.SAMessageFlow.finalize(x)

        # comp
        cls_comp = cls_q[:, :4]  # [B*T, 4, 1024]
        output = self.post_clip(cls_comp, B, T)  # [5, B, 2]

        # forge
        cls_aux = cls_q[:, 4:]  # [B*T, 4, 1024]
        aux_out = self.aux_post(cls_aux, B, T)  # [5, B, 2]
        aux_logits = aux_out[0]  # [B, 2]


        # TimeAdapter Contrast Loss
        if labels is not None and len(ta_feats) > 0:
            ta_loss = sum(self.pta_contrast[str(k)](f, labels)
                           for k, f in ta_feats.items())
            ta_loss = ta_loss / len(ta_feats)
        else:
            ta_loss = output.new_zeros(())

        ### return
        if return_dict:
            return {
                'pred': output,
                'fcg_attn': attn_list,
                'pta_loss': ta_loss,
                'aux_scores': aux_scores,
                'aux_logits': aux_logits,
                'mask_logits': mask_logits,
                'patch_logits': patch_logits,
                'loc_logits': loc_logits,
                'M_loc': M_loc
            }
        else:
            return output

    def assign_lr(self, module, lr, params_dict_list):
        trainable = [p for p in module.parameters() if p.requires_grad]
        if trainable:
            params_dict_list.append({
                'params': trainable,
                'lr': lr
            })

    def assign_lr_dict_list(self, lr=1e-3):
        params_dict_list = []

        # SpaceAdapter
        self.assign_lr(self.fcg2, lr, params_dict_list)

        # TimeAdapter
        self.assign_lr(self.pta, lr, params_dict_list)

        # TimeAdapter Contrast Loss
        self.assign_lr(self.pta_contrast, lr, params_dict_list)

        # classification head
        self.assign_lr(self.post_clip, lr, params_dict_list)
        self.assign_lr(self.aux_post, lr, params_dict_list)
        self.assign_lr(self.loc_head, lr, params_dict_list)
        self.assign_lr(self.patch_head, lr, params_dict_list)
        self.assign_lr(self.loc_classifier, lr, params_dict_list)

        params_dict_list.append({
            'params': [self.comp_bias_scale, self.aux_bias_scale],
            'lr': lr,
        })

        return params_dict_list


if __name__ == "__main__":    ## Model definition
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = STFlow(
        clip_vision_encoder_name="openai/clip-vit-large-patch14-336",
    )
    # Move the model to device
    model = model.to(device)
    model = torch.nn.DataParallel(model).to(device)