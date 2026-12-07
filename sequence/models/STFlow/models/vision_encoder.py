import torch
from einops import rearrange
import torch.nn.functional as F

from transformers import CLIPImageProcessor, CLIPVisionModel
from torch import nn


class CLIPVisionEncoder(nn.Module):
    def __init__(
        self,
        pretrained_model_name_or_path: str = "openai/clip-vit-large-patch14-336",
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.model = CLIPVisionModel.from_pretrained(pretrained_model_name_or_path)
        self.processor = CLIPImageProcessor.from_pretrained(pretrained_model_name_or_path)


        self.select_layer = -2
        self.hidden_size = self.model.config.hidden_size


        for p in self.model.parameters():
            p.requires_grad = False
        print('Freezing CLIP vision encoder.')


        self.dtype = dtype
        self.model.to(dtype)
        print("CLIP Vision encoder ok.")

    def forward(
        self,
        inputs_embeds: torch.Tensor
    ):
        inputs_embeds = inputs_embeds.to(self.dtype)
        outputs = self.model(inputs_embeds, output_hidden_states=True)

        all_layers_cls = []
        all_layers_patch = []
        for i in range(24):
            all_layers_cls.append(outputs.hidden_states[i][:, 0])  # [B*T, 1, 1024]
            all_layers_patch.append(outputs.hidden_states[i][:, 1:, :])  # [B*T, 576, 1024]
        return all_layers_cls, all_layers_patch
        # list of 24 tensors [16, 576, 1024]

        # return outputs.hidden_states[6][:,:-1,:], \
        #        outputs.hidden_states[10][:,:-1,:], \
        #        outputs.hidden_states[14][:,:-1,:], \
        #        outputs.hidden_states[self.select_layer]

