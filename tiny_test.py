from paddleocr import PaddleOCR
from collections import UserDict
import numpy as np
import inspect
import cv2
from PIL import Image
import torch
from functools import partial
import math
import copy
from tinygrad import Tensor, nn

# f9df7d6425d7e54db702c5d58c30857b9f20de76 slopcopy
# f18d2f5382fbddbaa309391683204f1b26d8aecd switch from paddle to pure torch started
import torch.nn.functional as F

class Blank: pass

import pickle

def copy_weights(dst, src):
  def resolve(obj, path):
    for part in path.split("."):
      if isinstance(obj, (list, tuple, torch.nn.ModuleList)):
        obj = obj[int(part)]
      else:
        obj = getattr(obj, part)
    return obj

  def copy_torch(dst_module, src_module):
    if not isinstance(dst_module, torch.nn.Module):
      return

    dst_params = dict(dst_module.named_parameters(recurse=False))
    for name, src_param in src_module.named_parameters(recurse=False):
      if name in dst_params:
        dst_params[name].data.copy_(src_param.data)

    dst_buffers = dict(dst_module.named_buffers(recurse=False))
    for name, src_buffer in src_module.named_buffers(recurse=False):
      if name in dst_buffers:
        dst_buffers[name].data.copy_(src_buffer.data)

    dst_module.train(src_module.training)

  def copy_tiny(dst_module, src_module):
    # Copy parameters
    for name, src_param in src_module.named_parameters(recurse=False):
      if hasattr(dst_module, name):
        setattr(dst_module, name, to_tiny(src_param))

    # Copy buffers
    for name, src_buffer in src_module.named_buffers(recurse=False):
      if hasattr(dst_module, name):
        setattr(dst_module, name, to_tiny(src_buffer))

  for path, src_module in src.named_modules():
    try:
      dst_module = dst if not path else resolve(dst, path)
    except (AttributeError, IndexError, KeyError):
      continue

    # Regular PyTorch weights
    copy_torch(dst_module, src_module)

    # Look for tiny_ versions of each child module
    for name, src_child in src_module.named_children():
      tiny_name = f"tiny_{name}"

      if hasattr(dst_module, tiny_name):
        tiny_module = getattr(dst_module, tiny_name)
        copy_tiny(tiny_module, src_child)


# PPLCNetV4 block configs.  Each layer is
# (in_channels, out_channels, token_stride, use_token_squeeze_excitation, has_residual)
REC_BLOCKS = {
  "tiny": [
    [(48, 48, 1, True, True)],
    [(48, 48, 1, False, True)],
    [
      (48, 96, (2, 1), False, False),
      (96, 96, 1, True, True),
      (96, 96, 1, False, True),
    ],
    [
      (96, 160, (2, 1), False, False),
      (160, 160, 1, True, True),
      (160, 160, 1, False, True),
      (160, 160, 1, False, True),
    ],
  ],
  "small": [
    [(96, 96, 1, True, True)],
    [(96, 96, 1, False, True), (96, 96, 1, False, True)],
    [
      (96, 192, (2, 1), False, False),
      (192, 192, 1, True, True),
      (192, 192, 1, False, True),
      (192, 192, 1, True, True),
      (192, 192, 1, False, True),
      (192, 192, 1, True, True),
      (192, 192, 1, False, True),
    ],
    [
      (192, 384, (2, 1), False, False),
      (384, 384, 1, True, True),
      (384, 384, 1, False, True),
    ],
  ],
  "medium": [
    [(128, 128, 1, True, True)],
    [
      (128, 256, 1, False, False),
      (256, 256, 1, False, True),
      (256, 256, 1, True, True),
    ],
    [
      (256, 512, (2, 1), False, False),
      (512, 512, 1, True, True),
      (512, 512, 1, False, True),
      (512, 512, 1, True, True),
      (512, 512, 1, False, True),
      (512, 512, 1, True, True),
      (512, 512, 1, False, True),
    ],
    [
      (512, 768, (2, 1), False, False),
      (768, 768, 1, True, True),
      (768, 768, 1, False, True),
    ],
  ],
}

DET_BLOCKS = [
  [(32, 32, 1, True, True), (32, 32, 1, False, True)],
  [
    (32, 48, (2, 2), False, False),
    (48, 48, 1, True, True),
    (48, 48, 1, False, True),
  ],
  [
    (48, 64, (2, 2), False, False),
    (64, 64, 1, True, True),
    (64, 64, 1, False, True),
    (64, 64, 1, True, True),
    (64, 64, 1, False, True),
  ],
  [
    (64, 160, (2, 2), False, False),
    (160, 160, 1, True, True),
    (160, 160, 1, False, True),
  ],
]


def make_pplcnetv4_blocks(block_configs):
  return [
    tiny_PPLCNetV4Block([
      tiny_PPLCNetV4DepthwiseSeparableConvLayer(*layer)
      for layer in layers
    ])
    for layers in block_configs
  ]


# huggingface has PPOCRV6SmallRecHead and PPOCRV6TinyRecHead that have the same forward, nice

class tiny_PPLCNetV4Encoder():
  def __init__(self, convolution, blocks):
    self.convolution = convolution
    self.blocks = blocks

  def __call__(self, pixel_values: torch.Tensor):
    ret = [] # just guessed this is how it works...test passes
    hidden_state = self.convolution(pixel_values)
    ret.append(hidden_state)
    for block in self.blocks:
      hidden_state = block(hidden_state)
      ret.append(hidden_state)
    return ret

class tiny_PPLCNetV4Backbone():
  def __init__(self, encoder):
    self.encoder = encoder


  def __call__(self, pixel_values: torch.Tensor):
    hidden_states = self.encoder(pixel_values)
    feature_maps = ()
    for i in range(5): feature_maps += (hidden_states[i],) # todo just output the sum instead of a list from tiny_PPLCNetV4Encoder
    return feature_maps

class tiny_PPOCRV6RecHead():
  def __init__(self, backbone):
    self.backbone = backbone

  def __call__(self, pixel_values):
    hidden_state = self.backbone(pixel_values)[-1]
    hidden_state = F.avg_pool2d(hidden_state, (3, 2))
    return hidden_state

class tiny_PPOCRV6TinyRecHead():
  def __init__(self):
    self.act_fn = torch.nn.Hardswish()
    self.fc1 = torch.nn.Linear(160, 80, bias=True)
    self.fc2 = torch.nn.Linear(80, 6906, bias=True)

    self.norm1 = torch.nn.BatchNorm1d(
      num_features=160,
      eps=1e-5,
      momentum=0.1,
      affine=True,
      track_running_stats=True
    )

    self.norm2 = torch.nn.BatchNorm1d(
      num_features=160,
      eps=1e-5,
      momentum=0.1,
      affine=True,
      track_running_stats=True
    )

    self.conv1 = torch.nn.Conv1d(
      in_channels=160,
      out_channels=160,
      kernel_size=(5,),
      stride=(1,),
      padding=(2,),
      dilation=(1,),
      groups=160,
      bias=False,
      padding_mode="zeros"
    )

    self.conv2 = torch.nn.Conv1d(
      in_channels=160,
      out_channels=160,
      kernel_size=(1,),
      stride=(1,),
      padding=(0,),
      dilation=(1,),
      groups=1,
      bias=False,
      padding_mode="zeros"
    )

  def __call__(self, hidden_states: torch.Tensor):
    hidden_states = hidden_states.squeeze(2)
    hidden_states = self.act_fn(self.norm1(self.conv1(hidden_states)))
    hidden_states = self.act_fn(self.norm2(self.conv2(hidden_states)))
    hidden_states = hidden_states.transpose(1, 2)
    hidden_states = self.fc1(hidden_states)
    hidden_states = self.fc2(hidden_states)
    hidden_states = F.softmax(hidden_states, dim=2, dtype=torch.float32).to(hidden_states.dtype)
    return hidden_states

class tiny_PPOCRV6SmallRecConvLayer():
  def __init__(self, in_channels, out_channels, kernel_size=(3, 3), groups=1):
    self.convolution = torch.nn.Conv2d(
      in_channels=in_channels,
      out_channels=out_channels,
      kernel_size=kernel_size,
      stride=(1, 1),
      padding=(kernel_size[0] // 2, kernel_size[1] // 2),
      dilation=(1, 1),
      groups=groups,
      bias=False,
      padding_mode="zeros",
    )
    self.normalization = torch.nn.BatchNorm2d(
      num_features=out_channels,
      eps=1e-5,
      momentum=0.1,
      affine=True,
      track_running_stats=True,
    )
    self.activation = torch.nn.SiLU()

  def __call__(self, hidden_states):
    hidden_states = self.convolution(hidden_states)
    hidden_states = self.normalization(hidden_states)
    hidden_states = self.activation(hidden_states)
    return hidden_states


class tiny_PPOCRV6SmallRecAttention():
  def __init__(self, embed_dim, num_heads):
    self.num_heads = num_heads
    self.head_dim = embed_dim // num_heads
    self.scale = self.head_dim ** -0.5
    self.qkv = torch.nn.Linear(embed_dim, 3 * embed_dim, bias=True)
    self.projection = torch.nn.Linear(embed_dim, embed_dim, bias=True)

  def __call__(self, hidden_states):
    bsz, tgt_len, embed_dim = hidden_states.size()
    mixed_qkv = self.qkv(hidden_states)
    mixed_qkv = mixed_qkv.reshape(bsz, tgt_len, 3, self.num_heads, embed_dim // self.num_heads).permute(2, 0, 3, 1, 4)
    query_states, key_states, value_states = mixed_qkv[0], mixed_qkv[1], mixed_qkv[2]

    attn_weights = torch.matmul(query_states, key_states.transpose(-1, -2)) * self.scale
    attn_weights = F.softmax(attn_weights, dim=-1)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    attn_output = attn_output.reshape(bsz, tgt_len, -1).contiguous()
    attn_output = self.projection(attn_output)
    return attn_output


class tiny_PPOCRV6SmallRecMLP():
  def __init__(self, in_features, hidden_features):
    self.fc1 = torch.nn.Linear(in_features, hidden_features, bias=True)
    self.activation = torch.nn.SiLU()
    self.fc2 = torch.nn.Linear(hidden_features, in_features, bias=True)
    self.drop = torch.nn.Dropout(p=0.0)

  def __call__(self, hidden_state):
    hidden_state = self.fc1(hidden_state)
    hidden_state = self.activation(hidden_state)
    hidden_state = self.drop(hidden_state)
    hidden_state = self.fc2(hidden_state)
    hidden_state = self.drop(hidden_state)
    return hidden_state


class tiny_PPOCRV6SmallRecBlock():
  def __init__(self, embed_dim, num_heads, mlp_ratio):
    self.self_attn = tiny_PPOCRV6SmallRecAttention(embed_dim, num_heads)
    self.layer_norm1 = torch.nn.LayerNorm(embed_dim, eps=1e-6, elementwise_affine=True, bias=True)
    self.mlp = tiny_PPOCRV6SmallRecMLP(embed_dim, int(embed_dim * mlp_ratio))
    self.layer_norm2 = torch.nn.LayerNorm(embed_dim, eps=1e-6, elementwise_affine=True, bias=True)

  def __call__(self, hidden_states):
    residual = hidden_states
    hidden_states = self.layer_norm1(hidden_states)
    hidden_states = self.self_attn(hidden_states)
    hidden_states = residual + hidden_states

    residual = hidden_states
    hidden_states = self.layer_norm2(hidden_states)
    hidden_states = self.mlp(hidden_states)
    hidden_states = residual + hidden_states
    return hidden_states


class tiny_PPOCRV6SmallRecEncoderWithSVTR():
  def __init__(self, in_channels, hidden_size, num_heads, mlp_ratio, depth, conv_kernel_size, layer_norm_eps):
    self.conv_block = [
      tiny_PPOCRV6SmallRecConvLayer(in_channels, hidden_size, kernel_size=(1, 1)),
      tiny_PPOCRV6SmallRecConvLayer(in_channels, hidden_size, kernel_size=(1, 1)),
      tiny_PPOCRV6SmallRecConvLayer(hidden_size, hidden_size, kernel_size=conv_kernel_size, groups=hidden_size),
    ]

    self.svtr_block = [
      tiny_PPOCRV6SmallRecBlock(hidden_size, num_heads, mlp_ratio)
      for _ in range(depth)
    ]

    self.norm = torch.nn.LayerNorm(
        normalized_shape=hidden_size,
        eps=layer_norm_eps,
        elementwise_affine=True,
        bias=True
    )

  def __call__(self, hidden_states: torch.Tensor):
    residual = self.conv_block[0](hidden_states)

    hidden_states = self.conv_block[1](hidden_states)
    hidden_states = hidden_states + self.conv_block[2](hidden_states)

    batch_size, channels, height, width = hidden_states.shape
    hidden_states = hidden_states.flatten(2).transpose(1, 2)
    for block in self.svtr_block: hidden_states = block(hidden_states)

    hidden_states = self.norm(hidden_states)
    hidden_states = hidden_states.view(batch_size, height, width, channels).permute(0, 3, 1, 2)
    hidden_states = hidden_states + residual
    hidden_states = hidden_states.squeeze(2).transpose(1, 2)

    return hidden_states



class tiny_PPOCRV6SmallRecHead():
  def __init__(self, in_channels, hidden_size, num_heads, mlp_ratio, depth, out_features, conv_kernel_size, layer_norm_eps):
    self.encoder = tiny_PPOCRV6SmallRecEncoderWithSVTR(
      in_channels=in_channels,
      hidden_size=hidden_size,
      num_heads=num_heads,
      mlp_ratio=mlp_ratio,
      depth=depth,
      conv_kernel_size=conv_kernel_size,
      layer_norm_eps=layer_norm_eps,
    )
    self.head = torch.nn.Linear(in_features=hidden_size, out_features=out_features, bias=True)

  def __call__(self, hidden_states: torch.Tensor):
    outputs = self.encoder(hidden_states)
    hidden_states = self.head(outputs)
    hidden_states = F.softmax(hidden_states, dim=2, dtype=torch.float32).to(hidden_states.dtype)
    return hidden_states

class tiny_PPOCRV6RecForTextRecognition():
  def __init__(self, size="small"):
    if size == "tiny":
      stem = tiny_PPLCNetV4SmallStem()
      head = tiny_PPOCRV6TinyRecHead()
    else:
      stem1_out_ch = 48 if size == "small" else 64
      stem = tiny_PPLCNetV4LargeStem(stem1_out_ch=stem1_out_ch)
      hidden_size = 120 if size == "small" else 192
      in_channels = 384 if size == "small" else 768
      mlp_ratio = 2.0 if size == "small" else 4.0
      head = tiny_PPOCRV6SmallRecHead(
        in_channels=in_channels,
        hidden_size=hidden_size,
        num_heads=8,
        mlp_ratio=mlp_ratio,
        depth=2,
        out_features=18710,
        conv_kernel_size=(1, 7),
        layer_norm_eps=1e-6,
      )

    blocks = make_pplcnetv4_blocks(REC_BLOCKS[size])
    self.model = tiny_PPOCRV6RecHead(tiny_PPLCNetV4Backbone(tiny_PPLCNetV4Encoder(stem, blocks)))
    self.head = head

  def __call__(self, pixel_values):
    outputs = self.model(pixel_values)
    head_outputs = self.head(outputs)
    return head_outputs
  
class tiny_PPOCRV6SmallDetConvBatchnormLayer():
  def __init__(self, transposed=False):
    if not transposed:
      self.convolution = torch.nn.Conv2d(
      in_channels=64,
      out_channels=16,
      kernel_size=(3, 3),
      stride=(1, 1),
      padding=(1, 1),
      dilation=(1, 1),
      groups=1,
      bias=False,
      padding_mode="zeros",
    )
    else:
      self.convolution = torch.nn.ConvTranspose2d(
        in_channels=16,
        out_channels=16,
        kernel_size=(2, 2),
        stride=(2, 2),
        padding=(0, 0),
        output_padding=(0, 0),
        groups=1,
        bias=True,
        dilation=(1, 1),
        padding_mode="zeros",
      )

    self.tiny_norm = nn.BatchNorm2d(
        16,
        eps=1e-5,
        affine=True,
        track_running_stats=True,
    )

    self.act_fn = torch.nn.modules.activation.ReLU()

  def __call__(self, hidden_states: torch.Tensor):
    hidden_states = self.convolution(hidden_states)
    hidden_states = to_tiny(hidden_states)
    hidden_states = self.tiny_norm(hidden_states)
    hidden_states = hidden_states.relu()
    hidden_states = to_torch(hidden_states)
    return hidden_states

def to_tiny(x): return Tensor(x.detach().numpy())

def to_torch(x): return torch.Tensor(x.numpy())


class tiny_PPOCRV6SmallDetHead():
  def __init__(self):
    self.conv_down = tiny_PPOCRV6SmallDetConvBatchnormLayer(transposed=False)
    self.conv_up = tiny_PPOCRV6SmallDetConvBatchnormLayer(transposed=True)

    self.tiny_conv_final = nn.ConvTranspose2d(
    in_channels=16,
    out_channels=1,
    kernel_size=2,
    stride=2,
    padding=0,
    output_padding=0,
    groups=1,
    bias=True,
    dilation=1,
    )
    
  def __call__(self, hidden_states: torch.Tensor):
    hidden_states = self.conv_down(hidden_states)
    hidden_states = self.conv_up(hidden_states)
    hidden_states = to_tiny(hidden_states)
    hidden_states = self.tiny_conv_final(hidden_states)
    hidden_states = to_torch(hidden_states)
    hidden_states = torch.sigmoid(hidden_states)
    return hidden_states


class tiny_PPOCRV6SmallDetDepthwiseSeparableConvLayer():
  def __init__(self):
    self.depthwise_convolution = torch.nn.Conv2d(
      in_channels=64,
      out_channels=64,
      kernel_size=(5, 5),
      stride=(1, 1),
      padding=(2, 2),
      dilation=(1, 1),
      groups=64,
      bias=True,
      padding_mode="zeros",
    )

    self.pointwise_convolution = torch.nn.Conv2d(
      in_channels=64,
      out_channels=16,
      kernel_size=(1, 1),
      stride=(1, 1),
      padding=(0, 0),
      dilation=(1, 1),
      groups=1,
      bias=False,
      padding_mode="zeros",
    )
    self.squeeze_excitation_module = tiny_PPOCRV6SmallDetSqueezeExcitationModule(channels=16, reduced=4)

  def __call__(self, hidden_states: torch.Tensor) -> torch.Tensor:
    hidden_states = self.depthwise_convolution(hidden_states)
    hidden_states = self.pointwise_convolution(hidden_states)
    hidden_states = hidden_states + self.squeeze_excitation_module(hidden_states)
    return hidden_states

class tiny_PPOCRV6SmallDetSqueezeExcitationModule():
  def __init__(self, channels, reduced):
    self.avg_pool = torch.nn.AdaptiveAvgPool2d(output_size=1)

    self.conv1 = torch.nn.Conv2d(
      in_channels=channels,
      out_channels=reduced,
      kernel_size=(1, 1),
      stride=(1, 1),
      padding=(0, 0),
      dilation=(1, 1),
      groups=1,
      bias=True,
      padding_mode="zeros",
    )

    self.conv2 = torch.nn.Conv2d(
      in_channels=reduced,
      out_channels=channels,
      kernel_size=(1, 1),
      stride=(1, 1),
      padding=(0, 0),
      dilation=(1, 1),
      groups=1,
      bias=True,
      padding_mode="zeros",
    )

    self.act_fn = torch.nn.modules.activation.ReLU()

  def __call__(self, hidden_states):
    residual = hidden_states
    hidden_states = self.avg_pool(hidden_states)
    hidden_states = self.conv2(self.act_fn(self.conv1(hidden_states)))
    hidden_states = torch.clamp(0.2 * hidden_states + 0.5, min=0.0, max=1.0)
    return residual * hidden_states 

class tiny_PPOCRV6SmallDetResidualSqueezeExcitationLayer():
  def __init__(self, in_channels):
    self.in_conv = torch.nn.Conv2d(
      in_channels=in_channels,
      out_channels=64,
      kernel_size=(1, 1),
      stride=(1, 1),
      padding=(0, 0),
      dilation=(1, 1),
      groups=1,
      bias=False,
      padding_mode="zeros",
    )
    self.squeeze_excitation_block = tiny_PPOCRV6SmallDetSqueezeExcitationModule(channels=64, reduced=16)

  def __call__(self, hidden_states):
    hidden_states = self.in_conv(hidden_states)
    hidden_states = hidden_states + self.squeeze_excitation_block(hidden_states)
    return hidden_states

class tiny_PPOCRV6SmallDetNeck():
  def __init__(self):
    self.insert_conv = [
      tiny_PPOCRV6SmallDetResidualSqueezeExcitationLayer(in_channels=32),
      tiny_PPOCRV6SmallDetResidualSqueezeExcitationLayer(in_channels=48),
      tiny_PPOCRV6SmallDetResidualSqueezeExcitationLayer(in_channels=64),
      tiny_PPOCRV6SmallDetResidualSqueezeExcitationLayer(in_channels=160),
    ]

    self.input_conv = [
      tiny_PPOCRV6SmallDetDepthwiseSeparableConvLayer(),
      tiny_PPOCRV6SmallDetDepthwiseSeparableConvLayer(),
      tiny_PPOCRV6SmallDetDepthwiseSeparableConvLayer(),
      tiny_PPOCRV6SmallDetDepthwiseSeparableConvLayer(),
    ]

  def __call__(self, feature_maps):
    fused = []
    for conv, feature in zip(self.insert_conv, feature_maps):  # [p2, p3, p4, p5]
      hidden_states = conv(feature)
      fused.append(hidden_states)

    for i in range(2, -1, -1):  # p4 -> p3-> p2
      fused[i] = fused[i] + F.interpolate(fused[i + 1], scale_factor=2, mode="nearest")

    features = []
    for conv, feat in zip(self.input_conv, [fused[0], fused[1], fused[2], fused[3]]):
      features.append(conv(feat))

    processed = []
    upsample_scales = [1, 2, 4, 8]  # p2, p3, p4, p5
    for feat, scale in zip(features, upsample_scales):
      if scale != 1:
        hidden_states = F.interpolate(feat, scale_factor=scale, mode="nearest")
      else:
        hidden_states = feat
      processed.append(hidden_states)

    fused_feature_map = torch.cat(processed[::-1], dim=1)  # [p5, p4, p3, p2]
    return fused_feature_map

class tiny_PPLCNetV4SqueezeExcitationModule():
  def __init__(self, channels):
    self.avg_pool = torch.nn.AdaptiveAvgPool2d(output_size=1)
    self.convolutions = [
      torch.nn.Conv2d(
        in_channels=channels,
        out_channels=channels // 4,
        kernel_size=(1, 1),
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
        groups=1,
        bias=True,
        padding_mode="zeros",
      ),
      torch.nn.modules.activation.ReLU(),
      torch.nn.Conv2d(
        in_channels=channels // 4,
        out_channels=channels,
        kernel_size=(1, 1),
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
        groups=1,
        bias=True,
        padding_mode="zeros",
      ),
      torch.nn.modules.activation.Hardsigmoid(),
    ]

  def __call__(self, hidden_state):
    residual = hidden_state
    hidden_state = self.avg_pool(hidden_state)
    for layer in self.convolutions: hidden_state = layer(hidden_state)
    hidden_state = residual * hidden_state
    return hidden_state

class tiny_PPLCNetV4DepthwiseSeparableConvLayer():
  def __init__(self, in_channels, out_channels, token_stride=1, use_token_squeeze_excitation=True, has_residual=True):
    if token_stride == 1 and in_channels == out_channels:
      self.token_conv = torch.nn.Conv2d(
        in_channels=in_channels,
        out_channels=in_channels,
        kernel_size=(3, 3),
        stride=(1, 1),
        padding=(1, 1),
        dilation=(1, 1),
        groups=in_channels,
        bias=True,
        padding_mode="zeros",
      )
    else:
      self.token_conv = tiny_PPLCNetV4ConvLayer(
        in_channels=in_channels,
        out_channels=in_channels,
        kernel_size=(3, 3),
        stride=token_stride,
        padding=(1, 1),
        groups=in_channels,
        ReLU=False,
      )
    if use_token_squeeze_excitation:
      self.token_squeeze_excitation = tiny_PPLCNetV4SqueezeExcitationModule(channels=in_channels)
    else:
      self.token_squeeze_excitation = torch.nn.Identity()

    self.channel_conv1 = tiny_PPLCNetV4ConvLayer(
      in_channels=in_channels,
      out_channels=in_channels * 2,
      kernel_size=(1, 1),
      stride=(1, 1),
      padding=(0, 0),
      ReLU=False,
    )
    self.channel_conv2 = tiny_PPLCNetV4ConvLayer(
      in_channels=in_channels * 2,
      out_channels=out_channels,
      kernel_size=(1, 1),
      stride=(1, 1),
      padding=(0, 0),
      ReLU=False,
    )
    self.channel_act_fn = torch.nn.GELU()
    self.has_residual = has_residual

  def __call__(self, hidden_states: torch.Tensor) -> torch.Tensor:
    hidden_states = self.token_conv(hidden_states)
    hidden_states = self.token_squeeze_excitation(hidden_states)
    residual = hidden_states
    hidden_states = self.channel_conv1(hidden_states)
    hidden_states = self.channel_act_fn(hidden_states)
    hidden_states = self.channel_conv2(hidden_states)
    hidden_states = residual + hidden_states if self.has_residual else hidden_states
    return hidden_states

class tiny_PPLCNetV4Block():
  def __init__(self, blocks):
    self.blocks = blocks

  def __call__(self, hidden_states):
    for block in self.blocks: hidden_states = block(hidden_states)
    return hidden_states

class tiny_PPLCNetV4ConvLayer():
  def __init__(self, in_channels, out_channels, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), groups=1, ReLU=True):
    self.convolution = torch.nn.Conv2d(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=(1, 1),
        groups=groups,
        bias=False,
        padding_mode="zeros",
    )
    self.normalization = torch.nn.BatchNorm2d(
      num_features=out_channels,
      eps=1e-5,
      momentum=0.1,
      affine=True,
      bias=True,
      track_running_stats=True,
    )
    self.activation = torch.nn.ReLU() if ReLU else torch.nn.Identity()

  def __call__(self, input):
    hidden_state = self.convolution(input)
    hidden_state = self.normalization(hidden_state)
    hidden_state = self.activation(hidden_state)
    return hidden_state

class tiny_PPLCNetV4SmallStem():
  def __init__(self):
    self.conv1 = tiny_PPLCNetV4ConvLayer(
      in_channels=3,
      out_channels=24,
      kernel_size=(3, 3),
      stride=(2, 2),
      padding=(1, 1),
      ReLU=False,
    )
    self.conv2 = tiny_PPLCNetV4ConvLayer(
      in_channels=24,
      out_channels=48,
      kernel_size=(3, 3),
      stride=(2, 2),
      padding=(1, 1),
      ReLU=False,
    )
    self.act_fn = torch.nn.GELU()

  def __call__(self, hidden_states):
    hidden_states = self.conv1(hidden_states)
    hidden_states = self.act_fn(hidden_states)
    hidden_states = self.conv2(hidden_states)
    return hidden_states

class tiny_PPLCNetV4LargeStem():
  def __init__(self, stem1_out_ch=16):
    self.stem1 = tiny_PPLCNetV4ConvLayer(
      in_channels=3,
      out_channels=stem1_out_ch,
      kernel_size=(3, 3),
      stride=(2, 2),
      padding=(1, 1),
      ReLU=True,
    )
    self.stem2a = tiny_PPLCNetV4ConvLayer(
      in_channels=stem1_out_ch,
      out_channels=stem1_out_ch // 2,
      kernel_size=(2, 2),
      stride=(1, 1),
      padding=(0, 0),
      ReLU=True,
    )
    self.stem2b = tiny_PPLCNetV4ConvLayer(
      in_channels=stem1_out_ch // 2,
      out_channels=stem1_out_ch,
      kernel_size=(2, 2),
      stride=(1, 1),
      padding=(0, 0),
      ReLU=True,
    )

    self.pool = torch.nn.MaxPool2d(kernel_size=2, stride=1, padding=0, dilation=1, return_indices=False, ceil_mode=True)

    self.stem3 = tiny_PPLCNetV4ConvLayer(
      in_channels=stem1_out_ch * 2,
      out_channels=stem1_out_ch,
      kernel_size=(3, 3),
      stride=(2, 2),
      padding=(1, 1),
      ReLU=True,
    )
    self.stem4 = tiny_PPLCNetV4ConvLayer(
      in_channels=stem1_out_ch,
      out_channels=stem1_out_ch * 2,
      kernel_size=(1, 1),
      stride=(1, 1),
      padding=(0, 0),
      ReLU=True,
    )

  def __call__(self, pixel_values):
    embedding = self.stem1(pixel_values)
    embedding = F.pad(embedding, (0, 1, 0, 1))
    emb_stem_2a = self.stem2a(embedding)
    emb_stem_2a = F.pad(emb_stem_2a, (0, 1, 0, 1))
    emb_stem_2a = self.stem2b(emb_stem_2a)
    pooled_emb = self.pool(embedding)
    embedding = torch.cat([pooled_emb, emb_stem_2a], dim=1)
    embedding = self.stem3(embedding)
    embedding = self.stem4(embedding)
    return embedding

class BatchFeature(UserDict):
    def __init__(
        self,
        data=None
    ):
        super().__init__(data)
        for key, value in self.items():
            tensor = torch.stack(value)
            self[key] = tensor

def read(img):
  with open(img, "rb") as f:
    img_array = np.frombuffer(f.read(), np.uint8)
  return cv2.imdecode(img_array, flags=1)


def get_image_size(image: "torch.Tensor", limit_side_len: int,):
    _, height, width = image.shape
    height, width = int(height), int(width)
    ratio = 1.0
    resize_height = int(height * ratio)
    resize_width = int(width * ratio)
    resize_height = max(int(round(resize_height / 32) * 32), 32)
    resize_width = max(int(round(resize_width / 32) * 32), 32)

    return resize_height, resize_width, torch.tensor([height, width], dtype=torch.float32, device=image.device)

def preprocess(image):
  image = np.array(image)
  image = torch.from_numpy(image)
  image = image.permute(2, 0, 1)

  target_sizes = []
  grouped_images = image.unsqueeze(0)
  resized_images_grouped = {}
  target_shape_per_shape = {}
  resize_height, resize_width, target_shape = get_image_size(grouped_images[0], None)
  target_shape_per_shape[0] = target_shape
  stacked_images = torch.nn.functional.interpolate(grouped_images.float(), size=(resize_height, resize_width), mode="bilinear", align_corners=False, antialias=True)

  resized_images_grouped[0] = stacked_images
  resized_images = [resized_images_grouped[0][0]]
  target_sizes = [target_shape_per_shape[0]]
  grouped_images = resized_images[0].unsqueeze(0)
  processed_images_grouped = {}
  image_mean = torch.Tensor([103.5300, 116.2800, 123.6750])
  image_std = torch.Tensor([57.3750, 57.1200, 58.3950])
  stacked_images = (
      grouped_images.to(torch.float32)
      - torch.tensor(image_mean, device=grouped_images.device).view(1, 3, 1, 1)
  ) / torch.tensor(image_std, device=grouped_images.device).view(1, 3, 1, 1)
  stacked_images = stacked_images[:, [2, 1, 0], :, :]
  processed_images_grouped[0] = stacked_images

  pixel_values = [processed_images_grouped[0][0]]
  return torch.stack(pixel_values), torch.stack(target_sizes)


def _get_mini_boxes(contour):
  bounding_box = cv2.minAreaRect(contour)
  points = sorted(cv2.boxPoints(bounding_box), key=lambda x: x[0])

  left = sorted(points[:2], key=lambda x: x[1])
  right = sorted(points[2:], key=lambda x: x[1])

  box = [
      left[0],   # top-left
      right[0],  # top-right
      right[1],  # bottom-right
      left[1]    # bottom-left
  ]

  return box, min(bounding_box[1])

def _get_box_score(bitmap: np.ndarray, polygon_bounding_box: np.ndarray):
  height, width = bitmap.shape[:2]
  box = polygon_bounding_box.copy()
  xmin = max(0, min(math.floor(box[:, 0].min()), width - 1))
  xmax = max(0, min(math.ceil(box[:, 0].max()), width - 1))
  ymin = max(0, min(math.floor(box[:, 1].min()), height - 1))
  ymax = max(0, min(math.ceil(box[:, 1].max()), height - 1))

  mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
  box[:, 0] = box[:, 0] - xmin
  box[:, 1] = box[:, 1] - ymin
  cv2.fillPoly(mask, box.reshape(1, -1, 2).astype(np.int32), 1)
  return cv2.mean(bitmap[ymin : ymax + 1, xmin : xmax + 1], mask)[0]

def _expand_box(points, ratio): # ai slop that replaces _unclip...seems to work
  rect = cv2.minAreaRect(points)
  (cx, cy), (w, h), angle = rect
  distance = (w * h * ratio) / (2 * max(w + h, 1e-6))
  expanded_rect = ((cx, cy), (w + 2 * distance, h + 2 * distance), angle)
  return cv2.boxPoints(expanded_rect)

def _boxes_from_bitmap(
  prediction: np.ndarray,
  bitmap: np.ndarray,
  dest_width: int,
  dest_height: int,
  box_threshold: float,
  unclip_ratio: float,
  min_size: int,
  max_candidates: int,
):
  height, width = bitmap.shape
  width_scale = dest_width / width
  height_scale = dest_height / height

  outs = cv2.findContours((bitmap * 255).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
  contours = outs[0]

  num_contours = min(len(contours), max_candidates)

  boxes = []
  scores = []
  for index in range(num_contours):
    contour = contours[index]
    points, short_side_length = _get_mini_boxes(contour)
    points = np.array(points)
    score = _get_box_score(prediction, points.reshape(-1, 2))
    box = _expand_box(points, unclip_ratio)
    box, short_side_length = _get_mini_boxes(box)

    box = np.array(box)
    for i in range(box.shape[0]):
      box[i, 0] = max(0, min(round(box[i, 0] * width_scale), dest_width))
      box[i, 1] = max(0, min(round(box[i, 1] * height_scale), dest_height))

    if short_side_length >= min_size + 2 and score >= box_threshold:
      boxes.append(box.astype(np.int16))
      scores.append(score)
  return np.array(boxes, dtype=np.int16), scores

def post_process_object_detection(
    last_hidden_state,
    threshold: float = 0.3,
    target_sizes: list[tuple[int, int]] | TensorType | None = None,
    box_threshold: float = 0.6,
    max_candidates: int = 1000,
    min_size: int = 3,
    unclip_ratio: float = 1.5,
):
  results = []
  prediction = last_hidden_state[0][0, :, :].cpu().detach().numpy()
  size = target_sizes[0].cpu().detach().numpy()
  src_height, src_width = size
  mask = prediction > threshold
  boxes, scores = _boxes_from_bitmap(prediction, mask, src_width, src_height, box_threshold, unclip_ratio, min_size, max_candidates)
  results.append({"boxes": torch.from_numpy(boxes), "scores": torch.tensor(scores, dtype=torch.float32),})
  return results

def _normalize_dt_polys(boxes) -> np.ndarray:
  polys = boxes.detach().cpu().numpy().astype(np.int16, copy=False)
  return polys

def get_target_size(shape):
  default_height, default_width = 48, 320
  ratio = max(shape[1] / shape[0], default_width / default_height)

  target_width = int(default_height * ratio)
  target_height = default_height

  ratio = shape[1] / float(shape[0])
  target_width = min(target_width, math.ceil(default_height * ratio))

  return target_height, target_width

def pad(images):
  pad_height, pad_width = 48, 320

  image = images[0].unsqueeze(0)

  h, w = image.shape[-2:]

  # Resize if image exceeds target dimensions
  if h > pad_height or w > pad_width:
    scale = min(pad_height / h, pad_width / w)
    new_h = max(1, int(h * scale))
    new_w = max(1, int(w * scale))

    image = torch.nn.functional.interpolate(
        image.float(),
        size=(new_h, new_w),
        mode="bilinear",
        align_corners=False,
        antialias=True
    )

    h, w = image.shape[-2:]

  # Pad bottom and right
  image = torch.nn.functional.pad(
    image,
    (0, pad_width - w, 0, pad_height - h),
    mode="constant",
    value=0
  )

  return [image[0]]

def image_processor_preprocess(img):
  image = np.array(img)
  image = torch.from_numpy(image)
  image = image.permute(2, 0, 1).unsqueeze(0)

  resized_images_grouped = {}

  target_height, target_width = get_target_size(image.shape[-2:])

  stacked_images = torch.nn.functional.interpolate(image.float(), size=(target_height, target_width), mode="bilinear", align_corners=False)
  stacked_images = stacked_images[:, [2, 1, 0], :, :]
  resized_images_grouped[0] = stacked_images
  resized_images = [resized_images_grouped[0][0]]

  image = resized_images[0].unsqueeze(0)
  processed_images_grouped = {}


  mean = torch.tensor([127.5, 127.5, 127.5], device=image.device).view(1, 3, 1, 1)
  std = torch.tensor([127.5, 127.5, 127.5], device=image.device).view(1, 3, 1, 1)
  stacked_images = (image.to(torch.float32) - mean) / std
  
  processed_images_grouped[0] = stacked_images
  processed_images = [processed_images_grouped[0][0]]
  processed_images = pad(processed_images)
  return torch.stack(processed_images)

def post_process_text_recognition(character_list, logits,) -> list[dict[str, str | float]]:

  _, preds_idx = logits.max(dim=-1)

  selection = torch.ones(len(preds_idx[0]), dtype=torch.bool, device=preds_idx.device)
  selection[1:] = preds_idx[0][1:] != preds_idx[0][:-1]
  selection &= preds_idx[0] != 0

  output = []
  for text_id in preds_idx[0][selection]: output.append(character_list[text_id])
  results = ("".join(output))
  return results

def get_minarea_rect_crop(img: np.ndarray, points: np.ndarray) -> np.ndarray:
  bounding_box = cv2.minAreaRect(np.array(points).astype(np.int32))
  points = sorted(list(cv2.boxPoints(bounding_box)), key=lambda x: x[0])
  index_a = min(range(2), key=lambda i: points[i][1])
  index_d = max(range(2), key=lambda i: points[i][1])
  index_b = min(range(2, 4), key=lambda i: points[i][1])
  index_c = max(range(2, 4), key=lambda i: points[i][1])
  box = [points[index_a], points[index_b], points[index_c], points[index_d]]
  crop_img = get_rotate_crop_image(img, np.array(box))
  return crop_img

def get_rotate_crop_image(img: np.ndarray, points: np.ndarray) -> np.ndarray:
    img_crop_width = int(max(
        np.sqrt(np.sum((points[0] - points[1]) ** 2)),
        np.sqrt(np.sum((points[2] - points[3]) ** 2)),
    ))

    img_crop_height = int(max(
        np.sqrt(np.sum((points[0] - points[3]) ** 2)),
        np.sqrt(np.sum((points[1] - points[2]) ** 2)),
    ))

    pts_std = np.float32([
        [0, 0],
        [img_crop_width, 0],
        [img_crop_width, img_crop_height],
        [0, img_crop_height],
    ])

    M = cv2.getPerspectiveTransform(points.astype(np.float32), pts_std)

    dst_img = cv2.warpPerspective(
        img,
        M,
        (img_crop_width, img_crop_height),
        borderMode=cv2.BORDER_REPLICATE,
        flags=cv2.INTER_CUBIC,
    )

    dst_img_height, dst_img_width = dst_img.shape[:2]

    return np.rot90(dst_img, k=int(dst_img_height / dst_img_width >= 1.5))

def text_rec_model_forward(self, pixel_values: torch.Tensor):
  outputs = self.model(pixel_values)
  head_outputs = self.head(outputs.last_hidden_state)
  if type(head_outputs) == torch.Tensor: return head_outputs
  return head_outputs.last_hidden_state
       

def ocr_inf(input, size="small"):
  image = read(input)
  raw_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
  raw_img = Image.fromarray(raw_img)
  pixel_values, target_sizes = preprocess(image=raw_img)

  hidden_state = ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.convolution(pixel_values)
  hidden_states = (hidden_state,)

  for block in ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.blocks:
    hidden_state = block(hidden_state)
    hidden_states += (hidden_state,)

  hidden_state = ()
  # stage_names from ocr.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.stage_names
  for i in range(1, 5): hidden_state += (hidden_states[i],)

  hidden_state = ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.neck(hidden_state)
  logits = ocr2.paddlex_pipeline._pipeline.text_det_model.infer.head(hidden_state)

  predictions = post_process_object_detection(logits, threshold=0.3, target_sizes=target_sizes, box_threshold=0.6, unclip_ratio=(1.5),)
  polys = [_normalize_dt_polys(pred["boxes"]) for pred in predictions]

  det_results = polys[0]

  dt_boxes = np.array(det_results)
  all_subs = []

  for bno in range(len(dt_boxes)):
    tmp_box = copy.deepcopy(dt_boxes[bno])
    img_crop = get_minarea_rect_crop(image, tmp_box)
    all_subs.append(img_crop)

  if size == "tiny":
    with open("character_list_tiny.pkl", "rb") as f: character_list = pickle.load(f)
  else:
    with open("character_list.pkl", "rb") as f: character_list = pickle.load(f)

  rec_results = []
  for sub in all_subs:
    img = Image.fromarray(sub)
    pixel_values = image_processor_preprocess(img=img)
    logits = ocr2.paddlex_pipeline._pipeline.text_rec_model.infer(pixel_values=pixel_values)
    res = post_process_text_recognition(character_list, logits)
    rec_results.append(res)
  return rec_results

from safetensors.torch import save_file, load_file


def load_ocr(size="small"):
  ocr = PaddleOCR(
      text_detection_model_name="PP-OCRv6_tiny_det",
      text_recognition_model_name=f"PP-OCRv6_{size}_rec",
      engine="transformers",
      use_doc_orientation_classify=False,
      use_doc_unwarping=False,
      use_textline_orientation=False,
  )

  ocr2 = Blank()

  ocr2.paddlex_pipeline = Blank()
  ocr2.paddlex_pipeline._pipeline = Blank()

  ocr2.paddlex_pipeline._pipeline.text_det_model = Blank()
  ocr2.paddlex_pipeline._pipeline.text_det_model.infer = Blank()
  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.head = tiny_PPOCRV6SmallDetHead()
  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model = Blank()
  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone = tiny_PPLCNetV4Backbone(tiny_PPLCNetV4Encoder(convolution=tiny_PPLCNetV4LargeStem(stem1_out_ch=16), blocks=make_pplcnetv4_blocks(DET_BLOCKS)))
  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.neck = (tiny_PPOCRV6SmallDetNeck())

  ocr2.paddlex_pipeline._pipeline.text_rec_model = Blank()
  ocr2.paddlex_pipeline._pipeline.text_rec_model.infer = tiny_PPOCRV6RecForTextRecognition(size=size)

  copy_weights(ocr2.paddlex_pipeline._pipeline.text_det_model.infer, ocr.paddlex_pipeline._pipeline.text_det_model.infer)
  copy_weights(ocr2.paddlex_pipeline._pipeline.text_rec_model.infer, ocr.paddlex_pipeline._pipeline.text_rec_model.infer)

  # copy stuff to tinygrad, copy weights should do it now hopefully
  #ocr2.paddlex_pipeline._pipeline.text_det_model.infer.head.tiny_conv_final.weight = to_tiny(ocr.paddlex_pipeline._pipeline.text_det_model.infer.head.conv_final.weight)
  #ocr2.paddlex_pipeline._pipeline.text_det_model.infer.head.tiny_conv_final.bias = to_tiny(ocr.paddlex_pipeline._pipeline.text_det_model.infer.head.conv_final.bias)

  return ocr2

ocr2 = load_ocr("small")
result = ocr_inf("zonda.jpg")
print(result)
assert result == ['GESPOT', 'AG', 'AUTO', 'S0', '粤Z·82H8港', '沪A·911M5']
result = ocr_inf("f1.jpg")
print(result)
assert result == ['FILRK', 'KENWOOD', 'KENWOOD', 'Sun', 'BMWJapan']
result = ocr_inf("tiguan.png")
assert result == ["AK64 DMV"]
print("done")

ocr2 = load_ocr("tiny")
result = ocr_inf("zonda.jpg", size="tiny")
print(result)
assert result == ['GESPOT', 'AG', 'AUTO', 'B268e2582C', '粤Z·82H8港', 'FA91115']
result = ocr_inf("f1.jpg", size="tiny")
print(result)
assert result == ['FILRK', 'KENWOOD', 'KENWOOD', 'Sun', 'BMwJapan']
result = ocr_inf("tiguan.png", size="tiny")
assert result == ["AK64 DMV"]
print("done")

ocr2 = load_ocr("medium")
result = ocr_inf("zonda.jpg")
print(result)
assert result == ['GESPOT', 'AG', 'AUTO', 'D', '粤Z·82H8港', '沪A·911M5']
result = ocr_inf("f1.jpg")
print(result)
assert result == ['FILRK', 'KENWOOD', 'KENWOOD', 'Sun', 'BMW Japan']
result = ocr_inf("tiguan.png")
assert result == ["AK64 DMV"]
print("done")