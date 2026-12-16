from paddleocr import PaddleOCR
from typing import Union, Optional
from collections import UserDict
import numpy as np
import inspect
import cv2
from PIL import Image
import torch
from functools import partial
import math
import copy

# f18d2f5382fbddbaa309391683204f1b26d8aecd switch from paddle to pure torch started
import torch.nn.functional as F

class Blank: pass

import pickle

# huggingface has PPOCRV6SmallRecHead and PPOCRV6TinyRecHead that have the same forward, nice

class tiny_PPLCNetV4Encoder():
  def __init__(self): pass
  
  def __call__(self, pixel_values: torch.Tensor):
    ret = [] # just guessed this is how it works...test passes
    hidden_state = self.convolution(pixel_values)
    ret.append(hidden_state)
    for block in self.blocks:
      hidden_state = block(hidden_state)
      ret.append(hidden_state)
    return ret

class tiny_PPLCNetV4Backbone():
  def __init__(self):
    self.encoder = tiny_PPLCNetV4Encoder()


  def __call__(self, pixel_values: torch.Tensor):
    hidden_states = self.encoder(pixel_values)
    feature_maps = ()
    for i in range(5): feature_maps += (hidden_states[i],) # todo just output the sum instead of a list from tiny_PPLCNetV4Encoder
    return feature_maps

class tiny_PPOCRV6RecHead():
  def __init__(self, p):
    self.backbone = tiny_PPLCNetV4Backbone()

  def __call__(self, pixel_values):
    hidden_state = self.backbone(pixel_values)[-1]
    hidden_state = F.avg_pool2d(hidden_state, (3, 2))
    return hidden_state

class tiny_PPOCRV6TinyRecHead():
  def __init__(self, p):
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

    with torch.no_grad():

      self.fc1.weight.copy_(p.fc1.weight)
      self.fc2.weight.copy_(p.fc2.weight)
      self.fc1.bias.copy_(p.fc1.bias)
      self.fc2.bias.copy_(p.fc2.bias)

      self.norm1.weight.copy_(p.norm1.weight)
      self.norm1.bias.copy_(p.norm1.bias)
      self.norm1.running_mean.copy_(p.norm1.running_mean)
      self.norm1.running_var.copy_(p.norm1.running_var)
      self.norm1.num_batches_tracked.copy_(p.norm1.num_batches_tracked)
      self.norm1.train(p.norm1.training)

      self.norm2.weight.copy_(p.norm2.weight)
      self.norm2.bias.copy_(p.norm2.bias)
      self.norm2.running_mean.copy_(p.norm2.running_mean)
      self.norm2.running_var.copy_(p.norm2.running_var)
      self.norm2.num_batches_tracked.copy_(p.norm2.num_batches_tracked)
      self.norm2.train(p.norm2.training)

      self.conv1.weight.copy_(p.conv1.weight)
      self.conv2.weight.copy_(p.conv2.weight)

      self.conv1.train(p.conv1.training)
      self.conv2.train(p.conv2.training)

  def __call__(self, hidden_states: torch.Tensor):
    hidden_states = hidden_states.squeeze(2)
    hidden_states = self.act_fn(self.norm1(self.conv1(hidden_states)))
    hidden_states = self.act_fn(self.norm2(self.conv2(hidden_states)))
    hidden_states = hidden_states.transpose(1, 2)
    hidden_states = self.fc1(hidden_states)
    hidden_states = self.fc2(hidden_states)
    hidden_states = F.softmax(hidden_states, dim=2, dtype=torch.float32).to(hidden_states.dtype)
    return hidden_states

class tiny_PPOCRV6SmallRecEncoderWithSVTR():
  def __init__(self, p):
    self.conv_block = []
    for i in range(len(p.conv_block)): self.conv_block.append(p.conv_block[i])

    self.svtr_block = []
    for i in range(len(p.svtr_block)): self.svtr_block.append(p.svtr_block[i])

    self.norm = torch.nn.LayerNorm(
        normalized_shape=p.norm.normalized_shape, # todo different
        eps=1e-6,
        elementwise_affine=True,
        bias=True
    )

    with torch.no_grad():
      self.norm.weight.copy_(p.norm.weight)
      self.norm.bias.copy_(p.norm.bias)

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
  def __init__(self, p):
    self.encoder = tiny_PPOCRV6SmallRecEncoderWithSVTR(p.encoder)
    # todo in_features
    self.head = torch.nn.Linear(in_features=p.head.in_features, out_features=18710, bias=True)

    with torch.no_grad():
      self.head.weight.copy_(p.head.weight)
      self.head.bias.copy_(p.head.bias)

  def __call__(self, hidden_states: torch.Tensor):
    outputs = self.encoder(hidden_states)
    hidden_states = self.head(outputs)
    hidden_states = F.softmax(hidden_states, dim=2, dtype=torch.float32).to(hidden_states.dtype)
    return hidden_states

class tiny_PPOCRV6RecForTextRecognition():
  def __init__(self, p, size=None):
    self.model = tiny_PPOCRV6RecHead(p.model)

    if type(p.model.backbone.encoder.convolution).__name__ == "PPLCNetV4LargeStem":
      self.model.backbone.encoder.convolution = tiny_PPLCNetV4LargeStem(p.model.backbone.encoder.convolution)
    else:
      self.model.backbone.encoder.convolution = tiny_PPLCNetV4SmallStem(p.model.backbone.encoder.convolution)

    self.model.backbone.encoder.blocks = []
    self.model.backbone.encoder.blocks.append(tiny_PPLCNetV4Block())
    self.model.backbone.encoder.blocks[0].blocks = []
    px = p.model.backbone.encoder.blocks[0]
    self.model.backbone.encoder.blocks[0].blocks.append(tiny_PPLCNetV4DepthwiseSeparableConvLayer(px.blocks[0], conv2d=True, tok_sq=False, ReLu=False, has_residual=True, token_conv_in_channels=None))


    self.model.backbone.encoder.blocks.append(tiny_PPLCNetV4Block())
    self.model.backbone.encoder.blocks[1].blocks = []
    px = p.model.backbone.encoder.blocks[1]
    for i in range(len(px.blocks)):
      token_conv_in_channels = None
      conv2d = type(px.blocks[i].token_conv) == torch.nn.Conv2d
      if not conv2d: token_conv_in_channels = px.blocks[i].token_conv.convolution.in_channels
      self.model.backbone.encoder.blocks[1].blocks.append(tiny_PPLCNetV4DepthwiseSeparableConvLayer(px.blocks[i], conv2d=conv2d, tok_sq=isinstance(px.blocks[i].token_squeeze_excitation, torch.nn.Identity), ReLu=False, has_residual=px.blocks[i].has_residual, token_conv_in_channels=token_conv_in_channels))

    self.model.backbone.encoder.blocks.append(tiny_PPLCNetV4Block())
    self.model.backbone.encoder.blocks[2].blocks = []
    px = p.model.backbone.encoder.blocks[2]
    for i in range(len(px.blocks)):
      token_conv_in_channels = None
      conv2d = type(px.blocks[i].token_conv) == torch.nn.Conv2d
      if not conv2d: token_conv_in_channels = px.blocks[i].token_conv.convolution.in_channels
      self.model.backbone.encoder.blocks[2].blocks.append(tiny_PPLCNetV4DepthwiseSeparableConvLayer(px.blocks[i], conv2d=conv2d, tok_sq=isinstance(px.blocks[i].token_squeeze_excitation, torch.nn.Identity), ReLu=False, has_residual=px.blocks[i].has_residual, token_conv_in_channels=token_conv_in_channels))

    self.model.backbone.encoder.blocks.append(tiny_PPLCNetV4Block())
    self.model.backbone.encoder.blocks[3].blocks = []
    px = p.model.backbone.encoder.blocks[3]
    for i in range(len(px.blocks)):
      token_conv_in_channels = None
      conv2d = type(px.blocks[i].token_conv) == torch.nn.Conv2d
      if not conv2d: token_conv_in_channels = px.blocks[i].token_conv.convolution.in_channels
      self.model.backbone.encoder.blocks[3].blocks.append(tiny_PPLCNetV4DepthwiseSeparableConvLayer(px.blocks[i], conv2d=conv2d, tok_sq=isinstance(px.blocks[i].token_squeeze_excitation, torch.nn.Identity), ReLu=False, has_residual=px.blocks[i].has_residual, token_conv_in_channels=token_conv_in_channels))


    self.head = tiny_PPOCRV6TinyRecHead(p.head) if size == "tiny" else tiny_PPOCRV6SmallRecHead(p.head)

  def __call__(self, pixel_values):
    outputs = self.model(pixel_values)
    head_outputs = self.head(outputs)
    return head_outputs
  
class tiny_PPOCRV6SmallDetConvBatchnormLayer():
  def __init__(self, p):
    if isinstance(p.convolution, torch.nn.modules.conv.Conv2d):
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
      

    self.norm = torch.nn.BatchNorm2d(
      num_features=p.norm.num_features,
      eps=p.norm.eps,
      momentum=p.norm.momentum,
      affine=p.norm.affine,
      bias=p.norm.bias is not None,
      track_running_stats=p.norm.track_running_stats,
      device=p.norm.running_mean.device,
      dtype=p.norm.running_mean.dtype,
    )

    # todo...
    with torch.no_grad():
      self.norm.weight.copy_(p.norm.weight)
      self.norm.bias.copy_(p.norm.bias)
      self.norm.running_mean.copy_(p.norm.running_mean)
      self.norm.running_var.copy_(p.norm.running_var)
    self.norm.train(p.norm.training)
    
    self.act_fn = torch.nn.modules.activation.ReLU()

  def __call__(self, hidden_states: torch.Tensor):
    hidden_states = self.convolution(hidden_states)
    hidden_states = self.norm(hidden_states)
    hidden_states = self.act_fn(hidden_states)
    return hidden_states


class tiny_PPOCRV6SmallDetHead():
  def __init__(self, p):
    self.conv_down = tiny_PPOCRV6SmallDetConvBatchnormLayer(p.conv_down)
    self.conv_up = tiny_PPOCRV6SmallDetConvBatchnormLayer(p.conv_up)
    self.conv_final = torch.nn.ConvTranspose2d(
      in_channels=16,
      out_channels=1,
      kernel_size=(2, 2),
      stride=(2, 2),
      padding=(0, 0),
      output_padding=(0, 0),
      groups=1,
      bias=True,
      dilation=(1, 1),
      padding_mode="zeros",
    )
    
  def __call__(self, hidden_states: torch.Tensor):
    hidden_states = self.conv_down(hidden_states)
    hidden_states = self.conv_up(hidden_states)
    hidden_states = self.conv_final(hidden_states)
    hidden_states = torch.sigmoid(hidden_states)
    return hidden_states


class tiny_PPOCRV6SmallDetDepthwiseSeparableConvLayer():
  def __init__(self, p):
    self.depthwise_convolution = torch.nn.Conv2d(
      in_channels=p.depthwise_convolution.in_channels,
      out_channels=p.depthwise_convolution.out_channels,
      kernel_size=p.depthwise_convolution.kernel_size,
      stride=p.depthwise_convolution.stride,
      padding=p.depthwise_convolution.padding,
      dilation=p.depthwise_convolution.dilation,
      groups=p.depthwise_convolution.groups,
      bias=True,
      padding_mode=p.depthwise_convolution.padding_mode,
    )
    self.depthwise_convolution.weight.data.copy_(p.depthwise_convolution.weight.data)
    self.depthwise_convolution.bias.data.copy_(p.depthwise_convolution.bias.data)

    self.pointwise_convolution = torch.nn.Conv2d(
      in_channels=p.pointwise_convolution.in_channels,
      out_channels=p.pointwise_convolution.out_channels,
      kernel_size=p.pointwise_convolution.kernel_size,
      stride=p.pointwise_convolution.stride,
      padding=p.pointwise_convolution.padding,
      dilation=p.pointwise_convolution.dilation,
      groups=p.pointwise_convolution.groups,
      bias=False,
      padding_mode=p.pointwise_convolution.padding_mode,
    )
    self.pointwise_convolution.weight.data.copy_(p.pointwise_convolution.weight.data)
    self.squeeze_excitation_module = tiny_PPOCRV6SmallDetSqueezeExcitationModule(p.squeeze_excitation_module)

  def __call__(self, hidden_states: torch.Tensor) -> torch.Tensor:
    hidden_states = self.depthwise_convolution(hidden_states)
    hidden_states = self.pointwise_convolution(hidden_states)
    hidden_states = hidden_states + self.squeeze_excitation_module(hidden_states)
    return hidden_states

class tiny_PPOCRV6SmallDetSqueezeExcitationModule():
  def __init__(self, p):
    self.avg_pool = torch.nn.AdaptiveAvgPool2d(output_size=1)

    self.conv1 = torch.nn.Conv2d(
      in_channels=p.conv1.in_channels,
      out_channels=p.conv1.out_channels,
      kernel_size=p.conv1.kernel_size,
      stride=p.conv1.stride,
      padding=p.conv1.padding,
      dilation=p.conv1.dilation,
      groups=p.conv1.groups,
      bias=True,
      padding_mode=p.conv1.padding_mode,
    )
    self.conv1.weight.data.copy_(p.conv1.weight.data)
    self.conv1.bias.data.copy_(p.conv1.bias.data)

    self.conv2 = torch.nn.Conv2d(
      in_channels=p.conv2.in_channels,
      out_channels=p.conv2.out_channels,
      kernel_size=p.conv2.kernel_size,
      stride=p.conv2.stride,
      padding=p.conv2.padding,
      dilation=p.conv2.dilation,
      groups=p.conv2.groups,
      bias=True,
      padding_mode=p.conv2.padding_mode,
    )
    self.conv2.weight.data.copy_(p.conv2.weight.data)
    self.conv2.bias.data.copy_(p.conv2.bias.data)

    self.act_fn = torch.nn.modules.activation.ReLU()

  def __call__(self, hidden_states):
    residual = hidden_states
    hidden_states = self.avg_pool(hidden_states)
    hidden_states = self.conv2(self.act_fn(self.conv1(hidden_states)))
    hidden_states = torch.clamp(0.2 * hidden_states + 0.5, min=0.0, max=1.0)
    return residual * hidden_states 

class tiny_PPOCRV6SmallDetResidualSqueezeExcitationLayer():
  def __init__(self, p):
    self.in_conv = torch.nn.Conv2d(
      in_channels=p.in_conv.in_channels,
      out_channels=p.in_conv.out_channels,
      kernel_size=p.in_conv.kernel_size,
      stride=p.in_conv.stride,
      padding=p.in_conv.padding,
      dilation=p.in_conv.dilation,
      groups=p.in_conv.groups,
      bias=False,
      padding_mode=p.in_conv.padding_mode,
    )
    self.in_conv.weight.data.copy_(p.in_conv.weight.data)
    self.squeeze_excitation_block = tiny_PPOCRV6SmallDetSqueezeExcitationModule(p.squeeze_excitation_block)

  def __call__(self, hidden_states):
    hidden_states = self.in_conv(hidden_states)
    hidden_states = hidden_states + self.squeeze_excitation_block(hidden_states)
    return hidden_states

class tiny_PPOCRV6SmallDetNeck():
  def __init__(self, p):
    self.insert_conv = []
    for i in range(len(p.insert_conv)): self.insert_conv.append(tiny_PPOCRV6SmallDetResidualSqueezeExcitationLayer(p.insert_conv[i]))

    self.input_conv = []
    for i in range(len(p.input_conv)):
      self.input_conv.append(tiny_PPOCRV6SmallDetDepthwiseSeparableConvLayer(p.input_conv[i]))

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
  def __init__(self, p):
    self.avg_pool = torch.nn.AdaptiveAvgPool2d(output_size=p.avg_pool.output_size)
    self.convolutions = []
    self.convolutions.append(torch.nn.Conv2d(
      in_channels=p.convolutions[0].in_channels,
      out_channels=p.convolutions[0].out_channels,
      kernel_size=p.convolutions[0].kernel_size,
      stride=p.convolutions[0].stride,
      padding=p.convolutions[0].padding,
      dilation=p.convolutions[0].dilation,
      groups=p.convolutions[0].groups,
      bias=True,
      padding_mode=p.convolutions[0].padding_mode,
    ))
    self.convolutions[0].weight.data.copy_(p.convolutions[0].weight.data)
    self.convolutions[0].bias.data.copy_(p.convolutions[0].bias.data)

    self.convolutions.append(torch.nn.modules.activation.ReLU())
    self.convolutions.append(torch.nn.Conv2d(
      in_channels=p.convolutions[2].in_channels,
      out_channels=p.convolutions[2].out_channels,
      kernel_size=p.convolutions[2].kernel_size,
      stride=p.convolutions[2].stride,
      padding=p.convolutions[2].padding,
      dilation=p.convolutions[2].dilation,
      groups=p.convolutions[2].groups,
      bias=True,
      padding_mode=p.convolutions[2].padding_mode,
    ))
    self.convolutions[2].weight.data.copy_(p.convolutions[2].weight.data)
    self.convolutions[2].bias.data.copy_(p.convolutions[2].bias.data)
    self.convolutions.append(torch.nn.modules.activation.Hardsigmoid())

  def __call__(self, hidden_state):
    residual = hidden_state
    hidden_state = self.avg_pool(hidden_state)
    for layer in self.convolutions: hidden_state = layer(hidden_state)
    hidden_state = residual * hidden_state
    return hidden_state

class tiny_PPLCNetV4DepthwiseSeparableConvLayer():
  def __init__(self, p, conv2d=False, tok_sq=False, ReLu=False, has_residual=False, token_conv_in_channels=None):
    if conv2d:
      self.token_conv = torch.nn.Conv2d(
        in_channels=p.token_conv.in_channels,
        out_channels=p.token_conv.out_channels,
        kernel_size=p.token_conv.kernel_size,
        stride=p.token_conv.stride,
        padding=p.token_conv.padding,
        dilation=p.token_conv.dilation,
        groups=p.token_conv.groups,
        bias=True,
        padding_mode=p.token_conv.padding_mode,
      )
      self.token_conv.weight.data.copy_(p.token_conv.weight.data)
      self.token_conv.bias.data.copy_(p.token_conv.bias.data)
    else:
      self.token_conv = tiny_PPLCNetV4ConvLayer(p.token_conv, ReLU=ReLu, conv_in_channels=token_conv_in_channels or p.token_conv.convolution.in_channels, conv_out_channels=p.token_conv.convolution.out_channels)
    if tok_sq:
      self.token_squeeze_excitation = None
    else:
      self.token_squeeze_excitation = tiny_PPLCNetV4SqueezeExcitationModule(p.token_squeeze_excitation)

    self.channel_conv1 = tiny_PPLCNetV4ConvLayer(p.channel_conv1, ReLU=False, conv_in_channels=p.channel_conv1.convolution.in_channels, conv_out_channels=p.channel_conv1.convolution.out_channels)
    self.channel_conv2 = tiny_PPLCNetV4ConvLayer(p.channel_conv2, ReLU=False, conv_in_channels=p.channel_conv2.convolution.in_channels, conv_out_channels=p.channel_conv2.convolution.out_channels)
    self.channel_act_fn = torch.nn.GELU()
    self.has_residual = has_residual

  def __call__(self, hidden_states: torch.Tensor) -> torch.Tensor:
    hidden_states = self.token_conv(hidden_states)
    if self.token_squeeze_excitation is not None: hidden_states = self.token_squeeze_excitation(hidden_states)
    residual = hidden_states
    hidden_states = self.channel_conv1(hidden_states)
    hidden_states = self.channel_act_fn(hidden_states)
    hidden_states = self.channel_conv2(hidden_states)
    hidden_states = residual + hidden_states if self.has_residual else hidden_states
    return hidden_states

class tiny_PPLCNetV4Block():
  def __init__(self): pass

  def __call__(self, hidden_states):
    for block in self.blocks: hidden_states = block(hidden_states)
    return hidden_states

class tiny_PPLCNetV4ConvLayer():
  def __init__(self, p, ReLU=True, conv_in_channels=32, conv_out_channels=64):
    self.convolution = torch.nn.Conv2d(
        in_channels=conv_in_channels,
        out_channels=conv_out_channels,
        kernel_size=p.convolution.kernel_size,
        stride=p.convolution.stride,
        padding=p.convolution.padding,
        dilation=p.convolution.dilation,
        groups=p.convolution.groups,
        bias=False,
        padding_mode=p.convolution.padding_mode,
    )
    self.convolution.weight.data.copy_(p.convolution.weight.data)
    self.normalization = torch.nn.BatchNorm2d(
      num_features=p.normalization.num_features,
      eps=p.normalization.eps,
      momentum=p.normalization.momentum,
      affine=p.normalization.affine,
      bias=p.normalization.bias is not None,
      track_running_stats=p.normalization.track_running_stats,
      device=p.normalization.running_mean.device,
      dtype=p.normalization.running_mean.dtype,
    )

    # todo...
    with torch.no_grad():
      self.normalization.weight.copy_(p.normalization.weight)
      self.normalization.bias.copy_(p.normalization.bias)
      self.normalization.running_mean.copy_(p.normalization.running_mean)
      self.normalization.running_var.copy_(p.normalization.running_var)
    self.normalization.train(p.normalization.training)

    self.activation = torch.nn.ReLU() if ReLU else torch.nn.Identity()

  def __call__(self, input):
    hidden_state = self.convolution(input)
    hidden_state = self.normalization(hidden_state)
    hidden_state = self.activation(hidden_state)
    return hidden_state

class tiny_PPLCNetV4SmallStem():
  def __init__(self, p):
    self.conv1 = tiny_PPLCNetV4ConvLayer(p.conv1, ReLU=False, conv_in_channels=3, conv_out_channels=p.conv1.convolution.out_channels)
    self.conv2 = tiny_PPLCNetV4ConvLayer(p.conv2, ReLU=False, conv_in_channels=24, conv_out_channels=p.conv2.convolution.out_channels)
    self.act_fn = torch.nn.GELU()

  def __call__(self, hidden_states):
    hidden_states = self.conv1(hidden_states)
    hidden_states = self.act_fn(hidden_states)
    hidden_states = self.conv2(hidden_states)
    return hidden_states

class tiny_PPLCNetV4LargeStem():
  def __init__(self, p):
    self.stem1 = tiny_PPLCNetV4ConvLayer(p.stem1, ReLU=True, conv_in_channels=3, conv_out_channels=p.stem1.convolution.out_channels)
    self.stem2a = tiny_PPLCNetV4ConvLayer(p.stem2a, ReLU=True, conv_in_channels=p.stem2a.convolution.in_channels, conv_out_channels=p.stem2a.convolution.out_channels)
    self.stem2b = tiny_PPLCNetV4ConvLayer(p.stem2b, ReLU=True, conv_in_channels=p.stem2b.convolution.in_channels, conv_out_channels=p.stem2b.convolution.out_channels)

    self.pool = torch.nn.MaxPool2d(kernel_size=2, stride=1, padding=0, dilation=1, return_indices=False, ceil_mode=True)
    
    self.stem3 = tiny_PPLCNetV4ConvLayer(p.stem3, ReLU=True, conv_in_channels=p.stem3.convolution.in_channels, conv_out_channels=p.stem3.convolution.out_channels)
    self.stem4 = tiny_PPLCNetV4ConvLayer(p.stem4, ReLU=True, conv_in_channels=p.stem4.convolution.in_channels, conv_out_channels=p.stem4.convolution.out_channels)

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
  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.head = tiny_PPOCRV6SmallDetHead(ocr.paddlex_pipeline._pipeline.text_det_model.infer.head)


  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model = Blank()
  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone = Blank()
  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder = Blank()
  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.blocks = []

  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.blocks.append(tiny_PPLCNetV4Block())

  p = ocr.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.blocks[0]
  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.blocks[0].blocks = []

  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.blocks[0].blocks.append(tiny_PPLCNetV4DepthwiseSeparableConvLayer(p.blocks[0], conv2d=True, tok_sq=False, ReLu=False, has_residual=True, token_conv_in_channels=None))
  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.blocks[0].blocks.append(tiny_PPLCNetV4DepthwiseSeparableConvLayer(p.blocks[1], conv2d=True, tok_sq=True, ReLu=False, has_residual=True, token_conv_in_channels=None))


  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.blocks.append(tiny_PPLCNetV4Block())
  p = ocr.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.blocks[1]
  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.blocks[1].blocks = []
  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.blocks[1].blocks.append(tiny_PPLCNetV4DepthwiseSeparableConvLayer(p.blocks[0], conv2d=False, tok_sq=True, ReLu=False, has_residual=False, token_conv_in_channels=32))
  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.blocks[1].blocks.append(tiny_PPLCNetV4DepthwiseSeparableConvLayer(p.blocks[1], conv2d=True, tok_sq=False, ReLu=False, has_residual=True, token_conv_in_channels=None))
  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.blocks[1].blocks.append(tiny_PPLCNetV4DepthwiseSeparableConvLayer(p.blocks[2], conv2d=True, tok_sq=True, ReLu=False, has_residual=True, token_conv_in_channels=None))

  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.blocks.append(tiny_PPLCNetV4Block())
  p = ocr.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.blocks[2]
  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.blocks[2].blocks = []

  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.blocks[2].blocks.append(tiny_PPLCNetV4DepthwiseSeparableConvLayer(p.blocks[0], conv2d=False, tok_sq=True, ReLu=False, has_residual=False, token_conv_in_channels=None))
  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.blocks[2].blocks.append(tiny_PPLCNetV4DepthwiseSeparableConvLayer(p.blocks[1], conv2d=True, tok_sq=False, ReLu=False, has_residual=True, token_conv_in_channels=48))
  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.blocks[2].blocks.append(tiny_PPLCNetV4DepthwiseSeparableConvLayer(p.blocks[2], conv2d=True, tok_sq=True, ReLu=False, has_residual=True, token_conv_in_channels=48))
  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.blocks[2].blocks.append(tiny_PPLCNetV4DepthwiseSeparableConvLayer(p.blocks[3], conv2d=True, tok_sq=False, ReLu=False, has_residual=True, token_conv_in_channels=48))
  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.blocks[2].blocks.append(tiny_PPLCNetV4DepthwiseSeparableConvLayer(p.blocks[4], conv2d=True, tok_sq=True, ReLu=False, has_residual=True, token_conv_in_channels=48))

  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.blocks.append(tiny_PPLCNetV4Block())
  p = ocr.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.blocks[3]
  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.blocks[3].blocks = []
  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.blocks[3].blocks.append(tiny_PPLCNetV4DepthwiseSeparableConvLayer(p.blocks[0], conv2d=False, tok_sq=True, ReLu=False, has_residual=False, token_conv_in_channels=64))
  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.blocks[3].blocks.append(tiny_PPLCNetV4DepthwiseSeparableConvLayer(p.blocks[1], conv2d=True, tok_sq=False, ReLu=False, has_residual=True, token_conv_in_channels=None))
  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.blocks[3].blocks.append(tiny_PPLCNetV4DepthwiseSeparableConvLayer(p.blocks[2], conv2d=True, tok_sq=True, ReLu=False, has_residual=True, token_conv_in_channels=None))

  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.convolution = tiny_PPLCNetV4LargeStem(p=ocr.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.convolution)
  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.neck = tiny_PPOCRV6SmallDetNeck(p=ocr.paddlex_pipeline._pipeline.text_det_model.infer.model.neck)

  ocr2.paddlex_pipeline._pipeline.text_rec_model = Blank()
  ocr2.paddlex_pipeline._pipeline.text_rec_model.infer = tiny_PPOCRV6RecForTextRecognition(ocr.paddlex_pipeline._pipeline.text_rec_model.infer, size=size)

  # copy weights

  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.head.conv_final.weight.data.copy_(ocr.paddlex_pipeline._pipeline.text_det_model.infer.head.conv_final.weight.data)
  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.head.conv_final.bias.data.copy_(ocr.paddlex_pipeline._pipeline.text_det_model.infer.head.conv_final.bias.data)

  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.head.conv_up.convolution.weight.data.copy_(ocr.paddlex_pipeline._pipeline.text_det_model.infer.head.conv_up.convolution.weight.data)
  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.head.conv_up.convolution.bias.data.copy_(ocr.paddlex_pipeline._pipeline.text_det_model.infer.head.conv_up.convolution.bias.data)

  ocr2.paddlex_pipeline._pipeline.text_det_model.infer.head.conv_down.convolution.weight.data.copy_(ocr.paddlex_pipeline._pipeline.text_det_model.infer.head.conv_down.convolution.weight.data)

  #for i in range(len(ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.blocks)):
  #  for j in range(len(ocr2.paddlex_pipeline._pipeline.text_det_model.infer.model.backbone.encoder.blocks[i].blocks)):
  #    print(i,j, "ffs")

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