# Copyright (c) OpenMMLab. All rights reserved.
import torch.nn as nn
import torch.nn.functional as F

from mmdet.registry import MODELS
from mmengine.model import BaseModule
from mmcv.cnn import build_norm_layer, ConvModule
from mmcv.cnn.bricks import DropPath, Dropout, build_activation_layer
import torch


class DBCM(BaseModule):
    def __init__(self, in_channels, kernel_size=1, bias=False, kernel_merged=False, expansion_ratio=2):
        super(DBCM, self).__init__()
        self.kernel_sizes = [7, 5]
        self.dilates = [1, 1]
        self.expand_channels = in_channels * expansion_ratio
        self.origin_conv = nn.Conv2d(in_channels, self.expand_channels, kernel_size, stride=1, padding=kernel_size // 2,
                                     dilation=1, groups=1, bias=True)
        self.deploy = kernel_merged

        if not self.deploy:
            self.largek1 = nn.Conv2d(self.expand_channels, self.expand_channels, kernel_size=self.kernel_sizes[0],
                                     stride=1,
                                     padding=self.kernel_sizes[0] // 2,
                                     dilation=self.dilates[0], groups=self.expand_channels, bias=bias)
            self.largek1_bn = \
                build_norm_layer(cfg=dict(type='BN', requires_grad=True), num_features=self.expand_channels)[1]

            self.largek2 = nn.Conv2d(self.expand_channels, self.expand_channels, kernel_size=(1, self.kernel_sizes[1]),
                                     stride=1,
                                     padding=(0, ((self.dilates[1] * (self.kernel_sizes[1] - 1) + 1) // 2)),
                                     dilation=self.dilates[1], groups=self.expand_channels, bias=bias)
            self.largek2_bn = \
                build_norm_layer(cfg=dict(type='BN', requires_grad=True), num_features=self.expand_channels)[1]

            self.largek3 = nn.Conv2d(self.expand_channels, self.expand_channels, kernel_size=(self.kernel_sizes[1], 1),
                                     stride=1,
                                     padding=(((self.dilates[1] * (self.kernel_sizes[1] - 1) + 1) // 2), 0),
                                     dilation=self.dilates[1], groups=self.expand_channels, bias=bias)
            self.largek3_bn = \
                build_norm_layer(cfg=dict(type='BN', requires_grad=True), num_features=self.expand_channels)[1]

            self.smallk4 = nn.Conv2d(self.expand_channels, self.expand_channels, 1, stride=1, padding=0,
                                     dilation=1, groups=1, bias=bias)
            self.smallk4_bn = \
                build_norm_layer(cfg=dict(type='BN', requires_grad=True), num_features=self.expand_channels)[1]

            self.gelu = nn.GELU()

            self.point_conv = nn.Conv2d(self.expand_channels, in_channels, kernel_size, stride=1,
                                        padding=kernel_size // 2,
                                        dilation=1, groups=1, bias=True)
        else:
            self.fused_conv = nn.Conv2d(self.expand_channels, self.expand_channels, kernel_size=self.kernel_sizes[0],
                                        stride=1,
                                        padding=self.kernel_sizes[0] // 2,
                                        dilation=self.dilates[0], groups=self.expand_channels, bias=bias)
            self.small_conv = nn.Conv2d(self.expand_channels, self.expand_channels, 1, stride=1, padding=0,
                                        dilation=1, groups=1, bias=bias)

    def forward(self, x):
        out = self.origin_conv(x)
        out = self.gelu(out)

        if self.deploy:
            out = self.fused_conv(out) + self.small_conv(out)
        else:
            out = (out + self.largek1_bn(self.largek1(out)) + self.largek2_bn(self.largek2(out)) +
                   self.largek3_bn(self.largek3(out)) + self.smallk4_bn(self.smallk4(out)))
        out = self.point_conv(out)

        return out

    def _fuse_bn(self, conv, bn):
        conv_bias = 0 if conv.bias is None else conv.bias
        std = (bn.running_var + bn.eps).sqrt()
        return conv.weight * (bn.weight / std).reshape(-1, 1, 1, 1), bn.bias + (
                conv_bias - bn.running_mean) * bn.weight / std

    def _add_to_square_kernel(self, square_kernel, strip_kernel):
        strip_h = strip_kernel.size(2)
        strip_w = strip_kernel.size(3)
        square_h = square_kernel.size(2)
        square_w = square_kernel.size(3)
        square_kernel[:, :, square_h // 2 - strip_h // 2: square_h // 2 - strip_h // 2 + strip_h,
        square_w // 2 - strip_w // 2: square_w // 2 - strip_w // 2 + strip_w] += strip_kernel

    def get_identity_kernel(self, in_channels, groups=1):
        identity_kernel = torch.zeros((in_channels, in_channels // groups, self.kernel_sizes[0], self.kernel_sizes[0]))
        identity_kernel[:, 0, self.kernel_sizes[0] // 2, self.kernel_sizes[0] // 2] = 1.0
        return identity_kernel

    def get_equivalent_kernel_bias(self):
        largek1_k, largek1_b = self._fuse_bn(self.largek1, self.largek1_bn)
        largek2_k, largek2_b = self._fuse_bn(self.largek2, self.largek2_bn)
        largek3_k, largek3_b = self._fuse_bn(self.largek3, self.largek3_bn)
        id_k = self.get_identity_kernel(self.expand_channels, groups=self.expand_channels).to(largek1_k.device)
        id_b = torch.zeros(self.expand_channels, device=largek1_k.device)
        self._add_to_square_kernel(largek1_k, largek2_k)
        self._add_to_square_kernel(largek1_k, largek3_k)
        # self._add_to_square_kernel(largek1_k, smallk4_k)
        self._add_to_square_kernel(largek1_k, id_k)
        return largek1_k, largek1_b + largek2_b + largek3_b + id_b

    def merge_branches(self):
        fused_k, fused_b = self.get_equivalent_kernel_bias()
        self.deploy = True
        self.fused_conv = nn.Conv2d(in_channels=self.largek1.in_channels, out_channels=self.largek1.out_channels,
                                    kernel_size=self.largek1.kernel_size, stride=self.largek1.stride,
                                    padding=self.largek1.padding, dilation=self.largek1.dilation,
                                    groups=self.largek1.groups, bias=True, padding_mode=self.largek1.padding_mode)

        self.small_conv = nn.Conv2d(in_channels=self.smallk4.in_channels, out_channels=self.smallk4.out_channels,
                                    kernel_size=self.smallk4.kernel_size, stride=self.smallk4.stride,
                                    padding=self.smallk4.padding, dilation=self.smallk4.dilation,
                                    groups=self.smallk4.groups, bias=True, padding_mode=self.smallk4.padding_mode)

        smallk4_k, smallk4_b = self._fuse_bn(self.smallk4, self.smallk4_bn)
        self.__delattr__('largek1')
        self.__delattr__('largek1_bn')
        self.__delattr__('largek2')
        self.__delattr__('largek2_bn')
        self.__delattr__('largek3')
        self.__delattr__('largek3_bn')
        self.__delattr__('smallk4')
        self.__delattr__('smallk4_bn')
        self.fused_conv.weight.data = fused_k
        self.fused_conv.bias.data = fused_b
        self.small_conv.weight.data = smallk4_k
        self.small_conv.bias.data = smallk4_b


class ConvFFN(BaseModule):
    def __init__(self, in_channels, out_channels, mlp_ratio=4, bias=True, drop=0.):
        super(ConvFFN, self).__init__()
        hidden_channels = in_channels * mlp_ratio
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=1, stride=1, padding=0, bias=bias)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=1, padding=1,
                               groups=hidden_channels, bias=bias)
        self.act = build_activation_layer(dict(type='GELU'))
        self.conv3 = nn.Conv2d(hidden_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=bias)
        self.drop = Dropout(drop_prob=drop)

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.act(out)
        out = self.drop(out)
        out = self.conv3(out)

        return out


class Scale(BaseModule):
    def __init__(self, dim, init_value=1.0, trainable=True):
        super(Scale, self).__init__()
        self.shape = (dim, 1, 1)
        self.scale = nn.Parameter(init_value * torch.ones(dim), requires_grad=trainable)

    def forward(self, x):
        return x * self.scale.view(self.shape)


class FRB(BaseModule):
    def __init__(self, in_channels, out_channels, drop_path, layer_scale_init_value=False, res_scale_init_value=None,
                 expansion_ratio=2):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(in_channels)
        self.attention = DBCM(in_channels=in_channels, kernel_size=1, bias=False,
                              expansion_ratio=expansion_ratio)
        self.mlp = ConvFFN(in_channels, out_channels, mlp_ratio=4, bias=True, drop=0.)
        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.layer_scale1 = Scale(dim=out_channels,
                                  init_value=layer_scale_init_value) if layer_scale_init_value else nn.Identity()
        self.res_scale1 = Scale(dim=out_channels,
                                init_value=res_scale_init_value) if res_scale_init_value else nn.Identity()

        self.norm2 = nn.BatchNorm2d(in_channels)
        self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.layer_scale2 = Scale(dim=out_channels,
                                  init_value=layer_scale_init_value) if layer_scale_init_value else nn.Identity()
        self.res_scale2 = Scale(dim=out_channels,
                                init_value=res_scale_init_value) if res_scale_init_value else nn.Identity()

    def forward(self, x):
        x = self.res_scale1(x) + self.layer_scale1(self.drop_path1(self.attention(self.norm1(x))))
        x = self.res_scale2(x) + self.layer_scale2(self.drop_path2(self.mlp(self.norm2(x))))
        return x


class CLFIM(BaseModule):
    def __init__(self, dim, kernel_size, expand_ratio=2):
        super().__init__()
        self.hlf_f = nn.Conv2d(dim, dim, 1)
        self.hlf_l = nn.Conv2d(dim, dim, 1)
        self.norm = nn.BatchNorm2d(dim)
        self.att = nn.Sequential(
            nn.Conv2d(dim, dim, 1),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        )
        self.v = nn.Conv2d(dim, dim, 1)
        self.proj = nn.Conv2d(dim, dim, 1)
        self.h_fam = FRB(dim, dim, drop_path=0., layer_scale_init_value=False, res_scale_init_value=1.0,
                         expansion_ratio=expand_ratio)
        self.c_h_norm = nn.BatchNorm2d(dim)
        self.k = nn.Conv2d(dim, dim, 1)

        self.c_l_norm = nn.BatchNorm2d(dim)
        self.k_l = nn.Conv2d(dim, dim, 1)
        self.norm_l = nn.BatchNorm2d(dim)
        self.v_l = nn.Conv2d(dim, dim, 1)
        self.proj_l = nn.Conv2d(dim, dim, 1)
        self.att_l = nn.Sequential(
            nn.Conv2d(dim, dim, 1),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        )

    def forward(self, x):
        c5, c4, c3, c2 = x[3], x[2], x[1], x[0]
        B, C, H, W = c3.shape
        c5_up = F.interpolate(c5, size=(H, W), mode='bilinear', align_corners=False)
        c4_up = F.interpolate(c4, size=(H, W), mode='bilinear', align_corners=False)
        c_hl = self.hlf_f(c5_up + c4_up)
        c_h = self.h_fam(c_hl)

        c3_h = self.c_h_norm(c_h)
        c3 = self.norm(c3)
        c3_v = self.v(c3)
        c3_k = self.k(c3)
        c3_improved = self.att(c3_h) * c3_k + c3_v
        c3_improved = self.proj(c3_improved)

        B, C, H, W = c2.shape
        c_l = F.interpolate(c_h, size=(H, W), mode='bilinear', align_corners=False)
        c_l = self.hlf_l(c_l)

        c_l = self.c_l_norm(c_l)
        c2 = self.norm_l(c2)
        c2_v = self.v_l(c2)
        c2_k = self.k_l(c2)
        c2_improved = self.att_l(c_l) * c2_k + c2_v
        c2_improved = self.proj_l(c2_improved)

        output = [c2_improved, c3_improved, c4, c5]

        return output


class GRN(BaseModule):
    def __init__(self, in_channels, eps=1e-6):
        super().__init__()
        self.in_channels = in_channels
        self.gamma = nn.Parameter(torch.zeros(in_channels))
        self.beta = nn.Parameter(torch.zeros(in_channels))
        self.eps = eps

    def forward(self, x):
        gx = torch.norm(x, p=2, dim=(2, 3), keepdim=True)
        nx = gx / (gx.mean(dim=1, keepdim=True) + self.eps)
        x = self.gamma.view(1, -1, 1, 1) * (x * nx) + self.beta.view(1, -1, 1, 1) + x

        return x


class MSFFM(BaseModule):
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, init_cfg=None, kernel_merged=False):
        super(MSFFM, self).__init__(init_cfg)
        self.v1 = nn.Conv2d(in_channels, out_channels, 1, stride=1)
        self.large_v1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, kernel_size // 2, groups=out_channels,
                                  bias=True)
        self.deploy = kernel_merged
        self.out_channels = out_channels
        self.kernel_sizes = [9, 5, 3]
        if not self.deploy:
            self.v2 = nn.Conv2d(out_channels, out_channels, self.kernel_sizes[2], 1, 1, groups=out_channels, bias=False)
            self.bn_2 = nn.BatchNorm2d(out_channels)
            self.v3 = nn.Conv2d(out_channels, out_channels, kernel_size=self.kernel_sizes[0], stride=1, padding=9 // 2,
                                groups=out_channels,
                                bias=False)
            self.bn_3 = nn.BatchNorm2d(out_channels)
            self.v4 = nn.Conv2d(out_channels, out_channels, kernel_size=(self.kernel_sizes[1], 1), stride=1,
                                padding=(self.kernel_sizes[1] // 2, 0), groups=out_channels, bias=False)
            self.bn_4 = nn.BatchNorm2d(out_channels)
            self.v5 = nn.Conv2d(out_channels, out_channels, kernel_size=(1, self.kernel_sizes[1]), stride=1,
                                padding=(0, self.kernel_sizes[1] // 2), groups=out_channels, bias=False)
            self.bn_5 = nn.BatchNorm2d(out_channels)
        else:
            self.fused_large_conv = nn.Conv2d(out_channels, out_channels, kernel_size=9, stride=1, padding=9 // 2,
                                              groups=out_channels, bias=False)

        self.gelu = nn.GELU()
        self.v_attention = nn.Conv2d(out_channels, out_channels, kernel_size=1, stride=1)
        self.attention = nn.Conv2d(out_channels, out_channels, kernel_size=1, stride=1)
        self.v6 = nn.Conv2d(out_channels, out_channels, 1, 1, 0, groups=1, bias=False)
        self.bn_6 = nn.BatchNorm2d(out_channels)
        self.v7 = nn.Conv2d(out_channels, out_channels, 1, 1, 0, groups=1, bias=False)
        self.GRN = GRN(out_channels)

    def forward(self, input):
        feature_v1 = self.v1(input)
        feature = self.large_v1(feature_v1)
        if self.deploy:
            feature = self.fused_large_conv(feature)
        else:
            feature = (self.bn_2(self.v2(feature)) + self.bn_3(self.v3(feature)) + self.bn_4(self.v4(feature)) +
                       self.bn_5(self.v5(feature)) + feature)
        attention = self.v_attention(feature)
        out = self.attention(attention * feature_v1) + feature_v1
        out = self.bn_6(out)
        out = self.v6(out)
        out = self.gelu(out)
        out = self.GRN(out)
        out = self.v7(out)
        output = out + input
        return output

    def _fuse_bn(self, conv, bn):
        conv_bias = 0 if conv.bias is None else conv.bias
        std = (bn.running_var + bn.eps).sqrt()
        return conv.weight * (bn.weight / std).reshape(-1, 1, 1, 1), bn.bias + (
                conv_bias - bn.running_mean) * bn.weight / std

    def _add_to_square_kernel(self, square_kernel, strip_kernel):
        strip_h = strip_kernel.size(2)
        strip_w = strip_kernel.size(3)
        square_h = square_kernel.size(2)
        square_w = square_kernel.size(3)
        square_kernel[:, :, square_h // 2 - strip_h // 2: square_h // 2 - strip_h // 2 + strip_h,
        square_w // 2 - strip_w // 2: square_w // 2 - strip_w // 2 + strip_w] += strip_kernel

    def get_identity_kernel(self, in_channels, groups=1):
        identity_kernel = torch.zeros((in_channels, in_channels // groups, self.kernel_sizes[0], self.kernel_sizes[0]))
        identity_kernel[:, 0, self.kernel_sizes[0] // 2, self.kernel_sizes[0] // 2] = 1.0
        return identity_kernel

    def get_equivalent_kernel_bias(self):
        v2_k, v2_b = self._fuse_bn(self.v2, self.bn_2)
        v3_k, v3_b = self._fuse_bn(self.v3, self.bn_3)
        v4_k, v4_b = self._fuse_bn(self.v4, self.bn_4)
        v5_k, v5_b = self._fuse_bn(self.v5, self.bn_5)
        id_k = self.get_identity_kernel(self.out_channels, groups=self.out_channels).to(v3_k.device)
        id_b = torch.zeros(self.out_channels, device=v3_k.device)
        self._add_to_square_kernel(v3_k, v2_k)
        self._add_to_square_kernel(v3_k, v4_k)
        self._add_to_square_kernel(v3_k, v5_k)
        self._add_to_square_kernel(v3_k, id_k)
        return v3_k, v3_b + v2_b + v4_b + + v5_b + id_b

    def merge_branches(self):
        fused_k, fused_b = self.get_equivalent_kernel_bias()
        self.deploy = True
        self.fused_large_conv = nn.Conv2d(in_channels=self.v3.in_channels, out_channels=self.v3.out_channels,
                                          kernel_size=self.v3.kernel_size, stride=self.v3.stride,
                                          padding=self.v3.padding, dilation=self.v3.dilation,
                                          groups=self.v3.groups, bias=True, padding_mode=self.v3.padding_mode)

        self.__delattr__('v2')
        self.__delattr__('bn_2')
        self.__delattr__('v3')
        self.__delattr__('bn_3')
        self.__delattr__('v4')
        self.__delattr__('bn_4')
        self.__delattr__('v5')
        self.__delattr__('bn_5')
        self.fused_large_conv.weight.data = fused_k
        self.fused_large_conv.bias.data = fused_b


@MODELS.register_module()
class MSAGFPN(BaseModule):
    """
    Args:
        in_channels (List[int]): Number of input channels per scale.
        out_channels (int): Number of output channels (used at each scale)
        num_outs (int): Number of output scales.
        start_level (int): Index of the start input backbone level used to
            build the feature pyramid. Default: 0.
        end_level (int): Index of the end input backbone level (exclusive) to
            build the feature pyramid. Default: -1, which means the last level.
        add_extra_convs (bool | str): If bool, it decides whether to add conv
            layers on top of the original feature maps. Default to False.
            If True, it is equivalent to `add_extra_convs='on_input'`.
            If str, it specifies the source feature map of the extra convs.
            Only the following options are allowed

            - 'on_input': Last feat map of neck inputs (i.e. backbone feature).
            - 'on_lateral':  Last feature map after lateral convs.
            - 'on_output': The last output feature map after fpn convs.
        relu_before_extra_convs (bool): Whether to apply relu before the extra
            conv. Default: False.
        no_norm_on_lateral (bool): Whether to apply norm on lateral.
            Default: False.
        conv_cfg (dict): Config dict for convolution layer. Default: None.
        norm_cfg (dict): Config dict for normalization layer. Default: None.
        act_cfg (str): Config dict for activation layer in ConvModule.
            Default: None.
        init_cfg (dict or list[dict], optional): Initialization config dict.
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 num_outs,
                 start_level=0,
                 end_level=-1,
                 add_extra_convs=False,
                 relu_before_extra_convs=False,
                 no_norm_on_lateral=False,
                 conv_cfg=None,
                 norm_cfg=None,
                 act_cfg=None,
                 init_cfg=dict(
                     type='Xavier', layer='Conv2d', distribution='uniform')):
        super().__init__(init_cfg=init_cfg)
        assert isinstance(in_channels, list)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_ins = len(in_channels)
        self.num_outs = num_outs
        self.relu_before_extra_convs = relu_before_extra_convs
        self.no_norm_on_lateral = no_norm_on_lateral
        self.fp16_enabled = False

        if end_level == -1 or end_level == self.num_ins - 1:
            self.backbone_end_level = self.num_ins
            assert num_outs >= self.num_ins - start_level
        else:
            # if end_level is not the last level, no extra level is allowed
            self.backbone_end_level = end_level + 1
            assert end_level < self.num_ins
            assert num_outs == end_level - start_level + 1
        self.start_level = start_level
        self.end_level = end_level
        self.add_extra_convs = add_extra_convs
        assert isinstance(add_extra_convs, (str, bool))
        if isinstance(add_extra_convs, str):
            # Extra_convs_source choices: 'on_input', 'on_lateral', 'on_output'
            assert add_extra_convs in ('on_input', 'on_lateral', 'on_output')
        elif add_extra_convs:  # True
            self.add_extra_convs = 'on_input'

        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()
        self.downsample_convs = nn.ModuleList()
        self.pafpn_convs = nn.ModuleList()
        for i in range(self.start_level, self.backbone_end_level):
            l_conv = ConvModule(
                in_channels[i],
                out_channels,
                1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg if not self.no_norm_on_lateral else None,
                act_cfg=act_cfg,
                inplace=False)
            fpn_conv = MSFFM(out_channels, out_channels, kernel_size=7, stride=1)
            self.lateral_convs.append(l_conv)
            self.fpn_convs.append(fpn_conv)

        for i in range(self.start_level + 1, self.backbone_end_level):
            d_conv = ConvModule(
                out_channels,
                out_channels,
                3,
                stride=2,
                padding=1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg,
                inplace=False)
            pafpn_conv = MSFFM(out_channels, out_channels, kernel_size=7, stride=1)
            self.downsample_convs.append(d_conv)
            self.pafpn_convs.append(pafpn_conv)

        extra_levels = num_outs - self.backbone_end_level + self.start_level
        if self.add_extra_convs and extra_levels >= 1:
            for i in range(extra_levels):
                if i == 0 and self.add_extra_convs == 'on_input':
                    in_channels = self.in_channels[self.backbone_end_level - 1]
                else:
                    in_channels = out_channels
                extra_fpn_conv = ConvModule(
                    in_channels,
                    out_channels,
                    3,
                    stride=2,
                    padding=1,
                    conv_cfg=conv_cfg,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg,
                    inplace=False)
                self.fpn_convs.append(extra_fpn_conv)
        self.CLFIM = CLFIM(dim=out_channels, kernel_size=9, expand_ratio=2)
        # self.MSFFM_p2 = MSFFM(out_channels, out_channels, kernel_size=7, stride=1)

    def switch_to_deploy(self):
        for m in self.modules():
            if hasattr(m, 'merge_branches'):
                m.merge_branches()

    def forward(self, inputs):
        """Forward function."""
        assert len(inputs) == len(self.in_channels)

        # build laterals
        laterals = [
            lateral_conv(inputs[i + self.start_level])
            for i, lateral_conv in enumerate(self.lateral_convs)
        ]

        laterals = self.CLFIM(laterals)

        # build top-down path
        used_backbone_levels = len(laterals)
        for i in range(used_backbone_levels - 1, 0, -1):
            prev_shape = laterals[i - 1].shape[2:]
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=prev_shape, mode='bilinear', align_corners=False)

        # build outputs
        # part 1: from original levels
        inter_outs = [
            self.fpn_convs[i](laterals[i]) for i in range(used_backbone_levels)
        ]
        # inter_outs = self.LFIHFM(inter_outs)

        # part 2: add bottom-up path
        for i in range(0, used_backbone_levels - 1):
            # print(inter_outs[i].shape)
            inter_outs[i + 1] = inter_outs[i + 1] + \
                                self.downsample_convs[i](inter_outs[i])

        outs = []
        outs.append(inter_outs[0])
        outs.extend([
            self.pafpn_convs[i - 1](inter_outs[i]) for i in range(1, used_backbone_levels)
        ])

        # part 3: add extra levels
        if self.num_outs > len(outs):
            # use max pool to get more levels on top of outputs
            # (e.g., Faster R-CNN, Mask R-CNN)
            if not self.add_extra_convs:
                for i in range(self.num_outs - used_backbone_levels):
                    outs.append(F.max_pool2d(outs[-1], 1, stride=2))
            # add conv layers on top of original feature maps (RetinaNet)
            else:
                if self.add_extra_convs == 'on_input':
                    orig = inputs[self.backbone_end_level - 1]
                    outs.append(self.fpn_convs[used_backbone_levels](orig))
                elif self.add_extra_convs == 'on_lateral':
                    outs.append(self.fpn_convs[used_backbone_levels](
                        laterals[-1]))
                elif self.add_extra_convs == 'on_output':
                    outs.append(self.fpn_convs[used_backbone_levels](outs[-1]))
                else:
                    raise NotImplementedError
                for i in range(used_backbone_levels + 1, self.num_outs):
                    if self.relu_before_extra_convs:
                        outs.append(self.fpn_convs[i](F.relu(outs[-1])))
                    else:
                        outs.append(self.fpn_convs[i](outs[-1]))
        return tuple(outs)
