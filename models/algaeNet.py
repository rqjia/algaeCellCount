import torch
import torch.nn.functional as F
from torch import nn
from util.misc import (NestedTensor, nested_tensor_from_tensor_list,
                       accuracy, get_world_size, interpolate,
                       is_dist_avail_and_initialized)
from .backbone import build_backbone
from .matcher import build_matcher_crowd

class BackBone_Tail(nn.Module):
    def __init__(self, num_features_in, feature_list, num_classes = 2):
        super(BackBone_Tail, self).__init__()
        self._is_dcn = False
        layers = []
        self.num_classes = num_classes
        _feature_in = num_features_in  # 512
        for _feature_out in feature_list:  # [256,128,64]
            conv1 = nn.Conv2d(in_channels=_feature_in, out_channels=_feature_out,
                                   kernel_size=1, stride=1)  # squeeze channels
            layers += [conv1, nn.ReLU(inplace=True)]

            _feature_in = _feature_out
            if self._is_dcn and (_feature_out < 1000):
                conv2 = nn.Conv2d(_feature_in, _feature_out, kernel_size=3, padding=2, stride=1, dilation=2)
            else:
                conv2 = nn.Conv2d(_feature_in, _feature_out, kernel_size=3, padding=1)
            layers += [conv2, nn.ReLU(inplace=True)]
        self._backend_dcn = nn.Sequential(*layers)

        for _feature_out in feature_list:  # [256,128,64]
            conv1 = nn.Conv2d(in_channels=_feature_in, out_channels=_feature_out,
                              kernel_size=1, stride=1)  # squeeze channels
            layers += [conv1, nn.ReLU(inplace=True)]

            _feature_in = _feature_out
            conv2 = nn.Conv2d(_feature_in, _feature_out, kernel_size=3, padding=1)
            layers += [conv2, nn.ReLU(inplace=True)]
        self._backend = nn.Sequential(*layers)

        self.out_fuse_1x1 = nn.Conv2d(feature_list[-1], int(feature_list[-1]), kernel_size=1)
        self.output_fuse_3x3 = nn.Conv2d(int(feature_list[-1]), feature_list[-1], kernel_size=3, padding=1)

        self.output_cls = nn.Conv2d(feature_list[-1], int(feature_list[-1]/2), kernel_size=1)
        self.output_cls_ = nn.Conv2d(int(feature_list[-1]/2), self.num_classes, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.output_cls_act = nn.Sigmoid()

        self.output_cell_map = nn.Conv2d(feature_list[-1], int(feature_list[-1]/2), kernel_size=1)
        self.output_cell_map_ = nn.Conv2d(int(feature_list[-1]/2), 1, kernel_size=3, padding=1)

    def forward(self, x):
        out = self._backend_dcn(x)
       
        out = self.out_fuse_1x1(out)
        out = self.output_fuse_3x3(out)

        out_cls = self.output_cls(out)
        out_cls = self.relu(out_cls)
        out_cls = self.output_cls_(out_cls)

        out_cell_map = self.output_cell_map(out)
        out_cell_map = self.relu(out_cell_map)
        out_cell_map = self.output_cell_map_(out_cell_map)

        return out_cls, out_cell_map

class Decoder(nn.Module):
    def __init__(self, C3_size, C4_size, C5_size, feature_size=256):
        super(Decoder, self).__init__()
        self._is_cbam = False
        self._cbam1 = CBAM.CBAM(512)
        self._cbam2 = CBAM.CBAM(512)
        self._cbam3 = CBAM.CBAM(512)
        self._is_dcn = False
        # upsample C5 to get P5 from the FPN paper
        self.P5_1 = nn.Conv2d(C5_size, feature_size, kernel_size=1, stride=1, padding=0)
        self.P5_2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, stride=1, padding=1)
        self.P5_upsampled = nn.Upsample(scale_factor=2, mode='nearest')
        self.P5_3 = nn.Conv2d(feature_size, feature_size, kernel_size=3, stride=1, padding=1)
        self.P5_dcn = DcnV2.DeformableConvBlock(feature_size, feature_size)

        # add P5 elementwise to C4
        self.P4_1 = nn.Conv2d(C4_size, feature_size, kernel_size=1, stride=1, padding=0)
        self.P4_2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, stride=1, padding=1)
        self.P4_upsampled = nn.Upsample(scale_factor=2, mode='nearest')
        self.P4_3 = nn.Conv2d(feature_size, feature_size, kernel_size=3, stride=1, padding=1)
        self.P4_dcn = DcnV2.DeformableConvBlock(feature_size, feature_size)

        # add P4 elementwise to C3
        self.P3_1 = nn.Conv2d(C3_size, feature_size, kernel_size=1, stride=1, padding=0)
        self.P3_2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, stride=1, padding=1)
        self.P3_upsampled = nn.Upsample(scale_factor=2, mode='nearest')
        self.P3_3 = nn.Conv2d(feature_size, feature_size, kernel_size=3, stride=1, padding=1)
        self.P3_dcn = DcnV2.DeformableConvBlock(feature_size, feature_size)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, inputs):
        C3, C4, C5 = inputs
        P5_x = self.P5_1(C5)
        P5_x = self.relu(P5_x)
        if self._is_cbam:
            P5_x = self._cbam1(P5_x)
        P5_x = self.P5_2(P5_x)
        P5_x = self.relu(P5_x)
        if self._is_dcn:
            P5_x = self.P5_dcn(P5_x)
        P5_upsampled_x = self.P5_upsampled(P5_x)
        P5_x = self.P5_3(P5_upsampled_x)
        P5_x = self.relu(P5_x)

        P4_x = self.P4_1(C4)
        P4_x = self.relu(P4_x)
        if self._is_cbam:
            P4_x = self._cbam2(P4_x)
        P4_x = self.P4_2(P4_x)
        P4_x = self.relu(P4_x)
        if self._is_dcn:
            P4_x = self.P4_dcn(P4_x)
        P4_x = P5_x + P4_x
        P4_upsampled_x = self.P4_upsampled(P4_x)
        P4_x = self.P4_3(P4_upsampled_x)
        P4_x = self.relu(P4_x)

        P3_x = self.P3_1(C3)
        P3_x = self.relu(P3_x)
        if self._is_cbam:
            P3_x = self._cbam3(P3_x)
        P3_x = self.P3_2(P3_x)
        P3_x = self.relu(P3_x)
        if self._is_dcn:
            P3_x = self.P3_dcn(P3_x)
        P3_x = P4_x + P3_x
        P3_x = self.P3_3(P3_x)
        P3_x = self.relu(P3_x)
        return [P3_x, P4_x, P5_x]

class AlgaeNet(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.fpn = Decoder(512, 1024, 2048, feature_size=512)
        self.backend = BackBone_Tail(num_features_in=512, feature_list=[256,128,64])

    def forward(self, samples: NestedTensor):
        output_algae_cls, features = self.backbone(samples)
        features_fpn = self.fpn([features[2], features[3], features[4]])
        out_loc_cls, out_cell_map = self.backend(features_fpn[0])

        out_cell_map = out_cell_map.permute(0, 2, 3, 1)
        batch_size, width, height, _ = out_cell_map.shape
        out_cell_map = out_cell_map.view(batch_size, width, height)

        out_loc_cls = out_loc_cls.permute(0, 2, 3, 1)
        batch_size, width, height, classes = out_loc_cls.shape
        out_loc_cls_ = out_loc_cls.contiguous().view(batch_size, width*height, classes)

        _tmp = torch.nn.functional.softmax(out_loc_cls, -1)
        scores_loc_cls = _tmp[:, :, :, 1]
        predicted_loc_cls = torch.zeros((batch_size, width, height)).to(out_cell_map.device)
        loc_index = torch.where(scores_loc_cls > 0.5)

        if len(loc_index) > 0:
            _batch, _row, _col = loc_index
            for _idx in range(len(_batch)):
                predicted_loc_cls[_batch[_idx]][_row[_idx]][_col[_idx]] = 1

        out_cell_number = torch.sum(torch.multiply(predicted_loc_cls, out_cell_map), dim=[1,2])
        out = {'pred_loc_cls': out_loc_cls_, 'pred_cell_map': out_cell_map,  'pred_algae_cls':output_algae_cls, 'pred_cell_number':out_cell_number, 'predicted_loc_cls':predicted_loc_cls}
        return out

class SetCriterion_Crowd(nn.Module):
    def __init__(self, num_classes, weight_dict, eos_coef, losses):
        super().__init__()
        self.num_classes = num_classes
        self.weight_dict = weight_dict
        self.eos_coef = eos_coef
        self.losses = losses
        empty_weight = torch.ones(self.num_classes + 1)
        empty_weight[0] = self.eos_coef
        self.register_buffer('empty_weight', empty_weight)

        self.loss_func_cell_map = nn.MSELoss(size_average=False) # FocalMSE
        self.loss_func_loc_cls = nn.CrossEntropyLoss()

        self.loss_func_algae_cls = nn.CrossEntropyLoss()
        self.loss_func_cell_number = nn.SmoothL1Loss()

    def loss_loc_cls(self, outputs, targets):
        src_logits = outputs['pred_loc_cls'] # batch, h*w
        target_loc_cls = targets['loc_cls'] # batch, h*w, 2
        src_logits = src_logits.view(-1, 2)
        target_loc_cls = target_loc_cls.view(-1)
        loss_ce = F.cross_entropy(src_logits, target_loc_cls.to(src_logits.device).long()) # , self.empty_weight
        losses = {'loss_loc_cls': loss_ce}
        return losses

    def loss_cell_map(self, outputs, targets):
        assert 'pred_cell_map' in outputs
        output_cell_map = outputs['pred_cell_map']
        target_cell_map = targets['cell_map'].type(torch.FloatTensor).unsqueeze(0)
        target_cell_map = target_cell_map.view(output_cell_map.shape[0], output_cell_map.shape[1], output_cell_map.shape[2])
        loss_cell_map = self.loss_func_cell_map(output_cell_map, target_cell_map.to(output_cell_map.device))
        losses = {}
        losses['loss_cell_map'] = loss_cell_map
        return losses

    def loss_algae_cls(self, outputs, targets):
        algae_logits = outputs['pred_algae_cls']
        target_algae = targets['cls'].long() # batch, number_of_classes
        loss_algae_cls = self.loss_func_algae_cls(algae_logits, target_algae)
        losses = {'loss_algae_cls': loss_algae_cls}
        return losses

    def loss_cell_number(self, outputs, targets):
        output_cell_number = outputs['pred_cell_number']
        target_cell_map = targets['cell_map'].type(torch.FloatTensor)
        target_cell_number = torch.sum(target_cell_map, dim=[1,2]).to(output_cell_number.device)

        loss_cell_number = self.loss_func_cell_number(output_cell_number, target_cell_number)

        losses = {'loss_cell_number': loss_cell_number}
        return losses


    def get_loss(self, loss, outputs, targets, **kwargs):
        loss_map = {
            'loss_loc_cls': self.loss_loc_cls,
            'loss_cell_map': self.loss_cell_map,
            'loss_algae_cls': self.loss_algae_cls,
            'loss_cell_number':self.loss_cell_number
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, **kwargs)

    def forward(self, outputs, targets):
        tgt_cell_map = torch.stack([v["cell_map"] for v in targets])  # batch_size, h,w
        tgt_loc_cls = torch.stack([v["loc_cls"] for v in targets]) # batch_size, h,w

        tgt_loc_cls = tgt_loc_cls.contiguous().view(tgt_loc_cls.shape[0], -1)


        tgt_cls = torch.cat([v["cls"] for v in targets])
        _target = {'cell_map':tgt_cell_map, 'loc_cls':tgt_loc_cls, 'cls':tgt_cls}
        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, _target))
        return losses

def build(args, training, num_cls=1000):
    backbone = build_backbone(args, num_cls)
    model = AlgaeNet(backbone)
    if not training:
        return model
    weight_dict = {'loss_loc_cls': 1, 'loss_cell_map': 0.01, 'loss_algae_cls': 1, 'loss_cell_number':0}
    losses = ['loss_loc_cls', 'loss_cell_map', 'loss_algae_cls', 'loss_cell_number']

    num_classes = num_cls  
    criterion = SetCriterion_Crowd(num_classes, weight_dict=weight_dict, eos_coef=args.eos_coef, losses=losses)
    return model, criterion
