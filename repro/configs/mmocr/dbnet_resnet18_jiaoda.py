_base_ = [
    '../../../third_party/mmocr-main/configs/textdet/dbnet/dbnet_resnet18_fpnc_1200e_icdar2015.py',
]

_DATA_ROOT = '{{ fileDirname }}/../../../交大视觉印象数据集2026/object_detection'
_BACKBONE_CKPT = '{{ fileDirname }}/../../checkpoints/resnet18-f37072fd.pth'

jiaoda_textdet_train = dict(
    type='OCRDataset',
    data_root=_DATA_ROOT,
    ann_file='textdet_train.json',
    filter_cfg=dict(filter_empty_gt=True, min_size=16),
    pipeline=_base_.train_pipeline)

jiaoda_textdet_val = dict(
    type='OCRDataset',
    data_root=_DATA_ROOT,
    ann_file='textdet_val.json',
    test_mode=True,
    pipeline=_base_.test_pipeline)

jiaoda_textdet_test = dict(
    type='OCRDataset',
    data_root=_DATA_ROOT,
    ann_file='textdet_test.json',
    test_mode=True,
    pipeline=_base_.test_pipeline)

train_dataloader = dict(
    batch_size=8,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=jiaoda_textdet_train)

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=jiaoda_textdet_val)

test_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=jiaoda_textdet_test)

auto_scale_lr = dict(base_batch_size=8)

train_cfg = dict(max_epochs=200, val_interval=10)

default_hooks = dict(
    logger=dict(type='LoggerHook', interval=20),
    checkpoint=dict(
        type='CheckpointHook',
        interval=10,
        save_best='icdar/hmean',
        rule='greater'))

model = dict(
    backbone=dict(
        init_cfg=dict(type='Pretrained', checkpoint=_BACKBONE_CKPT),
    ))
