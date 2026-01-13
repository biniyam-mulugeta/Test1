from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    Spacingd,
    ScaleIntensityd,
    RandCropByPosNegLabeld,
    RandRotated,
    EnsureTyped,
)
import numpy as np

def get_train_transforms(
    spacing: tuple = (1.0, 1.0, 1.0),
    roi_size: tuple = (96, 96, 96),
    keys: list = ["image", "label"]
):
    return Compose([
        LoadImaged(keys=keys),
        EnsureChannelFirstd(keys=keys),
        Orientationd(keys=keys, axcodes="RAS"),
        Spacingd(keys=keys, pixdim=spacing, mode=("bilinear", "nearest")),
        ScaleIntensityd(keys=["image"]),
        RandCropByPosNegLabeld(
            keys=keys,
            label_key="label",
            spatial_size=roi_size,
            pos=1,
            neg=1,
            num_samples=1,
            image_key="image",
            image_threshold=0,
        ),
        RandRotated(
            keys=keys,
            range_x=np.pi / 12,
            prob=0.5,
            mode=("bilinear", "nearest")
        ),
        EnsureTyped(keys=keys),
    ])

def get_val_transforms(
    spacing: tuple = (1.0, 1.0, 1.0),
    keys: list = ["image", "label"]
):
    return Compose([
        LoadImaged(keys=keys),
        EnsureChannelFirstd(keys=keys),
        Orientationd(keys=keys, axcodes="RAS"),
        Spacingd(keys=keys, pixdim=spacing, mode=("bilinear", "nearest")),
        ScaleIntensityd(keys=["image"]),
        EnsureTyped(keys=keys),
    ])
