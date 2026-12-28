"""Use whole held-out episodes for external validation of multi-item training."""

from controller.dataset.single_arm_mask_image_dataset import SingleArmMaskImageDataset


class MultiItemTrainValDataset(SingleArmMaskImageDataset):
    def __init__(self, validation_zarr_paths, **kwargs):
        if kwargs.get("val_ratio", 0) != 0:
            raise ValueError("Training Zarrs must not be split by frame or internally")
        self.validation_zarr_paths = list(validation_zarr_paths)
        if not self.validation_zarr_paths:
            raise ValueError("At least one independent validation Zarr is required")
        super().__init__(**kwargs)

    def get_validation_dataset(self):
        return SingleArmMaskImageDataset(
            zarr_paths=self.validation_zarr_paths,
            horizon=self.horizon,
            n_obs_steps=self.n_obs_steps,
            pad_before=self.pad_before,
            pad_after=self.pad_after,
            val_ratio=0,
            image_size=self.image_size,
        )
