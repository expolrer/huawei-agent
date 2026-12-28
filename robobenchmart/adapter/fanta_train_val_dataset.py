"""Keep the external Fanta validation episodes out of training and normalization."""

from controller.dataset.single_arm_mask_image_dataset import SingleArmMaskImageDataset


class FantaTrainValDataset(SingleArmMaskImageDataset):
    def __init__(self, validation_zarr_path, **kwargs):
        if kwargs.get("val_ratio", 0) != 0:
            raise ValueError("The training Zarr must not be split internally")
        self.validation_zarr_path = str(validation_zarr_path)
        super().__init__(**kwargs)

    def get_validation_dataset(self):
        return SingleArmMaskImageDataset(
            zarr_paths=[self.validation_zarr_path],
            horizon=self.horizon,
            n_obs_steps=self.n_obs_steps,
            pad_before=self.pad_before,
            pad_after=self.pad_after,
            val_ratio=0,
            image_size=self.image_size,
        )
