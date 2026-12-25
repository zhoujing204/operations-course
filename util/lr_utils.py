"""读取猫与非猫图像，标签按列与样本对应。"""

from pathlib import Path

import h5py


def load_dataset(data_dir="datasets"):
    folder = Path(data_dir)
    with h5py.File(folder / "train_catvnoncat.h5", "r") as train:
        train_x = train["train_set_x"][:]
        train_y = train["train_set_y"][:].reshape(1, -1)
    with h5py.File(folder / "test_catvnoncat.h5", "r") as test:
        test_x = test["test_set_x"][:]
        test_y = test["test_set_y"][:].reshape(1, -1)
        classes = test["list_classes"][:]
    return train_x, train_y, test_x, test_y, classes
