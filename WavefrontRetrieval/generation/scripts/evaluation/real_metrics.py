import numpy as np
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt


def compute_ssim_numpy(img1, img2):

    if img1.shape != img2.shape:
        raise ValueError("Input images must have the same shape")

    print(np.min(img1), np.min(img2))

    img1 = np.asarray(img1, dtype=np.float64)-np.min(img1)
    img2 = np.asarray(img2, dtype=np.float64)-np.min(img2)

    vmin = img2.min()
    vmax = img2.max()

    return float(ssim(
        img1,
        img2,
        data_range=1.0
    ))


def mse(image1, image2):
    img1 = np.array(image1, dtype=np.float64)
    img2 = np.array(image2, dtype=np.float64)

    if img1.shape != img2.shape:
        raise ValueError("Images must have the same dimensions")

    error = np.mean((img1 - img2) ** 2)

    return error
