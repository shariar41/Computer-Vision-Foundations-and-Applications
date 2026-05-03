'''
Created on Feb 12, 2026

@author: Shariar Islam Saimon
'''

import numpy as np
from PIL import Image
from matplotlib import pyplot as plt


def convolve2D(img, kernel, padding=1, strides=1):
    # Cross Correlation
    kernel = np.flipud(np.fliplr(kernel))  # If the kernel is symmetric we can ignore this step

    # Gather Shapes of Kernel + Image + Padding
    x_kernshape = kernel.shape[0]
    y_kernshape = kernel.shape[1]
    x_imgshape = img.shape[0]
    y_imgshape = img.shape[1]

    # Shape of Output Convolution
    x_output = int(((x_imgshape - x_kernshape + 2 * padding) / strides) + 1)
    y_output = int(((y_imgshape - y_kernshape + 2 * padding) / strides) + 1)
    output = np.zeros((x_output, y_output))

    # Apply Equal Padding to All Sides
    if padding != 0:
        imgPadded = np.zeros((img.shape[0] + padding * 2, img.shape[1] + padding * 2))
        imgPadded[int(padding):int(-1 * padding), int(padding):int(-1 * padding)] = img
    else:
        imgPadded = img

    # Iterate through image
    for y in range(img.shape[1]):
        # Only Convolve if y has gone down by the specified Strides
        if y % strides == 0:
            for x in range(img.shape[0]):
                try:
                    # Only Convolve if x has moved by the specified Strides
                    if x % strides == 0:
                        output[int(x / strides), int(y / strides)] = (
                            kernel * imgPadded[x: x + x_kernshape, y: y + y_kernshape]
                        ).sum()
                except:
                    break

    return output


def main():
    img = Image.open('baboon_0_5.jpg')  # color image
    npimg = np.array(img).astype(np.float64)   # (h,w,3) after this line
    h, w, c = npimg.shape
    print(np.max(np.max(npimg)))

    output_dir = "Image_Super_Resolution_output"
    plt.figure(figsize=(12,6))

    plt.subplot(1, 2, 1)
    plt.imshow(npimg.astype(int))
    plt.title("Original RGB Image")
    #plt.axis('off')

    c = 3
    large_npimg = np.zeros((2 * h, 2 * w, c), dtype=np.float64)
    large_npimg[0:2 * h:2, 0:2 * w:2, :] = npimg  # zero insertion (upsample by 2)

    # ===== Gaussian interpolation kernel given in prompt =====
    kernel = (1.0 / 4.0) * np.array([[1, 2, 1],
                                     [2, 4, 2],
                                     [1, 2, 1]], dtype=np.float64)

    super_npimg = np.zeros((2 * h, 2 * w, c), dtype=np.float64)

    # ===== Apply convolution on each channel (R,G,B) =====
    for ch in range(c):
        super_npimg[:, :, ch] = convolve2D(large_npimg[:, :, ch], kernel, padding=1, strides=1)

    # clip to valid range for display
    super_npimg = np.clip(super_npimg, 0, 255)

    plt.subplot(1, 2, 2)
    plt.imshow(super_npimg.astype(int))
    plt.title("After Using Super-resolution Gaussian filter")
    #plt.axis('off')

    plt.tight_layout()
    plt.imsave(f"{output_dir}/super_resolution_Gaussian_filter_512x512.png", super_npimg.astype(np.uint8))

    plt.show()
    pass


if __name__ == '__main__':
    main()
    pass