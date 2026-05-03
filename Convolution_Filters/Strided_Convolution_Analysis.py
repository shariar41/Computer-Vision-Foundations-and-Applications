
'''

@author: Shariar Islam Saimon
'''

from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

def convolve2D(img, kernel, padding=1, strides=1):
    # Cross Correlation
    kernel = np.flipud(np.fliplr(kernel)) # If the kernel is symmetric we can ignore this step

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
        imgPadded = np.zeros((img.shape[0] + padding*2, img.shape[1] + padding*2))
        imgPadded[int(padding):int(-1 * padding), int(padding):int(-1 * padding)] = img
    else:
        imgPadded = img
        
    # Iterate through image
    for y in range(0,img.shape[1],strides):
            for x in range(0,img.shape[0],strides):
                try:
                        output[int(x/strides), int(y/strides)] = (kernel * imgPadded[x: x + x_kernshape, y: y + y_kernshape]).sum()
                except:
                    break
    return output

# to normalization 
def to_uint8(img_float):
    img_float = img_float.astype(np.float64)
    mn = img_float.min()
    mx = img_float.max()
    out = (img_float - mn) / (mx - mn)
    return (255 * out).astype(np.uint8)


def save_image(name, img):
    plt.imsave(name, to_uint8(img), cmap="gray")

def main():
    
    output_dir = "Strided_Convolution_Analysis_output"

    # Load image (grayscale)
    img = Image.open("butterfly.jpg").convert("L")
    npimg = np.array(img).astype(np.float64)
    h,w = img.size
    print("Original height = ",h," Original width = ", w)
    stride_value = 3

    # (a) 3x3 Averaging Filter
    avg3 = (1 / 9) * np.ones((3, 3))
    out_avg3 = convolve2D(npimg, avg3, padding=1, strides=stride_value)
    save_image(f"{output_dir}/p1_avg_3x3_s3.png", out_avg3)
    
    # (b) 3x3 High-Pass Filter
    identity3 = np.array([[0, 0, 0],
                          [0, 1, 0],
                          [0, 0, 0]])
    high3 = identity3 - avg3
    out_high3 = convolve2D(npimg, high3, padding=1, strides=stride_value)
    save_image(f"{output_dir}/p1_high_3x3_s3.png", out_high3)

     # (c) 3x3 Sharpening Filter (alpha = 0.5)
    alpha1 = 0.3#0.3
    sharp3_a05 = (1-alpha1)*identity3 + alpha1 * high3
    out_sharp05 = convolve2D(npimg, sharp3_a05, padding=1, strides=stride_value)
    save_image(f"{output_dir}/p1_sharp_3x3_a05_s3.png", out_sharp05)

    # (d) 3x3 Sobel Filter
    sobel_x_3 = np.array([[-1, 0, 1],
                          [-2, 0, 2],
                          [-1, 0, 1]])

    sobel_y_3 = np.array([[1, 2, 1],
                          [0, 0, 0],
                          [-1, -2, -1]])

    gx3 = convolve2D(npimg, sobel_x_3, padding=1, strides=stride_value)
    gy3 = convolve2D(npimg, sobel_y_3, padding=1, strides=stride_value)
    mag3 = np.sqrt(gx3**2 + gy3**2)

    save_image(f"{output_dir}/p1_sobel_3x3_gx_s3.png", gx3)
    save_image(f"{output_dir}/p1_sobel_3x3_gy_s3.png", gy3)
    save_image(f"{output_dir}/p1_sobel_3x3_mag_s3.png", mag3)

    # (e) 5x5 Averaging Filter
    avg5 = (1 / 25) * np.ones((5, 5))
    out_avg5 = convolve2D(npimg, avg5, padding=2, strides=stride_value)
    save_image(f"{output_dir}/p1_avg_5x5_s3.png", out_avg5)

    # (f) 5x5 Sobel Filter
    sobel_x_5 = np.array([
        [-1, -2, 0, 2, 1],
        [-2, -3, 0, 3, 2],
        [-3, -4, 0, 4, 3],
        [-2, -3, 0, 3, 2],
        [-1, -2, 0, 2, 1]
    ])

    sobel_y_5 = np.array([
        [1, 2, 3, 2, 1],
        [2, 3, 4, 3, 2],
        [0, 0, 0, 0, 0],
        [-2, -3, -4, -3, -2],
        [-1, -2, -3, -2, -1]
    ])

    gx5 = convolve2D(npimg, sobel_x_5, padding=2, strides=stride_value)
    gy5 = convolve2D(npimg, sobel_y_5, padding=2, strides=stride_value)
    mag5 = np.sqrt(gx5**2 + gy5**2)

    save_image(f"{output_dir}/p1_sobel_5x5_gx_s3.png", gx5)
    save_image(f"{output_dir}/p1_sobel_5x5_gy_s3.png", gy5)
    save_image(f"{output_dir}/p1_sobel_5x5_mag_s3.png", mag5)
    new_size = gx5.shape
    print("height = ",new_size)
    print("completed successfully.")

    pass

if __name__ == '__main__':
    main()
    pass