
'''
Created on Mar 7, 2026

@author: Shariar Islam Saimon
'''
import os
import numpy as np
from PIL import Image
from matplotlib import pyplot as plt


def gaussian_filter(kernel_size, sigma=1, muu=0):
    # Initializing value of x,y as grid of kernel size
    # in the range of kernel size
    x, y = np.meshgrid(np.linspace(-1, 1, kernel_size),np.linspace(-1, 1, kernel_size))
    dst = np.sqrt(x**2+y**2)
    # lower normal part of gaussian
    normal = 1/(2.0*np.pi*sigma**2)
    # Calculating Gaussian filter
    gauss = np.exp(-((dst-muu)**2 / (2.0 * sigma**2))) * normal
    return gauss


def apply_sobel_filters(img):
    sobel_kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)
    sobel_ky = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=float)
    img_x = convolve2D(img, sobel_kx)
    img_y = convolve2D(img, sobel_ky)
    #G = np.sqrt((img_x**2) + (img_y**2)) # gives different result than hypot
    G = np.hypot(img_x,img_y)
    G = G / G.max() * 255 # scale 0-255
    theta = np.arctan2(img_y, img_x)
    return (G, theta)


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
    for y in range(img.shape[1]):
        # Exit Convolution
        if y > img.shape[1] - y_kernshape + 1:
            break
        # Only Convolve if y has gone down by the specified Strides
        if y % strides == 0:
            for x in range(img.shape[0]):
                # Go to next row once kernel is out of bounds
                if x > img.shape[0] - x_kernshape + 1:
                    break
                try:
                    # Only Convolve if x has moved by the specified Strides
                    if x % strides == 0:
                        output[x, y] = (kernel * imgPadded[x: x + x_kernshape, y: y + y_kernshape]).sum()
                except:
                    break

    return output

def non_maximal_suppression(img, gradient_angle): # gradient_angle is in radians
    img_out = np.zeros((img.shape[0],img.shape[1])) # image after non max suppression
    angle_degrees = gradient_angle * 180. / np.pi
    angle_degrees[angle_degrees < 0] += 180
    for i in range(1,img.shape[0]-1):
        for j in range(1,img.shape[1]-1):
            prev_pixel = 0 # previous pixel in the direction of gradient
            next_pixel = 0
            # close to horizontal
            if (0 <= angle_degrees[i,j] < 22.5) or (157.5 <= angle_degrees[i,j] <= 180):
                prev_pixel = img[i, j-1] # i is row, j is column
                next_pixel = img[i, j+1]
            # close to 45 degrees
            elif (22.5 <= angle_degrees[i,j] < 67.5):
                prev_pixel = img[i+1, j-1]
                next_pixel = img[i-1, j+1]
            #close to 90 degrees
            elif (67.5 <= angle_degrees[i,j] < 112.5):
                prev_pixel = img[i+1, j]
                next_pixel = img[i-1, j]
            #close to 135 degrees
            elif (112.5 <= angle_degrees[i,j] < 157.5):
                prev_pixel = img[i-1, j-1]
                next_pixel = img[i+1, j+1]
            # compare previous and next pixels in the gradient direction and
            # zero out current pixel if it is smaller than the prev. or next.
            if (img[i,j] >= prev_pixel) and (img[i,j] >= next_pixel):
                img_out[i,j] = img[i,j]
            else:
                img_out[i,j] = 0
    return img_out


def double_threshold_image(img, lowThreshold=20, highThreshold=80, weak_value=50):
    M, N = img.shape
    thresholded_img = np.zeros((M,N), dtype=np.int32)
    strong_value = 255
    # determine indices of zero, weak and strong points
    zeros_i, zeros_j = np.where(img < lowThreshold)
    weak_i, weak_j = np.where((img <= highThreshold) & (img >= lowThreshold))
    strong_i, strong_j = np.where(img >= highThreshold)
    thresholded_img[strong_i, strong_j] = strong_value
    thresholded_img[weak_i, weak_j] = weak_value
    thresholded_img[zeros_i,zeros_j] = 0
    return thresholded_img

def hysteresis(img, weak, strong=255):
    for i in range(1, img.shape[0]-1):
        for j in range(1, img.shape[1]-1):
            if (img[i,j] == weak): # if current pixel is weak, check if one of 8 neighbors is strong
                if ((img[i-1, j-1] == strong) or (img[i, j-1] == strong) or (img[i+1, j-1] == strong) or (img[i-1, j] == strong) or (img[i+1, j] == strong) or (img[i-1, j+1] == strong) or (img[i, j+1] == strong) or (img[i+1, j+1] == strong)):
                    img[i, j] = strong
                else:
                    img[i, j] = 0
    return img


def main():
    image_files = ['building.jpg', 'test.jpg']
    
    kernel_size=3
    sigma = 1  # change sigma to see effect on edges
    
    # Change these values until achieving the best required results
    low_threshold = 10 #5,10,20
    high_threshold = 80
    weak_value = 50 # pixel value for weak edges

    kernel = gaussian_filter(kernel_size,sigma)

    for img_name in image_files:
        #First Read the input image and convert it to gray scale:
        img = Image.open(img_name).convert('L')
        npimg = np.array(img).astype(float)
        base_name = img_name.split('.')[0]

        # To plot all the 4 steps images in one frame
        plt.figure(figsize=(16,4))
        plt.suptitle(f"Canny Edge Detection Steps - {img_name}", fontsize=16)

        # Create a separate folder for each image
        output_folder = f"outputs/{base_name}"
        os.makedirs(output_folder, exist_ok=True)

        # Step 1: Remove the sharp edges and the noises from the given image
        # Make sure that the image data is in uint8 form before displaying it
        filtered_img = convolve2D(npimg, kernel, padding=1, strides=1)
        filtered_img_uint8 = np.clip(filtered_img, 0, 255).astype(np.uint8)
        #SHow the filtered image
        plt.subplot(1,4,1)
        plt.imshow(filtered_img_uint8, cmap='gray')
        plt.title(f'Step 1: Gaussian Filtered Image')
        plt.axis('off')
        #plt.imsave(f"{output_folder}/step1_gaussian sigma={sigma}.png", filtered_img_uint8, cmap='gray')
        #plt.imsave(f"{output_folder}/step1_gaussian low_threshold={low_threshold}.png", filtered_img_uint8, cmap='gray')
        plt.imsave(f"{output_folder}/step1_gaussian high_threshold={high_threshold}.png", filtered_img_uint8, cmap='gray')

        # Step 2: apply Sobel filters, get gradient magnitude and angles
        G, theta = apply_sobel_filters(filtered_img)

        # Make sure that the image data is in uint8 form before displaying it
        #SHow the gradient magnitude of the given image
        G_uint8 = np.clip(G, 0, 255).astype(np.uint8)
        plt.subplot(1,4,2)
        plt.imshow(G_uint8, cmap='gray')
        plt.title(f'Step 2: Gradient Magnitude')
        plt.axis('off')
        #plt.imsave(f"{output_folder}/step2_gradient sigma={sigma}.png", G_uint8, cmap='gray')
        #plt.imsave(f"{output_folder}/step2_gradient low_threshold={low_threshold}.png", G_uint8, cmap='gray')
        plt.imsave(f"{output_folder}/step2_gradient high_threshold={high_threshold}.png", G_uint8, cmap='gray')

        # Step 3: apply non maximal suppression
        nonmax_suppressed_img = non_maximal_suppression(G, theta)

        # Make sure that the image data is in uint8 form before displaying it
        #SHow the non-maximal-suppression output in the variable called nonmax_suppressed_img
        nonmax_suppressed_img_uint8 = np.clip(nonmax_suppressed_img, 0, 255).astype(np.uint8)
        #plt.figure()
        plt.subplot(1,4,3)
        plt.imshow(nonmax_suppressed_img_uint8, cmap='gray')
        plt.title(f'Step 3: Non-Maximal Suppression')
        plt.axis('off')
        #plt.imsave(f"{output_folder}/step3_nonmax sigma={sigma}.png", nonmax_suppressed_img_uint8, cmap='gray')
        #plt.imsave(f"{output_folder}/step3_nonmax low_threshold={low_threshold}.png", nonmax_suppressed_img_uint8, cmap='gray')
        plt.imsave(f"{output_folder}/step3_nonmax high_threshold={high_threshold}.png", nonmax_suppressed_img_uint8, cmap='gray')

        # Step 4: apply thresholding and then hysteresis
        # first determine weak and strong pixels
        img_thresholded = double_threshold_image(nonmax_suppressed_img,low_threshold, high_threshold, weak_value)
        hysteresis_img = hysteresis(img_thresholded, weak_value)
        hysteresis_img = hysteresis_img.astype(np.uint8)

        #plt.figure()
        plt.subplot(1,4,4)
        plt.imshow(hysteresis_img, cmap='gray')
        plt.title(f'Canny Edge Detected Image after Hysteresis')
        plt.axis('off')
        #plt.imsave(f"{output_folder}/step4_canny_final sigma={sigma}.png", hysteresis_img, cmap='gray')
        #plt.imsave(f"{output_folder}/step4_canny_final low_threshold={low_threshold}.png", hysteresis_img, cmap='gray')
        plt.imsave(f"{output_folder}/step4_canny_final high_threshold={high_threshold}.png", hysteresis_img, cmap='gray')


        plt.tight_layout()
        #plt.savefig(f"{output_folder}/Canny Edge Detection Steps Figure - sigma={sigma}.png", dpi=300, bbox_inches='tight')
        #plt.savefig(f"{output_folder}/Canny Edge Detection Steps Figure - low_threshold={low_threshold}.png", dpi=300, bbox_inches='tight')
        plt.savefig(f"{output_folder}/Canny Edge Detection Steps Figure - high_threshold={high_threshold}.png", dpi=300, bbox_inches='tight')
        
        plt.show()
    pass 

if __name__ == "__main__":
    main()
    pass