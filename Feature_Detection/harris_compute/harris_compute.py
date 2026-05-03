'''
Created on Mar 7, 2026

@author: Saimon
'''

import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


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
        #print(imgPadded)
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
def main():
    image_list = ['chessboard.jpg', 'building.jpg']

    for image_filename in image_list:
        #image_filename = 'building.jpg'
        img_color = Image.open(image_filename)
        img_color = img_color.resize((800,600), resample=Image.BICUBIC) 
        img = img_color.convert("L")
        img_color = np.array(img_color)
        img = np.array(img).astype(float)

        base_name = image_filename.split('.')[0]

        # create output folder
        output_folder = f"outputs/{base_name}"
        os.makedirs(output_folder, exist_ok=True)
        print(img.shape)
        
        if img is None:
            print('Could not open or find the image: ', image_filename)
            exit(0)
        # Harris corner parameters
        kernel_size, window_size, k, threshold= 3, 5,0.04, 0.67
        #k = 0.05
        #k = 0.06
        #threshold = 0.2
        #threshold = 0.67
        #threshold = 0.8
        #window_size = 3
        #window_size = 5
        #window_size = 7
        # step 1: apply gaussian filter to remove noise
        #kernel_size = 3
        #kernel_size = 5
        kernel = gaussian_filter(kernel_size)
        noise_removed_img = convolve2D(img,kernel)
        # Write your code to show the original colored image, gray scale image, and the filtered one
        # opencv require image data to be in uint8 form before displaying it
        
        plt.figure(figsize=(15,5))
        
        plt.subplot(1,3,1)
        plt.imshow(img_color)
        plt.title("Original Colored Image")
        plt.axis('off')
        
        plt.subplot(1,3,2)
        plt.imshow(img.astype(np.uint8), cmap='gray')
        plt.title("Gray Scale Image")
        plt.axis('off')
        
        plt.subplot(1,3,3)
        plt.imshow(np.clip(noise_removed_img, 0, 255).astype(np.uint8), cmap='gray')
        plt.title("Filtered Image")
        plt.axis('off')
        
        plt.tight_layout()

        # SAVE STEP 1 IMAGES
        plt.savefig(f"{output_folder}/step1_images_k,th,ws,ks={k},{threshold},{window_size},{kernel_size}.png", dpi=300)

        plt.show()
        
        img = noise_removed_img
        height = img.shape[0]
        width = img.shape[1]
        # step 2: obtain first derivatives in x and y directions
        dy, dx = np.gradient(img) # numpy implements a simple differencing derivative
        Ixx = dx**2
        Ixy = dx*dy
        Iyy = dy**2
        offset = int(window_size/2)
        matrix_resp = np.zeros((height,width))
        # step 3: compute Harris corner response at each pixel location
        # by sliding the window
        print(range(offset, (img.shape[1] - offset)))
        for y in range(offset, (img.shape[0] - offset)):
            for x in range(offset, (img.shape[1] - offset)):
                # sliding window
                start_y = y - offset
                end_y = y + offset + 1
                start_x = x - offset
                end_x = x + offset + 1
                windowIxx = Ixx[start_y : end_y, start_x : end_x]
                windowIxy = Ixy[start_y : end_y, start_x : end_x]
                windowIyy = Iyy[start_y : end_y, start_x : end_x]
                # sum derivatives in the window
                Sxx = windowIxx.sum()
                Sxy = windowIxy.sum()
                Syy = windowIyy.sum()
                # determinant and trace of the matrix
                det = (Sxx * Syy) - (Sxy**2)
                trace = Sxx + Syy
                resp = det - k*(trace**2) # Harris corner response
                matrix_resp[y,x] = resp
        # step 4: threshold the Harris response to determine corners and mark the corners with small red circles  
        corner_list = []    
        matrix_resp = (matrix_resp-np.min(matrix_resp))/(np.max(matrix_resp)-np.min(matrix_resp)) 

        for y in range(offset, (img.shape[0] - offset)):
            for x in range(offset, (img.shape[1] - offset)):
                if matrix_resp[y,x] > threshold:
                    corner_list.append((x,y))

        #Show the result  
        plt.figure(figsize=(10,6))
        plt.imshow(img_color)
        for corner in corner_list:
            plt.scatter(corner[0], corner[1], s=15, c='red', marker='o')
        plt.title(f"Harris Corner Detection (kernel_size={kernel_size}, window_size={window_size}, k={k}, threshold={threshold}) - {image_filename}")
        plt.axis('off')

        # SAVE FINAL CORNER RESULT
        plt.savefig(f"{output_folder}/harris_corners_k,th,ws,ks={k},{threshold},{window_size},{kernel_size}.png", dpi=300)

        plt.show()
        
        print("Image:", image_filename)
        print("Threshold used:", threshold)
        print("Number of corners detected:", len(corner_list))
    
        #Use OpenCV built in Harris corner detection algorithm to do the same function
    
        pass
if __name__ == '__main__':
    main()
    pass