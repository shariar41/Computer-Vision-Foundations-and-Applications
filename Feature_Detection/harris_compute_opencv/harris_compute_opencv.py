import numpy as np
from PIL import Image 
import matplotlib.pyplot as plt
import cv2
import os

def main():

    image_list = ['chessboard.jpg', 'building.jpg']

    for image_filename in image_list:

        img_color = Image.open(image_filename)
        img_color = img_color.resize((800,600), resample=Image.BICUBIC)

        base_name = image_filename.split('.')[0]

        # create output folder
        output_folder = f"outputs/{base_name}"
        os.makedirs(output_folder, exist_ok=True)

        # convert images
        img_rgb = np.array(img_color)
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        img_gray = np.float32(img_gray)

        # Harris parameters
        blockSize = 3#2 3 5
        ksize = 3 #3 5 7
        k = 0.04 #0.04 0.06 0.08
        threshold = 0.06 # 0.01 0.03 0.06

        

        # Apply OpenCV Harris
        harris_response = cv2.cornerHarris(img_gray, blockSize, ksize, k)

        # Dilate result to mark corners
        harris_response = cv2.dilate(harris_response, None)

        # Mark corners
        img_marked = img_rgb.copy()
        img_marked[harris_response > threshold * harris_response.max()] = [255,0,0]

        # Show results
        plt.figure(figsize=(12,5))

        plt.subplot(1,2,1)
        plt.imshow(img_rgb)
        plt.title(f"Original Image - {image_filename}")
        plt.axis('off')

        plt.subplot(1,2,2)
        plt.imshow(img_marked)
        plt.title(f"OpenCV Harris Corner Detection \n blockSize = {blockSize},ksize = {ksize},k = {k},threshold = {threshold}")
        plt.axis('off')

        plt.tight_layout()

        # Save result
        plt.savefig(f"{output_folder}/opencv_harris_result_bs={blockSize},ks={ksize},k={k},th={threshold}.png", dpi=300)

        plt.show()

        print("Image:", image_filename)
        print("OpenCV Harris detection completed.")

    pass

if __name__ == '__main__': 
    main()