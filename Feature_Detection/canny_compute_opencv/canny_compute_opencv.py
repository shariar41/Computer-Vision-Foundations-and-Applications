import cv2
import matplotlib.pyplot as plt
import numpy as np
import os

def main():

    image_files = ['building.jpg', 'test.jpg']

    # Same thresholds used in the manual implementation
    low_threshold = 100
    high_threshold = 400

    for img_name in image_files:

        # read image in grayscale
        img = cv2.imread(img_name, cv2.IMREAD_GRAYSCALE)

        if img is None:
            print("Could not open image:", img_name)
            continue

        base_name = img_name.split('.')[0]

        # create output folder
        output_folder = f"outputs/{base_name}"
        os.makedirs(output_folder, exist_ok=True)

        # OpenCV built-in Canny
        edges = cv2.Canny(img, low_threshold, high_threshold)

        # save result
        plt.imsave(f"{output_folder}/opencv_canny_lt={low_threshold}_ht={high_threshold}.png", edges, cmap='gray')

        # display result
        plt.figure(figsize=(10,4))

        plt.subplot(1,2,1)
        plt.imshow(img, cmap='gray')
        plt.title("Original Image")
        plt.axis('off')

        plt.subplot(1,2,2)
        plt.imshow(edges, cmap='gray')
        plt.title("OpenCV Canny Edge Detection")
        plt.axis('off')

        plt.suptitle(f"OpenCV Canny Result low_threshold={low_threshold},high_threshold={high_threshold} - {img_name}")
        plt.savefig(f"{output_folder}/OpenCV Canny Result lt={low_threshold}, ht={high_threshold} - {img_name}.png", dpi=300, bbox_inches='tight')
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    main()