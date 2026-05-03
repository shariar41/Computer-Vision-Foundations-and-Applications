
import cv2 as cv
from matplotlib import pyplot as plt

def main():
    image_filename = './sunflower_small.jpg'
    img_color = cv.imread(image_filename)
    img_color = cv.cvtColor(img_color, cv.COLOR_BGR2RGB)
    img = cv.cvtColor(img_color, cv.COLOR_BGR2GRAY)
    
    
    #-- Step 1: Detect the keypoints using SURF Detector
    #minHessian = 400        #Change the value of the minimum Hessian value to detect only the blob of the sunflower core
    minHessian = 15000  
    detector = cv.xfeatures2d.SURF_create(hessianThreshold=minHessian)
    keypoints = detector.detect(img)
    
    #-- Draw keypoints
    #img_keypoints = np.empty((img.shape[0], img.shape[1], 3), dtype=np.uint8)
    img_keypoints = cv.drawKeypoints(img_color,keypoints,None,(255,0,0),4)
    # Add your code here to save the output marked image
    cv.imwrite(f"output/sunflower_SURF_minHessian={minHessian}.png", cv.cvtColor(img_keypoints, cv.COLOR_RGB2BGR))
    
    #-- Step 2: Detect the keypoints using SIFT Detector
    nfeatures=18
    contrastThreshold=0.15
    edgeThreshold=10
    sift = cv.xfeatures2d.SIFT_create(
        nfeatures=nfeatures,
        contrastThreshold=contrastThreshold,
        edgeThreshold=edgeThreshold,
        )
    keypoints_sift = sift.detect(img)
    
    #-- Draw keypoints
    img_keypoints_sift = cv.drawKeypoints(img_color, keypoints_sift, None, (255,0,0), 4)
    # Add your code here to save the output marked image
    cv.imwrite(f"output/sunflower_SIFT_nf_{nfeatures}_contrastThreshold={contrastThreshold}_edgeThreshold={edgeThreshold}.png", cv.cvtColor(img_keypoints_sift, cv.COLOR_RGB2BGR))
    
    
    
    #-- Show detected (drawn) keypoints
    plt.figure(figsize=(12,6))
    
    plt.subplot(1,2,1)
    plt.imshow(img_keypoints)
    plt.title('SURF Keypoints')
    plt.axis('off')
    
    plt.subplot(1,2,2)
    plt.imshow(img_keypoints_sift)
    plt.title('SIFT Keypoints')
    plt.axis('off')
    plt.show()

if __name__ == '__main__':
    main()
    pass

