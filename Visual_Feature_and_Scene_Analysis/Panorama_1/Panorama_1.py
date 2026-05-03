'''
Created on Aug 10, 2025

@author: Saimon
'''

import cv2
import numpy as np

# Warp img2 to img1 using the homography matrix H
def warpImages(img1, img2, H):
    rows1, cols1 = img1.shape[:2]
    rows2, cols2 = img2.shape[:2]

    list_of_points_1 = np.float32([[0,0], [0,rows1], [cols1,rows1], [cols1,0]]).reshape(-1,1,2)
    temp_points = np.float32([[0,0], [0,rows2], [cols2,rows2], [cols2,0]]).reshape(-1,1,2)
    list_of_points_2 = cv2.perspectiveTransform(temp_points, H)
    list_of_points = np.concatenate((list_of_points_1, list_of_points_2), axis=0)

    [x_min, y_min] = np.int32(list_of_points.min(axis=0).ravel() - 0.5)
    [x_max, y_max] = np.int32(list_of_points.max(axis=0).ravel() + 0.5)
    translation_dist = [-x_min, -y_min]
    H_translation = np.array([
        [1, 0, translation_dist[0]],
        [0, 1, translation_dist[1]],
        [0, 0, 1]
    ])

    output_img = cv2.warpPerspective(img2, H_translation.dot(H), (x_max - x_min, y_max - y_min))
    output_img[translation_dist[1]:rows1 + translation_dist[1], translation_dist[0]:cols1 + translation_dist[0]] = img1
    
    return output_img


if __name__ == '__main__':
    
    # read images and prepare them
    img1 = cv2.imread('scene/street_01.jpg', 0)   
    img2 = cv2.imread('scene/street_02.jpg', 0)
    img3 = cv2.imread('scene/street_03.jpg', 0)

    img1 = cv2.resize(img1, (0,0), fx=0.5, fy=0.5)
    img2 = cv2.resize(img2, (0,0), fx=0.5, fy=0.5)
    img3 = cv2.resize(img3, (0,0), fx=0.5, fy=0.5)

    img1 = cv2.equalizeHist(img1)
    img2 = cv2.equalizeHist(img2)
    img3 = cv2.equalizeHist(img3)

    img1_col = cv2.imread('scene/street_01.jpg')
    img2_col = cv2.imread('scene/street_02.jpg')
    img3_col = cv2.imread('scene/street_03.jpg')

    img1_col = cv2.resize(img1_col, (0,0), fx=0.5, fy=0.5)
    img2_col = cv2.resize(img2_col, (0,0), fx=0.5, fy=0.5)
    img3_col = cv2.resize(img3_col, (0,0), fx=0.5, fy=0.5)

    # Initialize the SURF detector
    detector = cv2.xfeatures2d.SURF_create(hessianThreshold=400)

    # Extract the keypoints and descriptors
    kp1, des1 = detector.detectAndCompute(img1, None)
    kp2, des2 = detector.detectAndCompute(img2, None)
    kp3, des3 = detector.detectAndCompute(img3, None)

    # Initialize parameters for Flann based matcher
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)

    # Initialize the Flann based matcher object
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    # Compute the matches
    matches1 = flann.knnMatch(des1, des2, k=2)   # image1 vs image2
    matches2 = flann.knnMatch(des3, des2, k=2)   # image3 vs image2

    # Store all the good matches as per Lowe's ratio test
    good_matches1 = []
    for m1, n1 in matches1:
        if m1.distance < 0.7 * n1.distance:
            good_matches1.append(m1)

    good_matches2 = []
    for m2, n2 in matches2:
        if m2.distance < 0.7 * n2.distance:
            good_matches2.append(m2)

    min_match_count = 30

    # Find the Homography between image1 and image2
    if len(good_matches1) > min_match_count:
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches1]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches1]).reshape(-1, 1, 2)

        M12, mask12 = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

        # Transform image1 with respect to image2
        result1 = warpImages(img2_col, img1_col, M12)
        cv2.imwrite('output/panorama.jpg', result1)

    else:
        print("We don't have enough number of matches between image 1 and image 2.")
        print("Found only %d matches. We need at least %d matches." % (len(good_matches1), min_match_count))
        exit()

    # Find the Homography between image3 and image2
    if len(good_matches2) > min_match_count:
        src_pts3 = np.float32([kp3[m.queryIdx].pt for m in good_matches2]).reshape(-1, 1, 2)
        dst_pts3 = np.float32([kp2[m.trainIdx].pt for m in good_matches2]).reshape(-1, 1, 2)

        M32, mask32 = cv2.findHomography(src_pts3, dst_pts3, cv2.RANSAC, 5.0)

        # Transform image3 with respect to image2
        result2 = warpImages(img2_col, img3_col, M32)
        cv2.imwrite('output/panorama1.jpg', result2)

    else:
        print("We don't have enough number of matches between image 3 and image 2.")
        print("Found only %d matches. We need at least %d matches." % (len(good_matches2), min_match_count))
        exit()

    # Read intermediate panoramas
    result1_gray = cv2.cvtColor(result1, cv2.COLOR_BGR2GRAY)
    result2_gray = cv2.cvtColor(result2, cv2.COLOR_BGR2GRAY)

    kpr1, desr1 = detector.detectAndCompute(result1_gray, None)
    kpr2, desr2 = detector.detectAndCompute(result2_gray, None)

    # Compute the matches
    matches3 = flann.knnMatch(desr1, desr2, k=2)

    # Store all the good matches as per Lowe's ratio test
    good_matches3 = []
    for m3, n3 in matches3:
        if m3.distance < 0.7 * n3.distance:
            good_matches3.append(m3)

    # Find the Homography between the good matches keypoints
    if len(good_matches3) > min_match_count:
        src_ptsr = np.float32([kpr1[m.queryIdx].pt for m in good_matches3]).reshape(-1, 1, 2)
        dst_ptsr = np.float32([kpr2[m.trainIdx].pt for m in good_matches3]).reshape(-1, 1, 2)

        M_final, mask_final = cv2.findHomography(src_ptsr, dst_ptsr, cv2.RANSAC, 5.0)

        # Transform the other images with respect to the fixed reference one
        result3 = warpImages(result2, result1, M_final)

        cv2.imwrite('output/panorama2.jpg', result3)
        #cv2.imshow('Total Output', result3)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    else:
        print("We don't have enough number of matches between the two panoramas.")
        print("Found only %d matches. We need at least %d matches." % (len(good_matches3), min_match_count))