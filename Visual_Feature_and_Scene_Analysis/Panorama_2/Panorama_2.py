'''
Created on Aug 10, 2025

@author: Saimon
Panorama stitching with Laplacian Pyramid blending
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
    H_translation = np.array([[1, 0, translation_dist[0]],
                              [0, 1, translation_dist[1]],
                              [0, 0, 1]])

    output_img = cv2.warpPerspective(img2, H_translation.dot(H), (x_max-x_min, y_max-y_min))

    return output_img, translation_dist


def build_gaussian_pyramid(img, levels):
    gp = [img.copy()]
    for i in range(levels):
        img = cv2.pyrDown(img)
        gp.append(img)
    return gp


def build_laplacian_pyramid(img, levels):
    gp = build_gaussian_pyramid(img, levels)
    lp = [gp[levels]]
    for i in range(levels, 0, -1):
        size = (gp[i-1].shape[1], gp[i-1].shape[0])
        ge = cv2.pyrUp(gp[i], dstsize=size)
        lap = cv2.subtract(gp[i-1], ge)
        lp.append(lap)
    return lp


def laplacian_blend(img1, img2, mask, levels=5):
    img1 = img1.astype(np.float32)
    img2 = img2.astype(np.float32)
    mask = mask.astype(np.float32) / 255.0

    gp_mask = build_gaussian_pyramid(mask, levels)
    lp_img1 = build_laplacian_pyramid(img1, levels)
    lp_img2 = build_laplacian_pyramid(img2, levels)

    blended_pyramid = []
    for l1, l2, gm in zip(lp_img1, lp_img2, gp_mask[::-1]):
        if len(gm.shape) == 2:
            gm = cv2.merge([gm, gm, gm])
        blended = l1 * gm + l2 * (1.0 - gm)
        blended_pyramid.append(blended)

    blended_img = blended_pyramid[0]
    for i in range(1, len(blended_pyramid)):
        size = (blended_pyramid[i].shape[1], blended_pyramid[i].shape[0])
        blended_img = cv2.pyrUp(blended_img, dstsize=size)
        blended_img = cv2.add(blended_img, blended_pyramid[i])

    blended_img = np.clip(blended_img, 0, 255).astype(np.uint8)
    return blended_img


def blend_panorama(base_img, warped_img, translation_dist):
    h1, w1 = base_img.shape[:2]
    h2, w2 = warped_img.shape[:2]

    canvas1 = np.zeros((h2, w2, 3), dtype=np.uint8)
    canvas1[translation_dist[1]:translation_dist[1]+h1, translation_dist[0]:translation_dist[0]+w1] = base_img

    mask1 = np.zeros((h2, w2), dtype=np.uint8)
    mask1[translation_dist[1]:translation_dist[1]+h1, translation_dist[0]:translation_dist[0]+w1] = 255

    gray_warped = cv2.cvtColor(warped_img, cv2.COLOR_BGR2GRAY)
    mask2 = np.zeros((h2, w2), dtype=np.uint8)
    mask2[gray_warped > 0] = 255

    overlap = cv2.bitwise_and(mask1, mask2)

    if np.sum(overlap) == 0:
        result = warped_img.copy()
        result[mask1 == 255] = canvas1[mask1 == 255]
        return result

    final_mask = mask1.copy()

    ys, xs = np.where(overlap > 0)
    if len(xs) > 0:
        x_min = np.min(xs)
        x_max = np.max(xs)
        blend_width = x_max - x_min + 1

        for x in range(x_min, x_max + 1):
            alpha = float(x_max - x) / float(blend_width)
            final_mask[:, x] = int(alpha * 255)

    result = laplacian_blend(canvas1, warped_img, final_mask, levels=5)
    return result


def stitch_pair(imgA_gray, imgB_gray, imgA_col, imgB_col, detector, flann, min_match_count=20):
    kpA, desA = detector.detectAndCompute(imgA_gray, None)
    kpB, desB = detector.detectAndCompute(imgB_gray, None)

    matches = flann.knnMatch(desA, desB, k=2)

    good_matches = []
    for m, n in matches:
        if m.distance < 0.7 * n.distance:
            good_matches.append(m)

    if len(good_matches) > min_match_count:
        src_pts = np.float32([kpA[m.queryIdx].pt for m in good_matches]).reshape(-1,1,2)
        dst_pts = np.float32([kpB[m.trainIdx].pt for m in good_matches]).reshape(-1,1,2)

        M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

        warped_img, translation_dist = warpImages(imgB_col, imgA_col, M)
        blended_result = blend_panorama(imgB_col, warped_img, translation_dist)

        return blended_result
    else:
        print("We don't have enough number of matches between the two images.")
        print("Found only %d matches. We need at least %d matches." % (len(good_matches), min_match_count))
        return None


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

    # Initialize parameters for Flann based matcher
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)

    # Initialize the Flann based matcher object
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    # Stitch first two images
    result12 = stitch_pair(img1, img2, img1_col, img2_col, detector, flann, min_match_count=20)
    if result12 is None:
        exit()

    cv2.imwrite('output/panorama_lap_1.jpg', result12)

    # Prepare intermediate panorama
    result12_gray = cv2.cvtColor(result12, cv2.COLOR_BGR2GRAY)
    result12_gray = cv2.equalizeHist(result12_gray)

    # Stitch panorama with third image
    final_result = stitch_pair(img3, result12_gray, img3_col, result12, detector, flann, min_match_count=20)
    if final_result is None:
        exit()

    cv2.imwrite('output/panorama_laplacian_final.jpg', final_result)
    cv2.imshow('Panorama with Laplacian Pyramid Blending', final_result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()