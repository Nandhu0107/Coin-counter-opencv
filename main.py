from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np

IMAGE_PATH = Path(__file__).parent / "objects.jpg"

image = cv2.imread(str(IMAGE_PATH))
if image is None:
    raise SystemExit(f"Could not read image: {IMAGE_PATH}")

if image.shape[1] > 800:
    scale = 800 / image.shape[1]
    image = cv2.resize(image, None, fx = scale, fy = scale, interpolation = cv2.INTER_AREA)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

blur = cv2.GaussianBlur(gray, (5, 5), 0)

_, mask = cv2.threshold(blur, 45, 255, cv2.THRESH_BINARY)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
window = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
peaks = ((distance == cv2.dilate(distance, window)) & (distance > 20)).astype("uint8")
total, _, _, centers = cv2.connectedComponentsWithStats(cv2.dilate(peaks, kernel, iterations = 2))

height, width = mask.shape
coins = []
for x, y in sorted(centers[1:], key = lambda p: -distance[int(p[1]), int(p[0])]):
    r = distance[int(y), int(x)]
    at_edge = x < 30 or y < 30 or x > width - 30 or y > height - 30
    if (r > 25 or at_edge) and all(np.hypot(x - a, y - b) > c for a, b, c in coins):
        coins.append((x, y, r))

separated = np.zeros_like(gray)
for x, y, r in coins:
    cv2.circle(separated, (int(x), int(y)), int(r * 0.85) + 5, 0, -1)
    cv2.circle(separated, (int(x), int(y)), int(r * 0.85), 255, -1)

canny = cv2.Canny(separated, 30, 150)

dilated = cv2.dilate(canny, None, iterations = 1)

contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

markers = np.zeros(mask.shape, np.int32)
markers[mask == 0] = 1
for label, c in enumerate(contours, 2):
    cv2.drawContours(markers, [c], -1, label, -1)
cv2.watershed(image, markers)

shapes = []
for label in range(2, len(contours) + 2):
    region = (markers == label).astype(np.uint8)
    found, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if found:
        shapes.append(cv2.convexHull(max(found, key = cv2.contourArea)))

rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
cv2.drawContours(rgb, shapes, -1, (0, 255, 0), 2)
print("Number of objects:", len(shapes))

stages = [("Grayscale", gray), ("Blurred", blur), ("Separated coins", separated),
          ("Canny edges", canny), ("Dilated", dilated), (f"Objects: {len(shapes)}", rgb)]
plt.figure(figsize = (15, 8))
for i, (title, img) in enumerate(stages, 1):
    plt.subplot(2, 3, i)
    plt.imshow(img, cmap = "gray" if img.ndim == 2 else None)
    plt.title(title)
    plt.axis("off")
plt.tight_layout()
plt.savefig(Path(__file__).parent / "result.png", dpi = 150)
plt.show()