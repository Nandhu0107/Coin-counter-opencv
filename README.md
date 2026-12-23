# Coin Counter with OpenCV

Counts touching coins in an image using classical computer vision, without a trained model.

## Method

1. Resize, convert to grayscale, and blur.
2. Threshold and close small gaps to separate coins from the dark background.
3. Find coin centres from distance-transform peaks.
4. Extract contours with Canny edge detection.
5. Refine boundaries with the watershed algorithm and count the regions.

On the development test image, the script reported **93 objects**. That image is not included in this repository.

## Getting Started

```bash
git clone https://github.com/Nandhu0107/Coin-counter-opencv.git
cd Coin-counter-opencv
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on macOS and Linux, then:

```bash
pip install -r requirements.txt
python main.py
```

Before running, add an image of coins on a dark background as `objects.jpg` in the project folder. The count is printed and the processing stages are saved to `result.png`.

## Limitations

The threshold and size limits are tuned for bright, round objects of similar size on a dark background. Other images may need different values. The count has not been compared with a manual count.

## Author

**Nandhagopal Rajasekaran** | [GitHub](https://github.com/Nandhu0107) | [LinkedIn](https://www.linkedin.com/in/nandhagopal-r-/)
