import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def convert_to_grayscale(image_path):
    """
    이미지 파일을 입력받아 흑백 이미지로 변환하는 함수
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"이미지를 불러올 수 없습니다: {image_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return gray

def convert_to_binary(grayscale_image, reverse=False):
    """
    흑백 이미지를 binary 이미지로 변환하는 함수
    reverse가 True면 흑백의 1/0을 반전하여 변환
    """
    thresh_type = cv2.THRESH_BINARY_INV if reverse else cv2.THRESH_BINARY
    _, binary = cv2.threshold(grayscale_image, 127, 255, thresh_type)
    return binary


def dilate_image(binary_image, kernel):
    """
    binary 이미지와 dilation 연산을 하는 함수
    """
    dilated = cv2.dilate(binary_image, kernel, iterations=1)
    return dilated


def erode_image(binary_image, kernel):
    """
    binary 이미지와 erosion 연산을 하는 함수
    """
    eroded = cv2.erode(binary_image, kernel, iterations=1)
    return eroded


def opening_image(binary_image, kernel):
    """
    binary 이미지와 opening 연산을 하는 함수
    """
    opened = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, kernel)
    return opened


def closing_image(binary_image, kernel):
    """
    binary 이미지와 closing 연산을 하는 함수
    """
    closed = cv2.morphologyEx(binary_image, cv2.MORPH_CLOSE, kernel)
    return closed


def plot_results(images: dict[str, np.ndarray]) -> None:
    titles = list(images.keys())
    arrays = list(images.values())
    count = len(arrays)
    cols = 3
    rows = (count + cols - 1) // cols

    plt.figure(figsize=(16, 4 * rows))
    for idx, (title, array) in enumerate(zip(titles, arrays), start=1):
        plt.subplot(rows, cols, idx)
        plt.imshow(array, cmap="gray", vmin=0, vmax=255)
        plt.title(title)
        plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent
    image_path = script_dir / "morph_2.jpg"

    if not image_path.exists():
        raise FileNotFoundError(
            f"Required input image not found in {script_dir}"
        )

    # 원본 이미지 읽기
    original = cv2.imread(str(image_path))
    if original is None:
        raise ValueError(f"이미지를 불러올 수 없습니다: {image_path}")

    # 흑백 변환
    gray = convert_to_grayscale(str(image_path))

    # Binary 변환
    binary = convert_to_binary(gray, reverse=True)

    # Kernel 리스트 정의
    kernels = {
        "5x5 Box": np.ones((5, 5), np.uint8),
        "10x10 Box": np.ones((10, 10), np.uint8),
        "Ellipse 5x5": cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        "Ellipse 17x17": cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)),
        "Cross 5x5": cv2.getStructuringElement(cv2.MORPH_CROSS, (5, 5)),
        "Vertical Line 1x20": cv2.getStructuringElement(cv2.MORPH_RECT, (1, 20)),
    }

    # 각 커널에 대해 연산 수행 및 시각화
    for kernel_name, kernel in kernels.items():
        plt.figure(figsize=(18, 6))

        # 바이너리 원본
        plt.subplot(2, 3, 1)
        plt.imshow(binary, cmap='gray')
        plt.title('Binary Original')
        plt.axis('off')

        # 커널 형태
        plt.subplot(2, 3, 2)
        plt.imshow(kernel, cmap='gray')
        plt.title(f'Kernel: {kernel_name}')
        plt.axis('off')

        # Dilation
        dilated = dilate_image(binary, kernel)
        plt.subplot(2, 3, 3)
        plt.imshow(dilated, cmap='gray')
        plt.title('Dilate')
        plt.axis('off')

        # Erosion
        eroded = erode_image(binary, kernel)
        plt.subplot(2, 3, 4)
        plt.imshow(eroded, cmap='gray')
        plt.title('Erode')
        plt.axis('off')

        # Opening
        opened = opening_image(binary, kernel)
        plt.subplot(2, 3, 5)
        plt.imshow(opened, cmap='gray')
        plt.title('Opening')
        plt.axis('off')

        # Closing
        closed = closing_image(binary, kernel)
        plt.subplot(2, 3, 6)
        plt.imshow(closed, cmap='gray')
        plt.title('Closing')
        plt.axis('off')

        plt.tight_layout()
        plt.show()


