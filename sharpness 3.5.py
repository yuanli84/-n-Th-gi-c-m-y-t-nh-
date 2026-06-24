import sys
from pathlib import Path
import cv2
import numpy as np

# =====================================================
# CONFIG
# =====================================================

INPUT_DIR = Path("data/data_test_handmade")
OUTPUT_DIR = Path("data/sharpness 3.51")

# Mức sharpness: 2.0 = vừa | 3.0 = mạnh | 5.0 = rất mạnh
STRENGTH = 3.51

# Chất lượng JPEG đầu ra (1–100)
QUALITY = 95

# =====================================================

SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def sharpen(img: np.ndarray, strength: float) -> np.ndarray:
    """
    High-boost sharpening:
      detail   = original - gaussian_blur
      result   = original + detail * strength
    """
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=2)
    detail = cv2.subtract(img, blurred)
    sharpened = cv2.addWeighted(img, 1.0, detail, strength, 0)

    return np.clip(sharpened, 0, 255).astype(np.uint8)


def process_image(src: Path, dst: Path) -> bool:
    try:
        img = cv2.imread(str(src), cv2.IMREAD_COLOR)

        if img is None:
            print(f"[SKIP] Không đọc được: {src}")
            return False

        result = sharpen(img, STRENGTH)

        dst.parent.mkdir(parents=True, exist_ok=True)

        ext = dst.suffix.lower()

        if ext in {".jpg", ".jpeg"}:
            cv2.imwrite(
                str(dst),
                result,
                [cv2.IMWRITE_JPEG_QUALITY, QUALITY]
            )

        elif ext == ".png":
            cv2.imwrite(
                str(dst),
                result,
                [cv2.IMWRITE_PNG_COMPRESSION, 3]
            )

        else:
            cv2.imwrite(str(dst), result)

        print(
            f"[OK] {src.relative_to(INPUT_DIR)} "
            f"-> {dst.relative_to(OUTPUT_DIR.parent)}"
        )

        return True

    except Exception as e:
        print(f"[ERR] {src.name}: {e}")
        return False


def main():
    input_dir = INPUT_DIR.resolve()
    output_dir = OUTPUT_DIR.resolve()

    if not input_dir.exists():
        sys.exit(
            f"\n[ERROR] Không tìm thấy thư mục input:\n"
            f"  {input_dir}\n"
        )

    images = sorted(
        f for f in input_dir.rglob("*")
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXT
    )

    if not images:
        sys.exit(
            f"\n[ERROR] Không tìm thấy ảnh nào trong:\n"
            f"  {input_dir}\n"
        )

    print("\n" + "=" * 70)
    print(f"INPUT    : {input_dir}")
    print(f"OUTPUT   : {output_dir}")
    print(f"STRENGTH : {STRENGTH}")
    print(f"QUALITY  : {QUALITY}")
    print(f"Tổng ảnh : {len(images)}")
    print("=" * 70 + "\n")

    ok = 0
    fail = 0

    for src in images:
        rel = src.relative_to(input_dir)
        dst = output_dir / rel

        if process_image(src, dst):
            ok += 1
        else:
            fail += 1

    print("\n" + "=" * 70)
    print(f"Hoàn thành : {ok} ảnh OK | {fail} ảnh lỗi")
    print(f"Lưu tại    : {output_dir}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()