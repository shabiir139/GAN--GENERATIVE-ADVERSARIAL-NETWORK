"""show_latest.py
Open the most recent generated image from the `images/` folder.

Usage:
    python show_latest.py

This script finds the latest file matching `images/image_at_epoch_*.png` and
opens it with the default image viewer using PIL. If the environment has
matplotlib and you prefer inline display, set `USE_MATPLOTLIB=True` below.
"""
from pathlib import Path
import sys
try:
    from PIL import Image
except Exception:
    print("Pillow is required to run this script. Install with: pip install pillow")
    sys.exit(1)

USE_MATPLOTLIB = False

def find_latest_image(image_dir: Path):
    patterns = list(image_dir.glob("image_at_epoch_*.png"))
    if not patterns:
        return None
    # sort by name (timestamps/epoch numbers make this reliable)
    patterns.sort()
    return patterns[-1]

def main():
    repo_root = Path(__file__).resolve().parent
    image_dir = repo_root / "images"
    if not image_dir.exists():
        print("No `images/` directory found. Run `python model.py` first to generate images.")
        return

    latest = find_latest_image(image_dir)
    if latest is None:
        print("No generated images found in images/. Run training first.")
        return

    print(f"Opening latest image: {latest}")
    if USE_MATPLOTLIB:
        try:
            import matplotlib.pyplot as plt
            img = Image.open(latest)
            plt.imshow(img)
            plt.axis('off')
            plt.show()
            return
        except Exception as e:
            print("Matplotlib display failed, falling back to Image.show():", e)

    # Fallback: open with default image viewer
    try:
        Image.open(latest).show()
    except Exception as e:
        print("Failed to open the image with the default viewer:", e)

if __name__ == '__main__':
    main()
