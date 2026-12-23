"""
1 Sarah Mohamed Ayman 24030300
2 Mennatallah Mohamed Mahdi 24030258
3 Abdelrahman Sameh Meryt 24030187

"""

import argparse
import numpy as np
import cv2
import matplotlib.pyplot as plt

# ===== 1. Problem formulation =====
LEVELS = np.arange(256, dtype=float)
AMOUNT = 0.4
EPS = 1e-12
RULES = [("Dark", "Darker"), ("Medium", "Medium"), ("Bright", "Brighter")]

# ===== 2. Fuzzification =====
def trapmf(x, a, b, c, d):
    rise = (x - a) / (b - a)
    fall = (d - x) / (d - c)
    return np.clip(np.minimum(rise, fall), 0.0, 1.0)

def fuzzify(x):
    dark = trapmf(x, -1, 0, 50, 100)
    medium = trapmf(x, 70, 125, 125, 180)
    bright = trapmf(x, 150, 205, 255, 256)
    return np.stack([dark, medium, bright], axis=1)

# ===== 3. Rule base (output sets) =====
def output_sets():
    darker = trapmf(LEVELS, -1, 0, 30, 110)
    medium = trapmf(LEVELS, 70, 125, 125, 180)
    brighter = trapmf(LEVELS, 145, 225, 255, 256)
    return np.stack([darker, medium, brighter])

# ===== 4 and 5. Inference and defuzzification =====
def lut_mamdani():
    firing = fuzzify(LEVELS)
    clipped = np.minimum(firing[:, :, None], output_sets()[None, :, :])
    aggregated = clipped.max(axis=1)
    return (aggregated * LEVELS).sum(axis=1) / (aggregated.sum(axis=1) + EPS)

def lut_sugeno(amount):
    firing = fuzzify(LEVELS)
    darker = LEVELS * (1.0 - amount)
    same = LEVELS
    brighter = LEVELS + amount * (255.0 - LEVELS)
    outputs = np.stack([darker, same, brighter], axis=1)
    return (firing * outputs).sum(axis=1) / (firing.sum(axis=1) + EPS)

# ===== 6. Implementation =====
def build_lut(method, amount):
    values = lut_mamdani() if method == "mamdani" else lut_sugeno(amount)
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)

def enhance(image, lut):
    return lut[image]

# ===== 6. Performance evaluation =====
def mse(a, b):
    return float(np.mean((a.astype(float) - b.astype(float)) ** 2))

def psnr(a, b):
    error = mse(a, b)
    return float("inf") if error == 0 else 10.0 * np.log10(255.0 ** 2 / error)

def contrast(image):
    return float(image.std())

# ===== Input image =====
def load_image(path):
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise SystemExit(f"Cannot read image: {path}")
    return image

def make_demo_image():
    height, width = 360, 540
    image = np.tile(np.linspace(85, 160, width), (height, 1)).astype(np.uint8)
    cv2.circle(image, (140, 180), 90, 60, -1)
    cv2.rectangle(image, (300, 70), (480, 290), 195, -1)
    triangle = np.array([[230, 330], [300, 240], [370, 330]])
    cv2.fillPoly(image, [triangle], 125)
    noise = np.random.default_rng(0).normal(0, 3, image.shape)
    return np.clip(image + noise, 0, 255).astype(np.uint8)

# ===== Results figure =====
def show_results(original, enhanced, lut, method, out_file):
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    ax[0, 0].imshow(original, cmap="gray", vmin=0, vmax=255)
    ax[0, 0].set_title("Original image")
    ax[0, 1].imshow(enhanced, cmap="gray", vmin=0, vmax=255)
    ax[0, 1].set_title(f"Enhanced image ({method})")
    ax[0, 2].plot(LEVELS, LEVELS, "--", color="gray", label="No change")
    ax[0, 2].plot(LEVELS, lut, color="purple", label="Fuzzy system")
    ax[0, 2].set_title("Input-output curve")
    ax[0, 2].legend()
    ax[1, 0].hist(original.ravel(), bins=256, range=(0, 255), color="gray")
    ax[1, 0].set_title("Histogram: original")
    ax[1, 1].hist(enhanced.ravel(), bins=256, range=(0, 255), color="purple")
    ax[1, 1].set_title("Histogram: enhanced")
    firing = fuzzify(LEVELS)
    for column, name in enumerate(["Dark", "Medium", "Bright"]):
        ax[1, 2].plot(LEVELS, firing[:, column], label=name)
    ax[1, 2].set_title("Membership functions")
    ax[1, 2].legend()
    for axis in ax[0, :2]:
        axis.axis("off")
    plt.tight_layout()
    fig.savefig(out_file, dpi=120)
    plt.show()

# ===== Main program =====
def main():
    parser = argparse.ArgumentParser(description="Fuzzy logic contrast enhancement")
    parser.add_argument("image", nargs="?", help="path to an image (optional)")
    parser.add_argument("--method", choices=["sugeno", "mamdani"], default="sugeno")
    parser.add_argument("--amount", type=float, default=AMOUNT)
    args = parser.parse_args()

    original = load_image(args.image) if args.image else make_demo_image()
    for number, (condition, result) in enumerate(RULES, start=1):
        print(f"Rule {number}: IF pixel is {condition} THEN output is {result}")
    lut = build_lut(args.method, args.amount)
    enhanced = enhance(original, lut)
    cv2.imwrite("original.png", original)
    cv2.imwrite(f"enhanced_{args.method}.png", enhanced)
    print(f"MSE             : {mse(original, enhanced):.2f}")
    print(f"PSNR            : {psnr(original, enhanced):.2f} dB")
    print(f"Contrast (std)  : {contrast(original):.2f} -> {contrast(enhanced):.2f}")
    print(f"Intensity range : {original.min()}-{original.max()} -> {enhanced.min()}-{enhanced.max()}")
    show_results(original, enhanced, lut, args.method, f"results_{args.method}.png")

if __name__ == "__main__":
    main()
