# Nama : Ibnu Al Fatori
# NIM : 24343056
# Chapter : 6

import numpy as np
import cv2
import matplotlib.pyplot as plt
import time

# ==============================
# 1. HELPER
# ==============================
def create_fallback_image(size=256):
    img = np.zeros((size, size), dtype=np.uint8)
    cv2.rectangle(img, (50, 50), (200, 200), 150, -1)
    cv2.circle(img, (128, 128), 40, 220, -1)
    cv2.line(img, (0, 128), (255, 128), 100, 2)
    return img

# ==============================
# 2. NOISE
# ==============================
def gaussian_noise(img):
    noise = np.random.normal(0, 20, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)

def salt_pepper_noise(img, prob=0.05):
    noisy = img.copy()
    rand = np.random.rand(*img.shape)
    noisy[rand < prob/2] = 0
    noisy[rand > 1 - prob/2] = 255
    return noisy

def speckle_noise(img):
    noise = np.random.randn(*img.shape)
    return np.clip(img + img * noise, 0, 255).astype(np.uint8)

# ==============================
# 3. METRIK
# ==============================
def calculate_metrics(original, result):
    mse = np.mean((original.astype(float) - result.astype(float)) ** 2)
    psnr = 10 * np.log10(255**2 / mse) if mse > 0 else float('inf')

    C1, C2 = (0.01 * 255)**2, (0.03 * 255)**2
    mu1 = cv2.GaussianBlur(original.astype(float), (11,11), 1.5)
    mu2 = cv2.GaussianBlur(result.astype(float), (11,11), 1.5)

    sigma1 = cv2.GaussianBlur(original.astype(float)**2, (11,11), 1.5) - mu1**2
    sigma2 = cv2.GaussianBlur(result.astype(float)**2, (11,11), 1.5) - mu2**2
    sigma12 = cv2.GaussianBlur(original.astype(float)*result.astype(float), (11,11), 1.5) - mu1*mu2

    ssim = np.mean(((2*mu1*mu2 + C1)*(2*sigma12 + C2)) /
                   ((mu1**2 + mu2**2 + C1)*(sigma1 + sigma2 + C2)))

    # EPI
    s_ori_x = cv2.Sobel(original, cv2.CV_64F, 1, 0, ksize=3)
    s_ori_y = cv2.Sobel(original, cv2.CV_64F, 0, 1, ksize=3)
    s_res_x = cv2.Sobel(result, cv2.CV_64F, 1, 0, ksize=3)
    s_res_y = cv2.Sobel(result, cv2.CV_64F, 0, 1, ksize=3)

    grad_ori = np.sqrt(s_ori_x**2 + s_ori_y**2)
    grad_res = np.sqrt(s_res_x**2 + s_res_y**2)

    num = np.sum((grad_ori - np.mean(grad_ori)) * (grad_res - np.mean(grad_res)))
    den = np.sqrt(np.sum((grad_ori - np.mean(grad_ori))**2) * np.sum((grad_res - np.mean(grad_res))**2))

    epi = num / den if den != 0 else 0

    return mse, psnr, ssim, epi

# ==============================
# 4. FILTER
# ==============================
filters = {
    "Mean 3x3": lambda x: cv2.blur(x, (3,3)),
    "Mean 5x5": lambda x: cv2.blur(x, (5,5)),
    "Gaussian s1": lambda x: cv2.GaussianBlur(x, (5,5), 1),
    "Gaussian s2": lambda x: cv2.GaussianBlur(x, (7,7), 2),
    "Median 3x3": lambda x: cv2.medianBlur(x, 3),
    "Median 5x5": lambda x: cv2.medianBlur(x, 5),
}

# ==============================
# 5. MAIN
# ==============================
def run_experiment():
    print("\n" + "="*120)
    print(f"{'ANALISIS FILTER (TERMINAL + GUI)':^120}")
    print("="*120)

    original = cv2.imread("img.jpeg", cv2.IMREAD_GRAYSCALE)
    if original is None:
        original = create_fallback_image()
    else:
        original = cv2.resize(original, (256, 256))

    noises = {
        "Gaussian": gaussian_noise(original),
        "Salt & Pepper": salt_pepper_noise(original),
        "Speckle": speckle_noise(original)
    }

    for noise_name, noisy_img in noises.items():
        print(f"\n[NOISE] {noise_name}")

        results = []

        for fname, f in filters.items():
            start = time.time()
            result = f(noisy_img)
            runtime = time.time() - start

            mse, psnr, ssim, epi = calculate_metrics(original, result)

            if epi > 0.7:
                edge = "Excellent"
            elif epi > 0.4:
                edge = "Good"
            else:
                edge = "Poor"

            dist = "Minimal" if ssim > 0.85 else "High"

            results.append((fname, mse, psnr, ssim, epi, runtime, f"{edge}/{dist}"))

        # sorting berdasarkan PSNR
        results.sort(key=lambda x: x[2], reverse=True)

        # ===== TERMINAL =====
        print("-"*120)
        print(f"{'Filter':<15} | {'PSNR':<8} | {'SSIM':<8} | {'EPI':<8} | {'Time(s)':<10} | {'Visual':<15}")
        print("-"*120)

        for r in results:
            print(f"{r[0]:<15} | {r[2]:<8.2f} | {r[3]:<8.3f} | {r[4]:<8.3f} | {r[5]:<10.5f} | {r[6]}")

        print("-"*120)

        # ===== KESIMPULAN =====
        best_filter = results[0][0]
        best_psnr = results[0][2]
        best_ssim = results[0][3]
        best_epi = results[0][4]

        print(f"Kesimpulan: Filter terbaik untuk {noise_name} adalah {best_filter}")
        print(f"PSNR: {best_psnr:.2f} | SSIM: {best_ssim:.3f} | EPI: {best_epi:.3f}\n")

        # ===== GUI =====
        images = [("Original", original), ("Noisy", noisy_img)]

        # tambah semua hasil filter
        for fname, f in filters.items():
            images.append((fname, f(noisy_img)))

        rows = 2
        cols = 4

        plt.figure(figsize=(16, 8))  # lebar diperbesar

        for i in range(rows * cols):
            plt.subplot(rows, cols, i + 1)

            if i < len(images):
                title, img = images[i]
                plt.imshow(img, cmap='gray')
                plt.title(title, fontsize=10)
            else:
                plt.axis('off')

            plt.axis('off')

        plt.suptitle(f"Hasil Filtering - {noise_name}", fontsize=14)
        plt.tight_layout(rect=[0, 0, 1, 0.95])  # biar judul ga ketimpa
        plt.show()

# ==============================
# 6. RUN
# ==============================
if __name__ == "__main__":
    run_experiment()