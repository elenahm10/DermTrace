import os
import cv2
import numpy as np

def remove_hair(img, return_mask=False):
    """
    Algoritmo DullRazor de eliminación de vello en imágenes dermatológicas:
    1. Extraer canal rojo (BGR index 2)
    2. Filtros morfológicos direccionales Black-Hat (0°, 45°, 90°, 135°)
    3. Umbralizado estricto (18) + Dilatación cruzada
    4. Restauración con Inpainting Navier-Stokes (INPAINT_NS, radio 2)
    """

    if img is None:
        return (None, None) if return_mask else None

        
    grayScale = img[:, :, 2] if len(img.shape) == 3 else img
    kernel_size = 17 
    angles = [0, 45, 90, 135]
    max_blackhat = np.zeros_like(grayScale)

    for angle in angles:
        kernel = np.zeros((kernel_size, kernel_size), dtype=np.uint8)
        kernel[kernel_size // 2, :] = 1
        centro = (kernel_size // 2, kernel_size // 2)
        M = cv2.getRotationMatrix2D(centro, angle, 1.0)
        rotated_kernel = cv2.warpAffine(kernel, M, (kernel_size, kernel_size))
        blackhat = cv2.morphologyEx(grayScale, cv2.MORPH_BLACKHAT, rotated_kernel)
        max_blackhat = cv2.max(max_blackhat, blackhat)

    _, mask = cv2.threshold(max_blackhat, 18, 255, cv2.THRESH_BINARY)
    cross_kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    mask = cv2.dilate(mask, cross_kernel, iterations=1)
    inpainted = cv2.inpaint(img, mask, inpaintRadius=2, flags=cv2.INPAINT_NS)

    if return_mask:
        return inpainted, mask
    return inpainted

def process_single_image(args):
    filename, src_path, out_dir = args
    dst_path = os.path.join(out_dir, filename)
    
    if os.path.exists(dst_path):
        return filename, True
        
    try:
        img_bgr = cv2.imread(src_path)
        if img_bgr is None:
            return filename, False

        inpainted_bgr = remove_hair(img_bgr, return_mask=False)
        cv2.imwrite(dst_path, inpainted_bgr)
        return filename, True
        
    except Exception as e:
        print(f"Error procesando {filename}: {e}")
        return filename, False