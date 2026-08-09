import cv2
import numpy as np
from PIL import Image, ImageOps

from dullrazor import remove_hair

# Cobertura máxima de la máscara de vello que se considera fisiológicamente
# plausible. DullRazor se calibró sobre imágenes dermatoscópicas (superficie
# pulida por luz polarizada + gel de inmersión), donde solo el vello real
# genera el patrón que detecta el filtro Black-Hat. En fotos clínicas o de
# móvil, la textura natural de la piel (poros, arrugas, relieve de la propia
# lesión) puede generar el mismo patrón y disparar la máscara sobre casi toda
# la imagen; cuando eso pasa, el inpainting destruye la lesión en vez de
# limpiarla. Por encima de este umbral se descarta el resultado del inpaint.
COBERTURA_MASCARA_MAXIMA = 0.35


def prepare_image(imagen_pil, size=260, modo_dullrazor="auto", umbral_cobertura=COBERTURA_MASCARA_MAXIMA):
    """
    Pipeline de preprocesado para inferencia, fiel a `predict_lesion` (Celda 10
    del notebook DermTrace): corrección EXIF -> redimensionado a `size`x`size`
    PRIMERO -> DullRazor DESPUÉS (el kernel de 17px está calibrado para esa
    escala, no para la resolución original de la foto) -> RGB float32 sin
    normalizar (el modelo aplica su propio `preprocess_input` en una capa
    Lambda interna).

    Se ejecuta una única vez y se reutiliza tanto para mostrar el
    preprocesado en pantalla como para la predicción, evitando aplicar la
    eliminación de vello dos veces.

    `modo_dullrazor`:
      - "auto" (por defecto): aplica DullRazor salvo que la máscara cubra más
        de `umbral_cobertura` de la imagen, señal de que está confundiendo
        textura de piel/lesión con vello real.
      - True: fuerza aplicar DullRazor pase lo que pase.
      - False: fuerza no aplicarlo (imagen solo redimensionada).

    Devuelve (original_rgb, mascara_o_None, procesada_rgb, entrada_modelo, info),
    donde `info` = {"dullrazor_aplicado": bool, "cobertura_mascara": float}.
    """

    imagen_pil = ImageOps.exif_transpose(imagen_pil)
    img_rgb_completa = np.array(imagen_pil.convert("RGB"))
    img_bgr = cv2.cvtColor(img_rgb_completa, cv2.COLOR_RGB2BGR)

    img_bgr = cv2.resize(img_bgr, (size, size))
    original_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    mascara = None
    cobertura_mascara = 0.0
    dullrazor_aplicado = False
    procesada_bgr = img_bgr

    if modo_dullrazor is not False:
        candidata_bgr, mascara = remove_hair(img_bgr, return_mask=True)
        cobertura_mascara = float(np.count_nonzero(mascara)) / mascara.size

        usar_candidata = (modo_dullrazor is True) or (cobertura_mascara <= umbral_cobertura)
        if usar_candidata:
            procesada_bgr = candidata_bgr
            dullrazor_aplicado = True

    procesada_rgb = cv2.cvtColor(procesada_bgr, cv2.COLOR_BGR2RGB)
    entrada_modelo = procesada_rgb.astype(np.float32)

    info = {
        "dullrazor_aplicado": dullrazor_aplicado,
        "cobertura_mascara": cobertura_mascara,
    }

    return original_rgb, mascara, procesada_rgb, entrada_modelo, info
