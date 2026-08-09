# -*- coding: utf-8 -*-
"""
Grad-CAM (Gradient-weighted Class Activation Mapping) para DermTrace AI.

Reproduce exactamente `make_gradcam_heatmap` / `display_gradcam` de la
Celda 11 del notebook: opera sobre el mismo array que ya se usó para la
predicción (float32, 0-255, sin normalizar de nuevo -- el modelo aplica su
propio `preprocess_input` en una capa Lambda interna) y genera el mismo
panel de 3 imágenes: original, mapa de calor y superposición final.
"""
import cv2
import numpy as np
import tensorflow as tf


def make_gradcam_heatmap(img_array, model, last_conv_layer_name=None, pred_index=None):
    """
    Genera el mapa de calor Grad-CAM resolviendo el problema de los grafos
    anidados e InputLayers en Keras 2 y 3.
    """
    # 1. Identificar el sub-modelo base (ConvNeXt) dentro del modelo clasificador
    base_model = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            base_model = layer
            break

    if base_model is None:
        base_model = model

    # 2. Encontrar la última capa convolucional (4D) si no se especifica
    if last_conv_layer_name is None:
        for layer in reversed(base_model.layers):
            try:
                if len(layer.output_shape) == 4 and layer.name != base_model.name:
                    last_conv_layer_name = layer.name
                    break
            except AttributeError:
                continue

    if last_conv_layer_name is None:
        for layer in reversed(base_model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv_layer_name = layer.name
                break

    if last_conv_layer_name is None:
        raise ValueError("No se encontró ninguna capa convolucional en el modelo.")

    # 3. Modelo intermedio para extraer gradientes de esa capa
    last_conv_layer = base_model.get_layer(last_conv_layer_name)
    base_grad_model = tf.keras.models.Model(
        inputs=base_model.inputs,
        outputs=[last_conv_layer.output, base_model.output]
    )

    # 4. Registrar operaciones en el GradientTape
    with tf.GradientTape() as tape:
        x = img_array

        for layer in model.layers:
            if layer == base_model:
                break
            if layer.__class__.__name__ == 'InputLayer':
                continue
            x = layer(x)

        last_conv_output, base_out = base_grad_model(x)

        preds = base_out
        head_started = False
        for layer in model.layers:
            if head_started:
                if layer.__class__.__name__ == 'InputLayer':
                    continue
                preds = layer(preds)
            if layer == base_model:
                head_started = True

        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    # 5. Gradientes y mapa de calor
    grads = tape.gradient(class_channel, last_conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    last_conv_output = last_conv_output[0]
    heatmap = last_conv_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
    return heatmap.numpy()


def overlay_gradcam(img_rgb, heatmap, alpha=0.4, colormap=cv2.COLORMAP_JET):
    """
    Superpone el mapa de calor sobre la imagen RGB, igual que en el notebook:
    resize simple del heatmap, JET, y mezcla `addWeighted(img, 0.6, heat, 0.4)`
    sin desenfoques adicionales.
    """
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_resized = cv2.resize(heatmap_uint8, (img_rgb.shape[1], img_rgb.shape[0]))

    color_heatmap = cv2.applyColorMap(heatmap_resized, colormap)
    color_heatmap = cv2.cvtColor(color_heatmap, cv2.COLOR_BGR2RGB)

    superimposed = cv2.addWeighted(img_rgb, 1 - alpha, color_heatmap, alpha, 0)
    return superimposed, color_heatmap


def explain(img_rgb, model_input_batch, model, pred_index):
    """
    Explicabilidad visual completa para la app: recibe la MISMA imagen RGB
    (260x260) y el MISMO batch ya preprocesado que se usó para predecir
    (evita reprocesar la imagen o normalizarla dos veces), y devuelve el
    mapa de calor crudo, coloreado y superpuesto -- los mismos tres paneles
    que `display_gradcam` en el notebook (original / mapa de calor / capa
    final superpuesta).
    """
    heatmap = make_gradcam_heatmap(model_input_batch, model, pred_index=pred_index)
    superimposed, color_heatmap = overlay_gradcam(img_rgb, heatmap, alpha=0.4)

    return {
        "heatmap": heatmap,
        "color_heatmap": color_heatmap,
        "superimposed": superimposed,
    }
