import base64
import hashlib
import io
import json
import re
import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow.keras.applications.convnext import preprocess_input

from gradcam import explain
from preprocess import prepare_image

try:
    from streamlit_paste_button import paste_image_button
    PASTE_DISPONIBLE = True
except ImportError:
    PASTE_DISPONIBLE = False

try:
    from streamlit_cropper import st_cropper
    CROPPER_DISPONIBLE = True
except ImportError:
    CROPPER_DISPONIBLE = False

# --------------------------------------------------
# Configuración de la página
# --------------------------------------------------

st.set_page_config(
    page_title="DermTrace",
    page_icon="🔬",
    layout="wide"
)

# En móvil, el padding lateral por defecto de Streamlit deja muy poco ancho
# útil para widgets como el recorte de imagen. Lo reducimos solo en pantallas
# estrechas para ganar espacio, sin afectar al layout de escritorio.
st.markdown(
    """
    <style>
    @media (max-width: 640px) {
        .block-container {
            padding-left: 0.6rem;
            padding-right: 0.6rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------
# Configuración clínica y de clases
# --------------------------------------------------

IMG_SIZE = 260

MALIGNAS = {"mel", "bcc", "akiec"}

NOMBRES = {
    "akiec": "Queratosis actínica",
    "bcc": "Carcinoma basocelular",
    "bkl": "Queratosis benigna",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Nevus melanocítico",
    "vasc": "Lesión vascular"
}

CATEGORIA_CLASE = {
    "mel": "Maligna",
    "bcc": "Maligna",
    "akiec": "Pre-maligna",
    "nv": "Benigna",
    "bkl": "Benigna",
    "df": "Benigna",
    "vasc": "Benigna",
}

COLOR_CATEGORIA = {
    "Maligna": "#E53935",
    "Pre-maligna": "#FB8C00",
    "Benigna": "#43A047",
}

DESCRIPCIONES = {
    "mel": "Tipo de cáncer de piel que requiere valoración médica especializada.",
    "bcc": "Cáncer cutáneo de crecimiento lento que debe tratarse.",
    "akiec": "Lesión precancerosa con riesgo de evolucionar a carcinoma.",
    "nv": "Lesión pigmentada benigna muy frecuente.",
    "bkl": "Lesión benigna de la piel.",
    "df": "Tumor cutáneo benigno del tejido fibroso.",
    "vasc": "Lesión de origen vascular generalmente benigna."
}

# Umbral de alerta por riesgo maligno acumulado P(mel)+P(bcc)+P(akiec),
# igual al usado en el predictor del notebook (Celda 10).
UMBRAL_ALERTA_ACUMULADA = 0.20

# Puntos de calibración de sensibilidad para melanoma medidos en el notebook
# (Celda 8.2/8.3, calibrados en validación): umbral de probabilidad -> sensibilidad.
# t=0.076 y t=0.030 son los únicos puntos formalmente validados (90% y 95%).
# El punto (0.50, 0.80) es una referencia aproximada sin calibración especial
# (recall observado en el Experimento 1 con DullRazor). Sensibilidades
# intermedias (p.ej. 85%) se estiman por interpolación log-lineal.
ANCLAS_CALIBRACION = [
    (0.50, 0.80),
    (0.076, 0.912),
    (0.030, 0.971),
]


def umbral_para_sensibilidad(sensibilidad_objetivo):
    puntos = sorted(ANCLAS_CALIBRACION, key=lambda p: p[1])
    if sensibilidad_objetivo <= puntos[0][1]:
        return puntos[0][0]
    if sensibilidad_objetivo >= puntos[-1][1]:
        return puntos[-1][0]
    for (t0, s0), (t1, s1) in zip(puntos, puntos[1:]):
        if s0 <= sensibilidad_objetivo <= s1:
            frac = (sensibilidad_objetivo - s0) / (s1 - s0)
            log_t = np.log(t0) + frac * (np.log(t1) - np.log(t0))
            return float(np.exp(log_t))
    return puntos[-1][0]


def decidir_clase(probabilidades, clases, umbral_mel):
    """
    Regla de decisión clínica igual a `predict_with_melanoma_threshold` del
    notebook: si P(melanoma) supera el umbral calibrado, se prioriza esa
    hipótesis (por el alto coste clínico de un falso negativo); si no, se
    usa la clase de mayor probabilidad entre el resto.
    """
    mel_idx = clases.index("mel") if "mel" in clases else None
    if mel_idx is not None and probabilidades[mel_idx] >= umbral_mel:
        return mel_idx
    temp = probabilidades.copy()
    if mel_idx is not None:
        temp[mel_idx] = -1.0
    return int(np.argmax(temp))


# --------------------------------------------------
# Carga del modelo
# --------------------------------------------------

@st.cache_resource
def cargar_modelo():

    modelo = tf.keras.models.load_model(
        "dullrazor_ConvNeXtSmall_best.keras",
        custom_objects={
            "preprocess_input": preprocess_input
        }
    )

    with open("labels.json") as f:
        clases = json.load(f)

    return modelo, clases


modelo, CLASES = cargar_modelo()


@st.cache_data
def _logo_base64():
    with open("logo.png", "rb") as f:
        return base64.b64encode(f.read()).decode()


# --------------------------------------------------
# Barra lateral (consolidada, sin scroll)
# --------------------------------------------------

with st.sidebar:

    st.markdown(
        f"""
        <div style="position: relative; padding: 12px 16px; margin-bottom: 24px;">
            <!-- Tarjeta con fondo rgb(241, 242, 246) y resplandor -->
            <div style="
                position: absolute;
                inset: 0;
                background: rgb(241, 242, 246);
                border-radius: 16px;
                box-shadow: 
                    0 8px 20px rgba(0, 0, 0, 0.06),
                    0 0 15px rgba(241, 242, 246, 0.8);
                border: 1px solid rgba(0, 0, 0, 0.05);
                z-index: 0;
            "></div>
        <img src="data:image/png;base64,{_logo_base64()}"
             style="position: relative; z-index: 1; width: 100%; display: block;" />
        </div>
        """,
        unsafe_allow_html=True
    )

    st.caption(
        " Clasificación automática de lesiones cutáneas mediante Deep Learning."
    )

    with st.expander("🧫 Lesiones clasificables", expanded=False):
        st.markdown(
            "🔴 **Malignas** · Melanoma, Carcinoma basocelular\n\n"
            "🟠 **Pre-maligna** · Queratosis actínica\n\n"
            "🟢 **Benignas** · Nevus melanocítico, Queratosis benigna, "
            "Dermatofibroma, Lesión vascular"
        )

    with st.expander("⚙️ Información del modelo", expanded=False):
        st.markdown(
            "🧠 **Arquitectura**: ConvNeXt Small + DullRazor\n\n"
            "📐 **Entrada**: 260×260\n\n"
            "🏷️ **Clases**: 7\n\n"
            "📚 **Dataset**: HAM10000"
        )

    st.divider()

    st.markdown("##### ⚕️ Umbral clínico — melanoma")

    sensibilidad_pct = st.slider(
        "Sensibilidad objetivo",
        min_value=80,
        max_value=97,
        value=90,
        step=1,
        format="%d%%",
        help=(
            "Define qué tan agresivo es el modelo detectando melanoma. "
            "Umbrales más altos de sensibilidad reducen el riesgo de "
            "falsos negativos a costa de más falsas alarmas."
        )
    )

    umbral_mel = umbral_para_sensibilidad(sensibilidad_pct / 100.0)

    st.caption(
        f"Umbral de decisión P(mel) ≥ **{umbral_mel:.3f}**. "
        "Calibrado en validación para 90% (t=0.076) y 95% (t=0.030) de "
        "sensibilidad; valores intermedios son una interpolación aproximada."
    )

# --------------------------------------------------
# Interfaz principal
# --------------------------------------------------

st.title("🔬 DermTrace")
st.markdown("##### Clasificación automática de lesiones cutáneas")
st.write(
    "Sube una imagen dermatoscópica, tómala con la cámara o pégala desde el "
    "portapapeles. El modelo estimará el tipo de lesión cutánea."
)

# --------------------------------------------------
# Entrada de imagen: archivo / cámara / portapapeles
# --------------------------------------------------


def _bytes_de_imagen(valor):
    if valor is None:
        return None
    if hasattr(valor, "getvalue"):
        return valor.getvalue()
    buf = io.BytesIO()
    valor.save(buf, format="PNG")
    return buf.getvalue()


def _registrar_fuente(nombre_fuente, valor):
    b = _bytes_de_imagen(valor)
    if b is None:
        return
    vistos = st.session_state.setdefault("bytes_por_fuente", {})
    if vistos.get(nombre_fuente) != b:
        vistos[nombre_fuente] = b
        st.session_state["imagen_activa_bytes"] = b


def _cargar_imagen_demo():
    """Carga demo-image.jpg como fuente activa, para poder probar la app
    sin necesidad de subir, fotografiar o pegar una imagen propia."""
    with open("demo-image.jpg", "rb") as f:
        b = f.read()
    vistos = st.session_state.setdefault("bytes_por_fuente", {})
    if vistos.get("demo") != b:
        vistos["demo"] = b
        st.session_state["imagen_activa_bytes"] = b


def _es_movil():
    """Detecta el tipo de dispositivo por el User-Agent que envía el
    navegador. Se usa para elegir cómo se toma la foto: en móvil interesa
    forzar la app de cámara nativa (autoenfoque real); en escritorio no hay
    cámara nativa que abrir, así que se usa el flujo de webcam del navegador
    (st.camera_input), que ahí sí funciona bien."""
    try:
        agente = st.context.headers.get("User-Agent", "")
    except Exception:
        return False
    return bool(re.search(r"Mobi|Android|iPhone|iPad|iPod", agente, re.IGNORECASE))


fuente_imagen = st.radio(
    "Fuente de la imagen",
    ["📁 Subir archivo", "📷 Cámara", "📋 Pegar imagen"],
    horizontal=True,
    key="fuente_imagen_radio",
    label_visibility="collapsed",
)

if st.button("🧪 Usar imagen de demo"):
    _cargar_imagen_demo()

# Solo se instancia el widget de la fuente seleccionada: st.tabs() monta el
# contenido de TODAS las pestañas aunque estén ocultas, lo que activaba la
# cámara del dispositivo en segundo plano incluso sin abrir esa pestaña.
if fuente_imagen == "📁 Subir archivo":
    archivo = st.file_uploader(
        "Selecciona una imagen",
        type=["jpg", "jpeg", "png", "webp"]
    )
    _registrar_fuente("archivo", archivo)

elif fuente_imagen == "📷 Cámara":
    if _es_movil():
        # st.camera_input abre un flujo de vídeo dentro del propio
        # navegador, que en muchos móviles no autoenfoca bien y no se puede
        # controlar desde Streamlit. En su lugar usamos un file_uploader
        # normal y le añadimos por JavaScript el atributo HTML
        # `capture="environment"`, que hace que el móvil abra directamente
        # su app de cámara nativa (con autoenfoque completo) en vez del
        # selector de archivos. Ese atributo solo lo respetan de forma
        # fiable los navegadores móviles cuando además `accept` es un tipo
        # MIME genérico como "image/*"; el `accept` que genera
        # st.file_uploader es una lista de extensiones (".jpg,.png,..."), y
        # con eso Android suele ignorar `capture` y mostrar el mismo menú
        # (Cámara/Galería/Archivos) que en "Subir archivo". Por eso forzamos
        # también el `accept` aquí.
        # st.markdown no ejecuta <script> insertados por innerHTML, así que
        # para tocar el DOM de la página madre desde aquí hace falta un
        # componente en iframe (st.components.v1.html), que sí ejecuta su
        # script y puede acceder a window.parent.document (mismo origen).
        st.components.v1.html(
            """
            <script>
            (function() {
                function aplicarCapturaNativa() {
                    var doc = window.parent.document;
                    doc.querySelectorAll('[data-testid="stFileUploader"]').forEach(function(contenedor) {
                        var etiqueta = contenedor.querySelector('label');
                        if (etiqueta && etiqueta.textContent.indexOf('Toma una foto de la lesión') !== -1) {
                            var input = contenedor.querySelector('input[type="file"]');
                            if (input && input.getAttribute('capture') !== 'environment') {
                                input.setAttribute('capture', 'environment');
                                input.setAttribute('accept', 'image/*');
                            }
                        }
                    });
                }
                aplicarCapturaNativa();
                if (!window.parent._dermtraceCapturaObserver) {
                    window.parent._dermtraceCapturaObserver = new MutationObserver(aplicarCapturaNativa);
                    window.parent._dermtraceCapturaObserver.observe(
                        window.parent.document.body, {childList: true, subtree: true}
                    );
                }
            })();
            </script>
            """,
            height=0,
        )
        foto_camara = st.file_uploader(
            "Toma una foto de la lesión",
            type=["jpg", "jpeg", "png", "webp"],
            key="uploader_camara_nativa",
        )
        st.caption(
            "📱 Se abrirá directamente la app de cámara nativa del móvil "
            "(con autoenfoque). En Android puede aparecer solo la cámara; "
            "en iPhone Safari suele mostrar un menú donde 'Cámara' es la "
            "primera opción."
        )
    else:
        # En escritorio no existe una "cámara nativa" que abrir: se usa el
        # flujo estándar de webcam del navegador.
        foto_camara = st.camera_input("Toma una foto de la lesión")
    _registrar_fuente("camara", foto_camara)

elif fuente_imagen == "📋 Pegar imagen":
    if PASTE_DISPONIBLE:
        resultado_paste = paste_image_button(
            "📋 Pegar imagen del portapapeles",
            key="paste_button"
        )
        _registrar_fuente("portapapeles", resultado_paste.image_data)
    else:
        st.info(
            "Instala `streamlit-paste-button` (ver requirements.txt) para "
            "habilitar el pegado directo desde el portapapeles."
        )

imagen = None
imagen_bytes_activos = st.session_state.get("imagen_activa_bytes")

if imagen_bytes_activos:
    imagen_cargada = Image.open(io.BytesIO(imagen_bytes_activos)).convert("RGB")
    imagen_cargada = ImageOps.exif_transpose(imagen_cargada)

    if CROPPER_DISPONIBLE:
        st.markdown("### ✂️ Encuadra la lesión")
        st.caption(
            "Arrastra el recuadro para dejar solo la lesión y algo de piel "
            "alrededor. Es clave en fotos de móvil o de internet: reduce la "
            "piel de fondo que puede confundir al eliminador de vello y "
            "acerca el encuadre al de las imágenes dermatoscópicas de "
            "entrenamiento."
        )
        clave_recorte = f"recorte_{hashlib.md5(imagen_bytes_activos).hexdigest()[:12]}"

        # El componente st_cropper dibuja la imagen en un lienzo de tamaño
        # fijo en píxeles (por defecto hasta 700x700), que no se adapta al
        # ancho de la pantalla. En móvil eso hace que el lienzo sea más
        # ancho que la pantalla: aparece cortado, no se puede desplazar
        # dentro de él y arrastrar el recuadro se vuelve muy difícil.
        # Por eso generamos aquí una copia reducida solo para mostrar en el
        # recorte, y luego reescalamos las coordenadas para recortar sobre
        # la imagen original a resolución completa (sin pérdida de calidad).
        LADO_MAX_VISOR = 380
        ancho_orig, alto_orig = imagen_cargada.size
        factor_escala = min(
            LADO_MAX_VISOR / ancho_orig, LADO_MAX_VISOR / alto_orig, 1.0
        )

        if factor_escala < 1.0:
            imagen_para_recorte = imagen_cargada.resize(
                (
                    max(1, round(ancho_orig * factor_escala)),
                    max(1, round(alto_orig * factor_escala)),
                )
            )
        else:
            imagen_para_recorte = imagen_cargada

        caja = st_cropper(
            imagen_para_recorte,
            realtime_update=True,
            box_color="#E53935",
            aspect_ratio=(1, 1),
            return_type="box",
            should_resize_image=False,
            key=clave_recorte,
        )

        izquierda = max(0, int(round(caja["left"] / factor_escala)))
        arriba = max(0, int(round(caja["top"] / factor_escala)))
        ancho_recorte = min(
            ancho_orig - izquierda, int(round(caja["width"] / factor_escala))
        )
        alto_recorte = min(
            alto_orig - arriba, int(round(caja["height"] / factor_escala))
        )

        imagen = imagen_cargada.crop(
            (izquierda, arriba, izquierda + ancho_recorte, arriba + alto_recorte)
        )
    else:
        imagen = imagen_cargada
        st.info(
            "Instala `streamlit-cropper` (ver requirements.txt) para poder "
            "encuadrar la lesión antes de analizarla."
        )

# --------------------------------------------------
# Predicción
# --------------------------------------------------

if imagen is not None:

    modo_label = st.radio(
        "Eliminación de vello (DullRazor)",
        options=["Automático (recomendado)", "Forzar activado", "Forzar desactivado"],
        horizontal=True,
        key="modo_dullrazor_radio",
        help=(
            "Automático: aplica DullRazor salvo que detecte que está "
            "confundiendo textura de piel o de la lesión con vello real, en "
            "cuyo caso lo desactiva solo para esta imagen."
        )
    )
    modo_dullrazor = {
        "Automático (recomendado)": "auto",
        "Forzar activado": True,
        "Forzar desactivado": False,
    }[modo_label]

    original, mascara, procesada, entrada_modelo, info_preprocesado = prepare_image(
        imagen, size=IMG_SIZE, modo_dullrazor=modo_dullrazor
    )

    st.subheader("Preprocesamiento de la imagen (DullRazor)")

    if modo_dullrazor == "auto" and mascara is not None and not info_preprocesado["dullrazor_aplicado"]:
        st.warning(
            "⚠️ Se ha desactivado automáticamente la eliminación de vello: la "
            f"máscara cubría el {info_preprocesado['cobertura_mascara']:.0%} de "
            "la imagen, un valor poco realista para vello real — "
            "probablemente estaba confundiendo textura de piel o de la propia "
            "lesión con pelo. Se analiza la imagen redimensionada sin ese filtro."
        )

    if not info_preprocesado["dullrazor_aplicado"]:
        st.caption(
            "ℹ️ Esta imagen se analiza sin eliminación de vello. El modelo se "
            "entrenó exclusivamente con imágenes dermatoscópicas procesadas "
            "con DullRazor: en fotos clínicas o de móvil, o siempre que este "
            "filtro esté desactivado, trata el resultado como orientativo, "
            "con menor fiabilidad que sobre una imagen dermatoscópica estándar."
        )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.image(original, caption="Imagen original (260×260)", use_container_width=True)

    with col2:
        if mascara is not None:
            st.image(mascara, caption="Máscara de vello detectada", use_container_width=True)
        else:
            st.info("Eliminación de vello desactivada para esta imagen.")

    with col3:
        st.image(procesada, caption="Imagen tras eliminación de vello", use_container_width=True)

    if st.button("Analizar imagen", type="primary"):

        with st.spinner("Analizando imagen..."):

            x = np.expand_dims(entrada_modelo, axis=0)

            inicio = time.time()
            probabilidades = modelo.predict(x, verbose=0)[0]
            tiempo_prediccion = time.time() - inicio

            indice = decidir_clase(probabilidades, CLASES, umbral_mel)
            clase = CLASES[indice]
            confianza = float(probabilidades[indice])

            prob_maligna = float(
                sum(
                    probabilidades[CLASES.index(c)]
                    for c in MALIGNAS
                    if c in CLASES
                )
            )

            mel_idx = CLASES.index("mel") if "mel" in CLASES else None
            argmax_natural = int(np.argmax(probabilidades))
            marcado_por_umbral_sensibilidad = (
                mel_idx is not None
                and indice == mel_idx
                and argmax_natural != mel_idx
            )

        st.subheader("Resultado del análisis")
        st.success("Análisis completado")

        if marcado_por_umbral_sensibilidad:
            st.error(
                f"🚨 **Alerta por umbral de sensibilidad**: el modelo señala "
                f"**Melanoma** porque su probabilidad (P(mel) = {confianza:.1%}) "
                f"supera el umbral calibrado para {sensibilidad_pct}% de "
                f"sensibilidad (≥ {umbral_mel:.3f}) — **no** porque sea la "
                "predicción con mayor confianza ni porque el riesgo maligno "
                f"acumulado sea alto ({prob_maligna:.1%}). Este umbral prioriza "
                "no dejar pasar posibles melanomas por encima de la probabilidad "
                "global. **Se recomienda valoración dermatológica para "
                "confirmar o descartar.**"
            )
        elif prob_maligna > UMBRAL_ALERTA_ACUMULADA:
            st.error(
                f"⚠️ **Riesgo maligno acumulado elevado ({prob_maligna:.1%})**. "
                "La probabilidad combinada de melanoma, carcinoma basocelular "
                "y queratosis actínica supera el umbral clínico del "
                f"{UMBRAL_ALERTA_ACUMULADA:.0%}. **Se recomienda solicitar "
                "una valoración presencial con un dermatólogo.**"
            )
        else:
            st.success(
                "✓ Riesgo maligno acumulado dentro de rango bajo. Se sugiere "
                "mantener el seguimiento dermatológico habitual."
            )

        st.subheader(NOMBRES.get(clase, clase))
        st.write(DESCRIPCIONES.get(clase, ""))

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric("Confianza", f"{confianza*100:.2f}%")
            st.progress(float(confianza))

        with c2:
            st.metric("Probabilidad de malignidad", f"{prob_maligna*100:.2f}%")
            st.progress(float(prob_maligna))

        with c3:
            st.metric("Tiempo análisis", f"{tiempo_prediccion:.3f}s")

        st.markdown("## Nivel de riesgo")

        if prob_maligna < 0.3:
            st.success("🟢 Riesgo bajo de malignidad")
        elif prob_maligna < 0.7:
            st.warning("🟠 Riesgo moderado de malignidad")
        else:
            st.error("🔴 Riesgo alto de malignidad")

        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob_maligna * 100,
                number={"suffix": "%"},
                title={"text": "Riesgo malignidad"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#1f2933", "thickness": 0.3},
                    "steps": [
                        {"range": [0, 30], "color": "green"},
                        {"range": [30, 70], "color": "orange"},
                        {"range": [70, 100], "color": "red"}
                    ]
                }
            )
        )

        fig_pie = go.Figure(
            data=[
                go.Pie(
                    labels=["Benigna", "Maligna"],
                    values=[100 - prob_maligna * 100, prob_maligna * 100],
                    hole=0.5
                )
            ]
        )
        fig_pie.update_layout(title="Distribución del riesgo")

        col_g1, col_g2 = st.columns(2)
        with col_g1:
            st.plotly_chart(fig_pie, use_container_width=True)
        with col_g2:
            st.plotly_chart(fig_gauge, use_container_width=True)

        st.markdown("### Distribución de probabilidades")

        tabla = pd.DataFrame({
            "Clase": [NOMBRES.get(c, c) for c in CLASES],
            "Categoría": [CATEGORIA_CLASE.get(c, "Benigna") for c in CLASES],
            "Probabilidad (%)": np.round(probabilidades * 100, 2)
        })
        tabla = tabla.sort_values("Probabilidad (%)", ascending=False).reset_index(drop=True)

        st.markdown("## 🏆 Top 3 diagnósticos")
        for _, fila in tabla.head(3).iterrows():
            st.write(f"**{fila['Clase']}** → {fila['Probabilidad (%)']}%")

        orden_clases = list(tabla["Clase"])

        fig_bar = px.bar(
            tabla,
            x="Probabilidad (%)",
            y="Clase",
            orientation="h",
            text="Probabilidad (%)",
            color="Categoría",
            color_discrete_map=COLOR_CATEGORIA,
            category_orders={
                "Clase": orden_clases,
                "Categoría": ["Maligna", "Pre-maligna", "Benigna"]
            }
        )
        fig_bar.update_traces(texttemplate="%{text}%", textposition="outside")
        fig_bar.update_yaxes(title="")
        fig_bar.update_layout(height=400, legend_title_text="Categoría clínica")
        st.plotly_chart(fig_bar, use_container_width=True)

        st.dataframe(tabla, use_container_width=True, hide_index=True)

        # --------------------------------------------------
        # Grad-CAM
        # --------------------------------------------------

        st.markdown("---")
        st.subheader("🌡️ Análisis visual: áreas de atención del modelo")

        try:
            with st.spinner("Generando mapa de calor Grad-CAM..."):
                resultado_gradcam = explain(
                    img_rgb=procesada,
                    model_input_batch=x,
                    model=modelo,
                    pred_index=indice
                )

            col_gc1, col_gc2, col_gc3 = st.columns(3)

            with col_gc1:
                st.image(procesada, caption="Imagen procesada", use_container_width=True)

            with col_gc2:
                st.image(
                    resultado_gradcam["color_heatmap"],
                    caption="Mapa de calor (capa convolucional final)",
                    use_container_width=True
                )

            with col_gc3:
                st.image(
                    resultado_gradcam["superimposed"],
                    caption="Interpretación superpuesta",
                    use_container_width=True
                )

            st.info(
                "Este mapa resalta las zonas de la lesión que más han influido "
                "en el resultado del análisis. Los colores cálidos indican las "
                "regiones con mayor relevancia."
            )

        except Exception as e:
            st.error(f"Error al generar Grad-CAM: {e}")

        st.caption(
            "DermTrace es una herramienta de apoyo basada en inteligencia "
            "artificial. Los resultados son orientativos y no sustituyen el "
            "diagnóstico ni la valoración realizada por un profesional sanitario."
        )
else:
    st.info("Selecciona, fotografía o pega una imagen para comenzar el análisis.")
