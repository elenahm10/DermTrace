# DermTrace
DermTrace es una aplicación basada en técnicas de Deep Learning y Computer Vision desarrollada para la clasificación automática de lesiones cutáneas a partir de imágenes dermatoscópicas. El proyecto utiliza el dataset HAM10000 y diferentes arquitecturas de redes neuronales convolucionales para analizar y clasificar las lesiones en siete categorías.
🎯 Descripción del proyecto

DermTrace es una aplicación basada en técnicas de Deep Learning y Computer Vision desarrollada para la clasificación automática de lesiones cutáneas a partir de imágenes dermatoscópicas.

El proyecto utiliza el dataset HAM10000 y diferentes arquitecturas de redes neuronales convolucionales para analizar y clasificar las lesiones en siete categorías.

🧠 Modelos utilizados
ConvNeXt-Small
EfficientNetV2-S
Stacking Ensemble
EfficientNetB0 como modelo inicial
🖼️ Preprocesamiento

Se implementó DullRazor para la eliminación de pelos presentes en las imágenes dermatoscópicas antes de realizar la clasificación.

El pipeline también incluye:

Corrección de orientación EXIF.
Redimensionamiento de las imágenes.
Preparación de las imágenes para el modelo.
🔬 Explicabilidad

Se incorporó Grad-CAM para visualizar las regiones de la imagen que tienen mayor influencia en la predicción del modelo.

🌐 Aplicación web

La aplicación web fue desarrollada utilizando Streamlit y permite:

Cargar imágenes de lesiones cutáneas.
Realizar predicciones mediante el modelo entrenado.
Visualizar las probabilidades de cada clase.
Mostrar información sobre la predicción.
Visualizar explicaciones mediante Grad-CAM.
Presentar métricas y resultados del análisis.
📊 Dataset

El proyecto utiliza HAM10000, un dataset de imágenes dermatoscópicas empleado para el desarrollo y evaluación de sistemas de clasificación de lesiones cutáneas.

👩‍💻 Contribuciones
Elena — Desarrolladora de aplicaciones de IA

Participó de forma sustancial en el desarrollo del notebook, completando sus primeras seis secciones, incluyendo la exploración de datos, la primera demostración visual del algoritmo DullRazor y el entrenamiento del primer modelo basado en EfficientNetB0.

También contribuyó al desarrollo de la aplicación web mediante Streamlit, trabajando en la estructura del proyecto, el flujo de carga de imágenes y el diseño visual de la aplicación, incluyendo la creación del logotipo.
