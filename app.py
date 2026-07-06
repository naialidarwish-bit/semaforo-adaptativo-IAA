import streamlit as st
from ultralytics import YOLO
from PIL import Image
import cv2
import tempfile
import numpy as np

# ---------------------------------------------------
# CONFIGURACIÓN DE LA PÁGINA
# ---------------------------------------------------

st.set_page_config(
    page_title="Semáforo Inteligente",
    page_icon="🚦",
    layout="wide"
)

# ---------------------------------------------------
# CARGAR MODELO IA
# ---------------------------------------------------

@st.cache_resource
def cargar_modelo():
    return YOLO("yolov8n")

modelo = cargar_modelo()

# ---------------------------------------------------
# TÍTULO
# ---------------------------------------------------

st.title("🚦 SISTEMA INTELIGENTE DE GESTIÓN DEL TRÁFICO")

st.markdown(
"""
### Semáforo Adaptativo mediante Visión Computacional

**ODS 11 - Ciudades y Comunidades Sostenibles**
"""
)

st.info(
"El sistema utiliza Inteligencia Artificial (YOLOv8) para detectar vehículos, "
"calcular la carga vehicular y ajustar automáticamente el tiempo del semáforo."
)

st.divider()

# ---------------------------------------------------
# SUBIR ARCHIVO
# ---------------------------------------------------

tipo = st.radio(
    "Seleccione el tipo de archivo",
    ["Imagen", "Video"],
    horizontal=True
)

if tipo == "Imagen":

    archivo = st.file_uploader(
        "Suba una imagen",
        type=["jpg", "jpeg", "png"]
    )

else:

    archivo = st.file_uploader(
        "Suba un video",
        type=["mp4", "avi", "mov"]
    )

# ---------------------------------------------------
# COLUMNAS
# ---------------------------------------------------

col1, col2 = st.columns([2,1])

# ===================================================
# IMÁGENES
# ===================================================

if tipo == "Imagen" and archivo is not None:

    with col1:

        imagen = Image.open(archivo)

        resultado = modelo(imagen)

        imagen_detectada = resultado[0].plot()

        st.image(
            imagen_detectada,
            channels="BGR",
            use_container_width=True
        )

    with col2:

        autos = 0
        motos = 0
        buses = 0
        camiones = 0

        nombres = modelo.names

        for caja in resultado[0].boxes:

            clase = int(caja.cls)

            nombre = nombres[clase]

            if nombre == "car":
                autos += 1

            elif nombre == "motorcycle":
                motos += 1

            elif nombre == "bus":
                buses += 1

            elif nombre == "truck":
                camiones += 1

        carga = autos + motos + (buses * 3) + (camiones * 3)

        tiempo_tradicional = 30

        tiempo_inteligente = min(
            60,
            round(20 + carga * 0.8)
        )

        porcentaje = min(int(carga / 40 * 100),100)

        if carga < 15:
            estado = "BAJA"

        elif carga < 30:
            estado = "MEDIA"

        else:
            estado = "ALTA"

        st.header("📊 Resultados")

        st.metric("🚗 Autos", autos)
        st.metric("🏍️ Motos", motos)
        st.metric("🚌 Buses", buses)
        st.metric("🚚 Camiones", camiones)

        st.divider()

        st.metric("📈 Carga Vehicular", carga)

        st.progress(porcentaje)

        st.write(f"Nivel de ocupación: {porcentaje}%")

        st.metric(
            "🚦 Semáforo Tradicional",
            f"{tiempo_tradicional} s"
        )

        st.metric(
            "🚦 Semáforo Inteligente",
            f"{tiempo_inteligente} s"
        )

        if estado == "BAJA":
            st.success("🟢 Congestión Baja")

        elif estado == "MEDIA":
            st.warning("🟡 Congestión Media")

        else:
            st.error("🔴 Congestión Alta")

        st.divider()

        st.subheader("🚦 Estado del Semáforo")

        if tiempo_inteligente <= 30:

            st.markdown(
            """
            <div style="text-align:center;font-size:80px;">
            🔴<br>
            ⚪<br>
            ⚪
            </div>
            """,
            unsafe_allow_html=True
            )

        elif tiempo_inteligente <= 45:

            st.markdown(
            """
            <div style="text-align:center;font-size:80px;">
            ⚪<br>
            🟡<br>
            ⚪
            </div>
            """,
            unsafe_allow_html=True
            )

        else:

            st.markdown(
            """
            <div style="text-align:center;font-size:80px;">
            ⚪<br>
            ⚪<br>
            🟢
            </div>
            """,
            unsafe_allow_html=True
            )

        # ===================================================
# VIDEOS
# ===================================================

elif tipo == "Video" and archivo is not None:

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp:

        temp.write(archivo.read())

        ruta_video = temp.name

    video = cv2.VideoCapture(ruta_video)

    frame_video = col1.empty()

    col2.header("📊 Resultados")

    total_autos = 0
    total_motos = 0
    total_buses = 0
    total_camiones = 0

    cuadros = 0

    while video.isOpened():

        ret, frame = video.read()

        if not ret:
            break

        cuadros += 1

        resultado = modelo(frame, verbose=False)

        imagen = resultado[0].plot()

        frame_video.image(
            imagen,
            channels="BGR",
            use_container_width=True
        )

        autos = 0
        motos = 0
        buses = 0
        camiones = 0

        for caja in resultado[0].boxes:

            clase = int(caja.cls)

            nombre = modelo.names[clase]

            if nombre == "car":
                autos += 1

            elif nombre == "motorcycle":
                motos += 1

            elif nombre == "bus":
                buses += 1

            elif nombre == "truck":
                camiones += 1

        total_autos += autos
        total_motos += motos
        total_buses += buses
        total_camiones += camiones

    video.release()

    if cuadros > 0:

        autos = round(total_autos / cuadros)
        motos = round(total_motos / cuadros)
        buses = round(total_buses / cuadros)
        camiones = round(total_camiones / cuadros)

    else:

        autos = motos = buses = camiones = 0

    carga = autos + motos + buses*3 + camiones*3

    tiempo_tradicional = 30
    tiempo_inteligente = min(60, round(20 + carga*0.8))

    porcentaje = min(int(carga/40*100),100)

    col2.metric("🚗 Autos", autos)
    col2.metric("🏍️ Motos", motos)
    col2.metric("🚌 Buses", buses)
    col2.metric("🚚 Camiones", camiones)

    col2.divider()

    col2.metric("📈 Carga Vehicular", carga)

    col2.progress(porcentaje)

    col2.write(f"Nivel de ocupación: {porcentaje}%")

    col2.metric(
        "🚦 Semáforo Tradicional",
        f"{tiempo_tradicional} s"
    )

    col2.metric(
        "🚦 Semáforo Inteligente",
        f"{tiempo_inteligente} s"
    )

    if carga < 15:

        col2.success("🟢 Congestión Baja")

    elif carga < 30:

        col2.warning("🟡 Congestión Media")

    else:

        col2.error("🔴 Congestión Alta")

    col2.divider()

    col2.subheader("🚦 Estado del Semáforo")

    if tiempo_inteligente <= 30:

        col2.markdown(
        """
        <div style="text-align:center;font-size:80px;">
        🔴<br>
        ⚪<br>
        ⚪
        </div>
        """,
        unsafe_allow_html=True
        )

    elif tiempo_inteligente <= 45:

        col2.markdown(
        """
        <div style="text-align:center;font-size:80px;">
        ⚪<br>
        🟡<br>
        ⚪
        </div>
        """,
        unsafe_allow_html=True
        )

    else:

        col2.markdown(
        """
        <div style="text-align:center;font-size:80px;">
        ⚪<br>
        ⚪<br>
        🟢
        </div>
        """,
        unsafe_allow_html=True
        )

    col2.divider()

    if tiempo_inteligente > tiempo_tradicional:

        col2.success(
            f"✅ El algoritmo aumentó el tiempo de luz verde en {tiempo_inteligente-tiempo_tradicional} segundos para reducir la congestión."
        )

    elif tiempo_inteligente < tiempo_tradicional:

        col2.info(
            "✅ El tráfico es bajo. El sistema podría disminuir el tiempo de luz verde."
        )

    else:

        col2.info(
            "✅ El tiempo coincide con el de un semáforo tradicional."
        )

st.divider()

st.subheader("📋 Funcionamiento del algoritmo")

st.markdown("""
1. Se captura una imagen o video desde una cámara.
2. YOLOv8 detecta automáticamente los vehículos.
3. Se cuentan autos, motos, buses y camiones.
4. Se calcula la carga vehicular asignando mayor peso a buses y camiones.
5. El algoritmo determina el tiempo óptimo de luz verde mediante:

  ⏰ Tiempo Verde = 20 + (0.8 × Carga Vehicular) ⏰

6. El semáforo adapta automáticamente su duración para optimizar el flujo del tránsito.
""")

st.divider()

st.caption(
    "Proyecto desarrollado para la aplicación de Inteligencia Artificial "
    "en la gestión inteligente del tráfico vehicular. "
    "ODS 11 - Ciudades y Comunidades Sostenibles."
)