"""
App de Streamlit: generador de skins de Minecraft.

Tres funciones sobre el mismo CVAE: generar desde ruido con una condicion,
interpolar entre dos skins, y reconstruir una skin subida cambiandole la condicion.
En las tres, la skin elegida se ve puesta sobre el jugador en un visor 3D.

La estetica (tipografia pixelada, paleta y botones del juego) vive en `tema.py`,
y el visor 3D en `visor3d.py`.

    streamlit run prod/app.py

Corre en CPU, sin gradientes, y no descarga nada de internet: el modelo se
construye con `weights=None` y los pesos salen de `modelo.pth` (AGENTS.md, sec. 7).
"""
from __future__ import annotations

from functools import cache

import numpy as np
import streamlit as st
import torch

import tema
import utils
import visor3d

ESCALA = 6  # cuanto se amplia cada skin para mostrarla, sin suavizado
MAX_SKINS = 6
# La semilla solo identifica un sorteo del latente: semillas vecinas dan skins sin
# relacion y el valor no cambia la calidad. El tope es de usabilidad: un numero de
# hasta 4 cifras es facil de anotar y compartir.
SEMILLA_MAX = 9_999
# La temperatura escala z ~ N(0, I). Por debajo de 1 acerca las skins al centro del
# latente (mas prolijas y parecidas entre si); por encima las aleja (mas variadas y
# raras). Fuera de este rango el decoder sale de la zona que vio al entrenar.
TEMPERATURA_MIN, TEMPERATURA_MAX = 0.5, 1.5
ALTO_VISOR = 470  # alto del visor 3D en pixeles

st.set_page_config(page_title="Generador de skins de Minecraft", page_icon="⛏️",
                   layout="wide")


@cache
def hoja_de_estilos() -> str:
    """El CSS del tema se arma una sola vez: trae las fuentes en base64."""
    return tema.css()


st.html(hoja_de_estilos())


@st.cache_resource(show_spinner="Cargando el modelo...")
def cargar():
    """Carga el modelo una sola vez por sesion del servidor."""
    modelo, meta = utils.cargar_modelo(utils.RUTA_MODELO, "cpu")
    return modelo, meta


def mostrar_skin(columna, img, titulo: str, clave: str) -> None:
    """Dibuja una skin ampliada sin suavizado y ofrece el PNG real de 64x64."""
    columna.image(utils.ampliar(img, ESCALA), caption=titulo, width="stretch")
    columna.download_button("PNG 64x64", utils.a_png_bytes(img), f"{clave}.png",
                            "image/png", key=f"dl_{clave}", width="stretch")


def grilla_de_skins(imagenes, titulos, prefijo: str, columnas: int = 4) -> None:
    """Varias skins en filas de `columnas`, cada una con su boton de descarga."""
    for inicio in range(0, len(imagenes), columnas):
        fila = st.columns(columnas)
        for hueco, i in enumerate(range(inicio, min(inicio + columnas, len(imagenes)))):
            mostrar_skin(fila[hueco], imagenes[i], titulos[i], f"{prefijo}_{i}")


def vista_previa_3d(imagenes, titulos, slims, clave: str) -> None:
    """Visor 3D de una de las skins: se elige cual y se la ve puesta en el jugador.

    El visor corre en el navegador (CSS 3D, sin librerias), asi que girarlo o
    animarlo no provoca reruns de Streamlit.
    """
    st.subheader("Vista previa 3D")
    opciones = list(range(len(imagenes)))
    elegida = st.segmented_control(
        "Skin a probar", opciones, default=0, format_func=lambda i: titulos[i],
        key=f"v3d_{clave}_{len(imagenes)}")
    elegida = 0 if elegida is None else elegida
    brazos = "slim" if slims[elegida] else "classic"
    st.iframe(
        visor3d.html_visor(imagenes[elegida], slims[elegida], alto=ALTO_VISOR,
                           titulo=f"{titulos[elegida]} · {brazos}"),
        height=ALTO_VISOR)


def generar_skins(modelo, is_slim: bool, rgb01, semilla: int, cantidad: int,
                  temperatura: float = 1.0):
    """Genera `cantidad` skins ya posprocesadas, listas para usar en el juego."""
    condicion = utils.condicion_pedida(int(is_slim), rgb01)
    z = utils.muestrear_z(cantidad, modelo.dim_latente, semilla) * temperatura
    salida = utils.generar(modelo, np.repeat(condicion[None, :], cantidad, axis=0), z=z)
    return [utils.posprocesar(img, is_slim=is_slim)
            for img in utils.tensor_a_imagenes(salida)]


modelo, meta = cargar()

st.html(tema.cabecera(
    "Generador de skins",
    "Autoencoder variacional condicional con un encoder ResNet18 preentrenado en "
    "ImageNet y ajustado. TP Integrador de Redes Neuronales Profundas — UTN FRM.",
    "¡Ahora en 3D!",
))

with st.sidebar:
    st.header("El modelo")
    extra, metricas = meta.get("extra", {}), meta.get("metricas", {})
    st.write(f"**Arquitectura** · {meta['arquitectura']}")
    st.write(f"**Latente** · {meta['dim_latente']} dimensiones")
    st.write(f"**Condición** · {', '.join(meta['campos_condicion'])}")
    if extra:
        st.write(f"**Corrida** · {extra.get('corrida')}, epoch {extra.get('epoch')}")
    if metricas:
        st.metric("Fidelidad de is_slim (accuracy)",
                  f"{metricas['is_slim']['accuracy']:.3f}")
        st.metric("Error del color medio", f"{metricas['mae_color_0_255']:.1f} / 255")
        st.metric("RMSE de reconstrucción", f"{metricas['rmse_rgb_0_255']:.1f} / 255")
    st.divider()
    st.caption(
        "Todo lo generado se posprocesa: el alfa se binariza en 0,5, el RGB se pone "
        "en 0 donde la skin es transparente y, si se pidió *slim*, el bloque de la "
        "regla se fuerza a transparente. Así el PNG sirve como skin de verdad."
    )

generar_tab, interpolar_tab, subir_tab = st.tabs(
    ["Generar", "Interpolar", "Subir una skin"])

# ---------------------------------------------------------------------------
# Generar
# ---------------------------------------------------------------------------
with generar_tab:
    st.subheader("Generar skins nuevas")
    st.write("Se muestrea el latente de una normal y se decodifica con la condición "
             "que pidas. La semilla hace que el resultado sea repetible.")

    c1, c2, c3, c4, c5 = st.columns([1.2, 0.8, 1, 1, 1])
    brazos = c1.radio("Tipo de brazos", ["classic", "slim"], horizontal=True,
                      key="gen_brazos")
    color = c2.color_picker("Color medio", "#6d524a", key="gen_color")
    semilla = c3.number_input(
        "Semilla", 0, SEMILLA_MAX, 42, key="gen_semilla",
        help="Identifica el sorteo: la misma semilla da las mismas skins. Un número "
             "más alto o más bajo no da skins mejores ni peores, solo otras.")
    cantidad = c4.slider("Cuántas", 1, MAX_SKINS, MAX_SKINS, key="gen_cantidad")
    temperatura = c5.slider(
        "Temperatura", TEMPERATURA_MIN, TEMPERATURA_MAX, 1.0, 0.1,
        key="gen_temperatura",
        help="Escala el latente. Baja: skins más prolijas y parecidas entre sí. "
             "Alta: más variadas y raras.")

    if st.button("Generar", type="primary", key="gen_boton"):
        skins = generar_skins(modelo, brazos == "slim", utils.hex_a_rgb01(color),
                              int(semilla), int(cantidad), float(temperatura))
        st.session_state["generadas"] = (skins, brazos, color, int(semilla),
                                         float(temperatura))

    if len(st.session_state.get("generadas", ())) != 5:
        st.session_state.pop("generadas", None)  # formato de una version anterior
    if "generadas" in st.session_state:
        (skins, brazos_hechas, color_hecho, semilla_hecha,
         temperatura_hecha) = st.session_state["generadas"]
        st.caption(f"{len(skins)} skins *{brazos_hechas}* con color {color_hecho}, "
                   f"semilla {semilla_hecha} y temperatura {temperatura_hecha:.1f}.")
        titulos = [f"#{i + 1}" for i in range(len(skins))]
        grilla_de_skins(skins, titulos, "gen")
        vista_previa_3d(skins, titulos, [brazos_hechas == "slim"] * len(skins), "gen")

# ---------------------------------------------------------------------------
# Interpolar
# ---------------------------------------------------------------------------
with interpolar_tab:
    st.subheader("Interpolar entre dos skins")
    st.write("Se interpolan **el latente y la condición a la vez**: si solo se moviera "
             "el latente, el tipo de brazos y el color saltarían de golpe en el medio.")

    izq, der = st.columns(2)
    with izq:
        st.markdown("**Origen**")
        brazos0 = st.radio("Brazos", ["classic", "slim"], horizontal=True, key="int_b0")
        color0 = st.color_picker("Color", "#6d524a", key="int_c0")
        semilla0 = st.number_input("Semilla", 0, SEMILLA_MAX, 1, key="int_s0")
    with der:
        st.markdown("**Destino**")
        brazos1 = st.radio("Brazos", ["classic", "slim"], horizontal=True, index=1,
                           key="int_b1")
        color1 = st.color_picker("Color", "#3b4b7a", key="int_c1")
        semilla1 = st.number_input("Semilla", 0, SEMILLA_MAX, 2, key="int_s1")

    pasos = st.slider("Pasos", 3, 12, utils.N_PASOS_INTERPOLACION, key="int_pasos")

    if st.button("Interpolar", type="primary", key="int_boton"):
        c0 = utils.condicion_pedida(int(brazos0 == "slim"), utils.hex_a_rgb01(color0))
        c1 = utils.condicion_pedida(int(brazos1 == "slim"), utils.hex_a_rgb01(color1))
        z0 = utils.muestrear_z(1, modelo.dim_latente, int(semilla0))
        z1 = utils.muestrear_z(1, modelo.dim_latente, int(semilla1))
        secuencia = utils.interpolar(modelo, z0, c0, z1, c1, int(pasos))
        # El tipo de brazos del paso intermedio sale de su propia condicion
        # interpolada: forzar el bloque segun el origen mentiria sobre la transicion.
        imagenes = [utils.posprocesar(img, is_slim=utils.detectar_is_slim(img))
                    for img in utils.tensor_a_imagenes(secuencia)]
        st.session_state["interpoladas"] = imagenes

    if "interpoladas" in st.session_state:
        imagenes = st.session_state["interpoladas"]
        titulos = [f"{k / (len(imagenes) - 1):.2f}" for k in range(len(imagenes))]
        grilla_de_skins(imagenes, titulos, "int", columnas=min(len(imagenes), 6))
        vista_previa_3d(imagenes, titulos,
                        [utils.detectar_is_slim(img) for img in imagenes], "int")

# ---------------------------------------------------------------------------
# Subir una skin
# ---------------------------------------------------------------------------
with subir_tab:
    st.subheader("Reconstruir una skin y cambiarle la condición")
    st.write("La skin se codifica a su latente y se vuelve a decodificar con **otra** "
             "condición: así se la pasa a *slim* o se la recolorea sin perder quién es.")

    archivo = st.file_uploader("Skin de 64×64 RGBA", type=["png"], key="sub_archivo")

    if archivo is not None:
        try:
            original = utils.decodificar_png(archivo.getvalue())
        except Exception as error:  # archivo ilegible, 64x32, sin canal alfa...
            st.error(
                f"No se pudo leer la skin: {error}\n\n"
                "Tiene que ser un PNG de **64×64 con canal alfa**. Las skins viejas "
                "de 64×32 no sirven: les falta la mitad del atlas que el modelo usa."
            )
        else:
            condicion_original = utils.condicion(original)
            detectado = "slim" if condicion_original[0] > 0.5 else "classic"
            hex_original = utils.rgb01_a_hex(condicion_original[1:])

            st.success(f"Skin leída: brazos **{detectado}**, color medio "
                       f"**{hex_original}**.")
            if (original[:, :, 3] == 255).all():
                # Un PNG sin canal alfa se convierte a RGBA opaco. Es una skin
                # valida, pero el modelo nunca vio una sin zonas transparentes:
                # el atlas de una skin real siempre tiene huecos.
                st.warning(
                    "La skin es **completamente opaca**. Si el PNG venía sin canal "
                    "alfa, se rellenó con opacidad total: el modelo nunca vio skins "
                    "así —el atlas real siempre tiene zonas transparentes— y la "
                    "reconstrucción puede salir rara."
                )

            c1, c2 = st.columns(2)
            brazos_destino = c1.radio("Brazos de salida", ["classic", "slim"],
                                      index=int(detectado == "slim"), horizontal=True,
                                      key="sub_brazos")
            color_destino = c2.color_picker("Color de salida", hex_original,
                                            key="sub_color")

            x = utils.imagen_a_tensor(original).unsqueeze(0)
            destino = utils.condicion_pedida(int(brazos_destino == "slim"),
                                             utils.hex_a_rgb01(color_destino))
            with torch.no_grad():
                fiel, _ = utils.reconstruir(modelo, x)
                editada, _ = utils.reconstruir(modelo, x, condiciones=[destino])

            slim_destino = brazos_destino == "slim"
            salida = [
                (original, "original"),
                (utils.posprocesar(utils.tensor_a_imagen(fiel[0]),
                                   is_slim=detectado == "slim"), "reconstruida"),
                (utils.posprocesar(utils.tensor_a_imagen(editada[0]),
                                   is_slim=slim_destino),
                 f"con la condición nueva ({brazos_destino}, {color_destino})"),
            ]
            grilla_de_skins([i for i, _ in salida], [t for _, t in salida], "sub",
                            columnas=3)
            vista_previa_3d([i for i, _ in salida],
                            ["original", "reconstruida", "condición nueva"],
                            [detectado == "slim", detectado == "slim", slim_destino],
                            "sub")

            st.caption(
                "La reconstrucción sale borrosa: el modelo se entrenó con error "
                "cuadrático, que ante la duda entre dos píxeles plausibles devuelve "
                "el promedio de los dos. En pixel art se nota más que en fotos."
            )
