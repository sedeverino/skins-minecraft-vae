"""
Tema visual de la app: tipografia pixelada y la paleta de colores del juego.

Todo se inyecta como CSS desde aca, sin depender de `.streamlit/config.toml`:
Streamlit Community Cloud solo garantiza leer ese archivo en la raiz del repo, y
`prod/` tiene que ser autocontenido. La tipografia viaja embebida en base64, asi
que la app sigue sin descargar nada de internet.

- **Tipografia:** Monocraft (SIL Open Font License 1.1, ver `fuentes/OFL.txt`),
  recortada al alfabeto latino con `fontTools.subset` para que pese unos KB.
- **Paleta:** los 16 colores de texto del juego, el gris de los paneles del
  inventario, el gris de los botones y el verde del pasto.
- **Fondo:** una baldosa de tierra de 16x16 generada aca con una semilla fija.
  Es procedural: no se copia ninguna textura del juego.
"""
from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image

CARPETA_FUENTES = Path(__file__).resolve().parent / "fuentes"

# Los colores de texto del juego (codigos de formato 0-f) y los de su interfaz.
NEGRO = "#000000"
GRIS_OSCURO = "#555555"
GRIS = "#AAAAAA"
BLANCO = "#FFFFFF"
AMARILLO = "#FFFF55"
DORADO = "#FFAA00"
VERDE = "#55FF55"
VERDE_OSCURO = "#00AA00"
AGUA = "#55FFFF"
ROJO = "#FF5555"
SOMBRA_TEXTO = "#3F3F3F"   # la sombra que el juego dibuja bajo el texto blanco
PANEL = "#C6C6C6"          # fondo de los paneles del inventario
RANURA = "#8B8B8B"         # fondo de una ranura del inventario
RANURA_SOMBRA = "#373737"
BOTON = "#727272"
BOTON_LUZ = "#A8A8A8"
BOTON_SOMBRA = "#4C4C4C"
PASTO = "#5D9C38"
PASTO_LUZ = "#7CBD6B"
PASTO_SOMBRA = "#3B6B23"
TIERRA = ("#593D29", "#6C4D36", "#866043", "#79553A", "#4A3222")


def _fuente_base64(nombre: str) -> str:
    return base64.b64encode((CARPETA_FUENTES / nombre).read_bytes()).decode()


def _baldosa_tierra(oscurecer: float = 0.32, semilla: int = 7) -> str:
    """Baldosa de tierra 16x16 en PNG base64, oscurecida como el fondo de un menu."""
    rng = np.random.default_rng(semilla)
    paleta = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in TIERRA])
    indices = rng.choice(len(paleta), size=(16, 16), p=[.18, .3, .17, .25, .1])
    pixeles = (paleta[indices] * oscurecer).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixeles, "RGB").save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def css() -> str:
    """La hoja de estilos completa, lista para `st.html`."""
    regular = _fuente_base64("Monocraft.woff2")
    negrita = _fuente_base64("Monocraft-Bold.woff2")
    tierra = _baldosa_tierra()
    return f"""
<style>
@font-face {{
  font-family: "Monocraft"; font-weight: 400; font-display: block;
  src: url(data:font/woff2;base64,{regular}) format("woff2");
}}
@font-face {{
  font-family: "Monocraft"; font-weight: 700; font-display: block;
  src: url(data:font/woff2;base64,{negrita}) format("woff2");
}}

:root {{
  --mc-fuente: "Monocraft", "Courier New", monospace;
  --mc-texto: {BLANCO};
  --mc-sombra: {SOMBRA_TEXTO};
}}

/* ---- Tipografia en toda la app ------------------------------------------- */
html, body, .stApp, .stApp p, .stApp li, .stApp label, .stApp span, .stApp div,
.stApp input, .stApp button, .stApp textarea, .stApp code, .stApp h1, .stApp h2,
.stApp h3, .stApp h4 {{
  font-family: var(--mc-fuente) !important;
  -webkit-font-smoothing: none; font-smooth: never;
}}
/* Los iconos de Streamlit son una fuente de simbolos: no pisarla. */
.stApp [data-testid="stIconMaterial"], .stApp span[class*="material"] {{
  font-family: "Material Symbols Rounded" !important;
}}

/* ---- Fondo: tierra oscurecida, como el menu de opciones ------------------- */
.stApp, [data-testid="stAppViewContainer"] {{
  background-color: #1E140D;
  background-image: url(data:image/png;base64,{tierra});
  background-size: 96px 96px;
  image-rendering: pixelated;
  color: var(--mc-texto);
}}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stMain"] p, [data-testid="stMain"] li, [data-testid="stMain"] label,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] {{
  color: var(--mc-texto);
  text-shadow: 2px 2px 0 var(--mc-sombra);
}}
[data-testid="stMain"] h1 {{
  color: {BLANCO}; font-size: 2.6rem; letter-spacing: 1px;
  text-shadow: 4px 4px 0 var(--mc-sombra);
}}
[data-testid="stMain"] h2, [data-testid="stMain"] h3 {{
  color: {AMARILLO}; text-shadow: 3px 3px 0 #3F3F15;
}}
[data-testid="stMain"] strong {{ color: {AMARILLO}; }}
[data-testid="stMain"] em {{ color: {AGUA}; font-style: normal; }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p,
[data-testid="stImageCaption"] {{
  color: {GRIS} !important; text-shadow: 2px 2px 0 #2A2A2A;
}}
[data-testid="stMain"] a {{ color: {AGUA}; }}
hr {{ border-color: {GRIS_OSCURO} !important; }}

/* ---- Cabecera: titulo y frase amarilla en diagonal ----------------------- */
.mc-cabecera {{ position: relative; text-align: center; padding: 1.2rem 0 0.4rem; }}
.mc-cabecera .mc-titulo {{
  display: inline-block; position: relative; font-size: clamp(1.8rem, 4.2vw, 3.4rem); font-weight: 700;
  color: {BLANCO}; letter-spacing: 2px; line-height: 1.1;
  text-shadow: 4px 4px 0 var(--mc-sombra), 0 0 0 #000;
  -webkit-text-stroke: 1px #2A2A2A;
}}
.mc-cabecera .mc-subtitulo {{
  color: {GRIS}; margin-top: 1.1rem; font-size: .9rem; text-shadow: 2px 2px 0 #2A2A2A;
}}
.mc-splash {{
  position: absolute; left: 100%; top: 25%; margin-left: -0.3rem; white-space: nowrap; color: {AMARILLO}; font-weight: 700;
  font-size: 1.05rem; text-shadow: 2px 2px 0 #3F3F15; transform: rotate(-18deg);
  animation: mc-latido .5s ease-in-out infinite alternate; pointer-events: none;
}}
@keyframes mc-latido {{
  from {{ transform: rotate(-18deg) scale(1); }}
  to   {{ transform: rotate(-18deg) scale(1.08); }}
}}
@media (max-width: 1100px) {{ .mc-splash {{ display: none; }} }}

/* ---- Botones de piedra y boton principal de pasto ------------------------ */
.stApp button[data-testid^="stBaseButton"] {{
  border-radius: 0 !important;
  border: 2px solid {NEGRO} !important;
  background: {BOTON} !important;
  color: #E0E0E0 !important;
  box-shadow: inset 2px 2px 0 {BOTON_LUZ}, inset -2px -3px 0 {BOTON_SOMBRA} !important;
  text-shadow: 2px 2px 0 #383838;
  transition: none;
}}
.stApp button[data-testid^="stBaseButton"] p {{ color: inherit !important; }}
.stApp button[data-testid^="stBaseButton"]:hover {{
  border-color: {BLANCO} !important; color: {AMARILLO} !important;
}}
.stApp button[data-testid="stBaseButton-primary"] {{
  background: {PASTO} !important;
  box-shadow: inset 2px 2px 0 {PASTO_LUZ}, inset -2px -3px 0 {PASTO_SOMBRA} !important;
  color: {BLANCO} !important; font-weight: 700;
}}
.stApp button[data-testid^="stBaseButton"]:active {{
  box-shadow: inset -2px -2px 0 {BOTON_LUZ}, inset 2px 3px 0 {BOTON_SOMBRA} !important;
}}

/* ---- Pestanas como botones del juego ------------------------------------- */
[role="tablist"] {{ gap: 6px; border-bottom: none !important; }}
[data-testid="stTab"] {{
  background: {BOTON}; border: 2px solid {NEGRO};
  box-shadow: inset 2px 2px 0 {BOTON_LUZ}, inset -2px -3px 0 {BOTON_SOMBRA};
  padding: .45rem 1.1rem !important; border-radius: 0 !important;
}}
[data-testid="stTab"] p {{ color: #E0E0E0 !important; text-shadow: 2px 2px 0 #383838; }}
[data-testid="stTab"]:hover {{ border-color: {BLANCO}; }}
[data-testid="stTab"][data-selected="true"] {{
  background: {PANEL};
  box-shadow: inset 2px 2px 0 {BLANCO}, inset -2px -3px 0 {GRIS_OSCURO};
}}
[data-testid="stTab"][data-selected="true"] p {{
  color: {SOMBRA_TEXTO} !important; text-shadow: none; font-weight: 700;
}}
/* el subrayado animado de la pestana activa sobra con el boton hundido */
[data-testid="stTab"] > div:not([data-testid]) {{ display: none; }}

/* ---- Campos de texto y selectores: caja negra con borde gris ------------- */
.stApp [data-baseweb="input"], .stApp [data-baseweb="select"] > div,
.stApp [data-testid="stNumberInputContainer"] {{
  background: {NEGRO} !important; border: 2px solid #A0A0A0 !important;
  border-radius: 0 !important;
}}
.stApp [data-baseweb="input"] input {{ color: {BLANCO} !important; background: {NEGRO}; }}
.stApp [data-testid="stNumberInputContainer"] button {{
  background: {BOTON} !important; color: {BLANCO} !important; border-radius: 0 !important;
}}

/* ---- Slider: palanca cuadrada como la del menu de opciones --------------- */
.stApp [data-testid="stSlider"] [role="slider"] {{
  border-radius: 0 !important; width: 14px; height: 22px;
  background: {PANEL} !important; border: 2px solid {NEGRO};
  box-shadow: inset 2px 2px 0 {BLANCO}, inset -2px -2px 0 {GRIS_OSCURO} !important;
}}
.stApp [data-testid="stSliderThumbValue"] {{
  color: {AMARILLO} !important; text-shadow: 2px 2px 0 #3F3F15;
}}
.stApp [data-testid="stSliderTickBarMin"], .stApp [data-testid="stSliderTickBarMax"] {{
  color: {GRIS} !important;
}}

/* ---- Radio y segmentos ---------------------------------------------------- */
.stApp [data-testid="stButtonGroup"] button {{ border-radius: 0 !important; }}
.stApp [data-testid="stButtonGroup"] button[data-selected="true"] {{
  background: {PASTO} !important; border-color: {NEGRO} !important;
}}
.stApp [data-testid="stButtonGroup"] button[data-selected="true"] p {{ color: {BLANCO} !important; }}

/* ---- Selector de color: muestra cuadrada con marco ----------------------- */
.stApp [data-testid="stColorPickerBlock"] {{
  border-radius: 0 !important; border: 2px solid {NEGRO};
  box-shadow: inset 2px 2px 0 rgba(255,255,255,.45), inset -2px -2px 0 rgba(0,0,0,.45);
}}

/* ---- Skins: cada una en una ranura del inventario ------------------------ */
[data-testid="stMain"] [data-testid="stImage"] img,
[data-testid="stMain"] [data-testid="stImageContainer"] img {{
  image-rendering: pixelated;
  background: {RANURA};
  border-style: solid; border-width: 4px;
  border-color: {RANURA_SOMBRA} {BLANCO} {BLANCO} {RANURA_SOMBRA};
  border-radius: 0 !important;
  padding: 6px;
}}

/* ---- Subida de archivos --------------------------------------------------- */
.stApp [data-testid="stFileUploaderDropzone"] {{
  background: rgba(0,0,0,.55); border: 2px dashed #A0A0A0; border-radius: 0;
}}

/* ---- Avisos con los colores de texto del juego --------------------------- */
.stApp [data-testid="stAlert"] > div {{
  border-radius: 0 !important; background: rgba(0,0,0,.6) !important;
  border: 2px solid {GRIS_OSCURO};
}}
.stApp [data-testid="stAlertContentSuccess"] p {{ color: {VERDE} !important; }}
.stApp [data-testid="stAlertContentWarning"] p {{ color: {DORADO} !important; }}
.stApp [data-testid="stAlertContentError"] p {{ color: {ROJO} !important; }}
.stApp [data-testid="stAlertContentInfo"] p {{ color: {AGUA} !important; }}

/* ---- Barra lateral: panel gris del inventario, texto oscuro -------------- */
[data-testid="stSidebar"] {{
  background: {PANEL} !important;
  border-right: 4px solid {NEGRO};
  box-shadow: inset 4px 4px 0 {BLANCO}, inset -4px -4px 0 {GRIS_OSCURO};
}}
[data-testid="stSidebar"] *, [data-testid="stSidebar"] p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
  color: {SOMBRA_TEXTO} !important; text-shadow: none !important;
}}
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {{
  color: {SOMBRA_TEXTO} !important;
}}
[data-testid="stSidebar"] strong {{ color: {NEGRO} !important; }}
[data-testid="stSidebar"] [data-testid="stMetric"] {{
  background: {RANURA}; padding: .5rem .7rem; margin-bottom: .5rem;
  border-style: solid; border-width: 3px;
  border-color: {RANURA_SOMBRA} {BLANCO} {BLANCO} {RANURA_SOMBRA};
}}
[data-testid="stSidebar"] [data-testid="stMetricValue"] {{ font-size: 1.5rem; }}
[data-testid="stSidebar"] [data-testid="stMetricValue"],
[data-testid="stSidebar"] [data-testid="stMetricValue"] * {{
  color: {BLANCO} !important; text-shadow: 2px 2px 0 {SOMBRA_TEXTO} !important;
}}
[data-testid="stSidebar"] [data-testid="stMetricLabel"] p {{
  color: #1E1E1E !important;
}}

/* ---- Marco del visor 3D --------------------------------------------------- */
[data-testid="stMain"] iframe {{
  border: 4px solid {NEGRO} !important;
  box-shadow: inset 0 0 0 2px {GRIS_OSCURO};
}}
</style>
"""


def cabecera(titulo: str, subtitulo: str, splash: str) -> str:
    """Titulo grande con la frase amarilla que late en diagonal."""
    return (
        '<div class="mc-cabecera">'
        f'<div class="mc-titulo">{titulo}<div class="mc-splash">{splash}</div></div>'
        f'<div class="mc-subtitulo">{subtitulo}</div>'
        "</div>"
    )
