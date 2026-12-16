"""
Visor 3D de una skin: el muñeco del jugador armado con transformaciones 3D de CSS.

El modelo del jugador son seis cajas (cabeza, torso, dos brazos y dos piernas),
cada una con su capa externa apenas inflada (sombrero, campera, mangas y
pantalon). Cada cara de cada caja es un `div` cuyo fondo es la skin, recortada en
la region del atlas que le corresponde. No hace falta WebGL ni ninguna libreria:
el navegador ordena las caras en profundidad, y la pagina no baja nada de internet.

Se dibuja dentro de `st.iframe`, asi que vive en un iframe propio y
gira, camina y se arrastra sin provocar reruns de Streamlit.

La region de cada cara sale de la regla del atlas: una caja de ancho `w`, alto `h`
y profundidad `d` con origen de textura `(u, v)` ocupa

    arriba (u+d, v)       abajo (u+d+w, v)
    derecha (u, v+d)      frente (u+d, v+d)   izquierda (u+d+w, v+d)   atras (u+2d+w, v+d)

Los brazos slim son la misma regla con `w = 3`.
"""
from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

import utils

# Ampliar la skin antes de mandarla: con los pixeles ya ampliados por vecino mas
# cercano, el visor queda nitido aunque el navegador suavice al componer en 3D.
ESCALA_TEXTURA = 8


def _parte(nombre, w, h, d, uv, uv_capa, pivote, centro, inflado):
    return {"nombre": nombre, "w": w, "h": h, "d": d, "uv": uv, "uv_capa": uv_capa,
            "pivote": pivote, "centro": centro, "inflado": inflado}


def partes(is_slim: bool) -> list[dict]:
    """Las seis cajas del jugador, en texeles. y crece hacia abajo; x hacia la
    izquierda del jugador (la derecha de quien lo mira de frente)."""
    a = 3 if is_slim else 4
    return [
        _parte("cabeza", 8, 8, 8, (0, 0), (32, 0), (0, 8, 0), (0, -4, 0), 0.5),
        _parte("torso", 8, 12, 4, (16, 16), (16, 32), (0, 8, 0), (0, 6, 0), 0.25),
        _parte("brazo_der", a, 12, 4, (40, 16), (40, 32), (-(4 + a / 2), 10, 0),
               (0, 4, 0), 0.25),
        _parte("brazo_izq", a, 12, 4, (32, 48), (48, 48), (4 + a / 2, 10, 0),
               (0, 4, 0), 0.25),
        _parte("pierna_der", 4, 12, 4, (0, 16), (0, 32), (-2, 20, 0), (0, 6, 0), 0.25),
        _parte("pierna_izq", 4, 12, 4, (16, 48), (0, 48), (2, 20, 0), (0, 6, 0), 0.25),
    ]


def _fuente_base64() -> str:
    return base64.b64encode(
        (Path(__file__).resolve().parent / "fuentes" / "Monocraft.woff2").read_bytes()
    ).decode()


def html_visor(img: np.ndarray, is_slim: bool, alto: int = 460,
               titulo: str = "") -> str:
    """Documento HTML completo con el visor de la skin `img` (64x64x4, uint8)."""
    utils.validar_skin(img)
    buffer = io.BytesIO()
    Image.fromarray(utils.ampliar(img, ESCALA_TEXTURA), "RGBA").save(buffer, format="PNG")
    textura = base64.b64encode(buffer.getvalue()).decode()
    datos = json.dumps({"partes": partes(is_slim), "slim": bool(is_slim)})
    return (_PLANTILLA
            .replace("__FUENTE__", _fuente_base64())
            .replace("__TEXTURA__", textura)
            .replace("__DATOS__", datos)
            .replace("__ALTO__", str(alto))
            .replace("__TITULO__", html.escape(titulo)))


_PLANTILLA = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
@font-face { font-family: "Monocraft"; src: url(data:font/woff2;base64,__FUENTE__) format("woff2"); }
* { box-sizing: border-box; }
html, body { margin: 0; height: 100%; overflow: hidden; font-family: "Monocraft", monospace;
  -webkit-font-smoothing: none; user-select: none; }
body { height: __ALTO__px; position: relative;
  /* el cielo del mundo normal, hacia el horizonte */
  background: linear-gradient(#78A7FF 0%, #A5C4FF 62%, #C0D8FF 63%, #5D9C38 63.2%, #4C8530 72%, #593D29 72.2%, #3E2A1C 100%); }
#escena { position: absolute; inset: 0 0 52px 0; perspective: 1100px; cursor: grab; touch-action: none; }
#escena.arrastrando { cursor: grabbing; }
#raiz { position: absolute; left: 50%; top: 50%; transform-style: preserve-3d; }
.grupo, .caja { position: absolute; left: 0; top: 0; transform-style: preserve-3d; }
.cara { position: absolute; backface-visibility: hidden; -webkit-backface-visibility: hidden;
  background-image: url(data:image/png;base64,__TEXTURA__); background-repeat: no-repeat;
  image-rendering: pixelated; }
#sombra { position: absolute; left: 50%; width: 150px; height: 26px; margin-left: -75px;
  border-radius: 50%; background: rgba(0,0,0,.35); filter: blur(4px); }
#titulo { position: absolute; left: 10px; top: 8px; color: #fff; font-size: 14px;
  text-shadow: 2px 2px 0 #3F3F3F; pointer-events: none; }
#ayuda { position: absolute; right: 10px; top: 8px; color: #FFFF55; font-size: 12px;
  text-shadow: 2px 2px 0 #3F3F15; pointer-events: none; }
#barra { position: absolute; left: 0; right: 0; bottom: 0; height: 52px; display: flex;
  gap: 6px; align-items: center; justify-content: center; background: #C6C6C6;
  box-shadow: inset 0 3px 0 #fff, inset 0 -3px 0 #555; border-top: 3px solid #000; }
button { font-family: inherit; font-size: 13px; color: #E0E0E0; background: #727272;
  border: 2px solid #000; padding: 6px 12px; cursor: pointer; text-shadow: 2px 2px 0 #383838;
  box-shadow: inset 2px 2px 0 #A8A8A8, inset -2px -3px 0 #4C4C4C; }
button:hover { border-color: #fff; color: #FFFF55; }
button.activo { background: #5D9C38; box-shadow: inset 2px 2px 0 #7CBD6B, inset -2px -3px 0 #3B6B23; color: #fff; }
</style></head>
<body>
<div id="escena"><div id="sombra"></div><div id="raiz"></div></div>
<div id="titulo">__TITULO__</div>
<div id="ayuda">arrastrá para girar</div>
<div id="barra">
  <button id="b-girar" class="activo">Girar</button>
  <button id="b-caminar" class="activo">Caminar</button>
  <button id="b-capa" class="activo">Capa externa</button>
  <button id="b-frente">Frente</button>
  <button id="b-espalda">Espalda</button>
</div>
<script>
(function () {
  const DATOS = __DATOS__;
  const escena = document.getElementById("escena");
  const raiz = document.getElementById("raiz");
  const sombra = document.getElementById("sombra");

  // Tamano de un texel en pixeles: el jugador mide 32 texeles de alto.
  const S = Math.max(5, Math.floor((escena.clientHeight - 40) / 34));
  sombra.style.top = (escena.clientHeight / 2 + 16 * S - 8) + "px";

  // Sombreado fijo por cara, como hace el juego con las caras de los bloques.
  const LUZ = { frente: 0.95, atras: 0.8, der: 0.72, izq: 0.72, arriba: 1.0, abajo: 0.55 };

  function cara(nombre, ancho, alto, u, v, transform) {
    const el = document.createElement("div");
    el.className = "cara";
    el.style.width = ancho * S + "px";
    el.style.height = alto * S + "px";
    el.style.left = (-ancho * S / 2) + "px";
    el.style.top = (-alto * S / 2) + "px";
    el.style.backgroundSize = (64 * S) + "px " + (64 * S) + "px";
    el.style.backgroundPosition = (-u * S) + "px " + (-v * S) + "px";
    el.style.transform = transform;
    el.style.filter = "brightness(" + LUZ[nombre] + ")";
    return el;
  }

  // Una caja de w x h x d texeles, centrada en el origen de su div.
  function caja(w, h, d, u, v) {
    const c = document.createElement("div");
    c.className = "caja";
    const z = (n) => (n * S / 2) + "px";
    c.append(
      cara("frente", w, h, u + d, v + d, "translateZ(" + z(d) + ")"),
      cara("atras", w, h, u + 2 * d + w, v + d, "rotateY(180deg) translateZ(" + z(d) + ")"),
      cara("der", d, h, u, v + d, "rotateY(-90deg) translateZ(" + z(w) + ")"),
      cara("izq", d, h, u + d + w, v + d, "rotateY(90deg) translateZ(" + z(w) + ")"),
      cara("arriba", w, d, u + d, v, "rotateX(90deg) translateZ(" + z(h) + ")"),
      cara("abajo", w, d, u + d + w, v, "rotateX(-90deg) translateZ(" + z(h) + ")")
    );
    return c;
  }

  const grupos = {};
  const capas = [];
  for (const p of DATOS.partes) {
    const g = document.createElement("div");
    g.className = "grupo";
    // El modelo se centra en su mitad: 16 texeles desde la coronilla.
    g.dataset.base = "translate3d(" + (p.pivote[0] * S) + "px," + ((p.pivote[1] - 16) * S) + "px," + (p.pivote[2] * S) + "px)";
    const centro = "translate3d(" + (p.centro[0] * S) + "px," + (p.centro[1] * S) + "px," + (p.centro[2] * S) + "px)";

    const base = caja(p.w, p.h, p.d, p.uv[0], p.uv[1]);
    base.style.transform = centro;

    const e = 2 * p.inflado;
    const capa = caja(p.w, p.h, p.d, p.uv_capa[0], p.uv_capa[1]);
    capa.style.transform = centro + " scale3d(" + ((p.w + e) / p.w) + "," + ((p.h + e) / p.h) + "," + ((p.d + e) / p.d) + ")";
    capas.push(capa);

    g.append(base, capa);
    raiz.append(g);
    grupos[p.nombre] = g;
  }

  // ---- Estado de la camara y animacion ----------------------------------
  let rotY = -28, rotX = -12, girar = true, caminar = true, t = 0;
  let arrastre = null, ultimo = performance.now();

  function pose() {
    const a = caminar ? Math.sin(t * 4.2) * 32 : 0;
    const angulo = { brazo_der: a, brazo_izq: -a, pierna_der: -a, pierna_izq: a,
                     cabeza: caminar ? Math.sin(t * 2.1) * 6 : 0, torso: 0 };
    for (const nombre in grupos) {
      const eje = nombre === "cabeza" ? "rotateY(" : "rotateX(";
      grupos[nombre].style.transform = grupos[nombre].dataset.base + " " + eje + angulo[nombre] + "deg)";
    }
    raiz.style.transform = "rotateX(" + rotX + "deg) rotateY(" + rotY + "deg)";
  }

  function cuadro(ahora) {
    const dt = Math.min(0.05, (ahora - ultimo) / 1000);
    ultimo = ahora;
    if (caminar) t += dt;
    if (girar && !arrastre) rotY += dt * 28;
    pose();
    requestAnimationFrame(cuadro);
  }

  escena.addEventListener("pointerdown", (ev) => {
    arrastre = { x: ev.clientX, y: ev.clientY };
    escena.classList.add("arrastrando");
    escena.setPointerCapture(ev.pointerId);
  });
  escena.addEventListener("pointermove", (ev) => {
    if (!arrastre) return;
    rotY += (ev.clientX - arrastre.x) * 0.6;
    rotX = Math.max(-70, Math.min(70, rotX - (ev.clientY - arrastre.y) * 0.4));
    arrastre = { x: ev.clientX, y: ev.clientY };
  });
  const soltar = () => { arrastre = null; escena.classList.remove("arrastrando"); };
  escena.addEventListener("pointerup", soltar);
  escena.addEventListener("pointercancel", soltar);

  function alternar(id, fn) {
    const b = document.getElementById(id);
    b.addEventListener("click", () => b.classList.toggle("activo", fn()));
  }
  alternar("b-girar", () => (girar = !girar));
  alternar("b-caminar", () => (caminar = !caminar));
  let conCapa = true;
  alternar("b-capa", () => {
    conCapa = !conCapa;
    capas.forEach((c) => (c.style.display = conCapa ? "" : "none"));
    return conCapa;
  });
  const detenerGiro = () => { girar = false; document.getElementById("b-girar").classList.remove("activo"); };
  document.getElementById("b-frente").addEventListener("click", () => { detenerGiro(); rotY = 0; rotX = -8; });
  document.getElementById("b-espalda").addEventListener("click", () => { detenerGiro(); rotY = 180; rotX = -8; });

  // Parametro de prueba: ?quieto deja la pose fija para comparar capturas.
  if (location.hash === "#quieto") { girar = false; caminar = false; }
  pose();
  requestAnimationFrame(cuadro);
})();
</script>
</body></html>
"""
