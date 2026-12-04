"""
Imprime a PDF la documentacion del proyecto.

    python docs/generar_pdf.py                              el documento general
    python docs/generar_pdf.py pasos/01_download_...html    el resumen de un paso
    python docs/generar_pdf.py corridas/01_download_...html la evidencia de una corrida
    python docs/generar_pdf.py 01                           atajo: el resumen del paso 01
    python docs/generar_pdf.py todo                         todos los resumen y el general

Hay tres tipos de documento, y el tipo sale de la carpeta:

  pasos/      RESUMEN. Fragmento de HTML escrito a mano (solo el cuerpo: sin <html>,
              <head> ni <body>). Explica que hace el paso y por que. Techo: 7 paginas.
  corridas/   EVIDENCIA. Documento completo que escupe `jupyter nbconvert --to html`
              desde el notebook ya ejecutado. No se redacta ni se edita.
  general/    NARRATIVA. Fragmentos que hilvanan el documento general. Lo unico que se
              redacta de ese documento: el resto se ensambla con los resumen de pasos/.

El documento general (docGeneral_skinsMinecraftCvae) se ENSAMBLA: este script
concatena general/00_*.html, y despues, por cada paso, su narrativa general/NN_*.html
seguida de su resumen pasos/NN_*.html. Asi queda vivo por construccion: documentar un
paso lo actualiza. Su .html es generado -- no editarlo a mano, se sobrescribe.

No hace falta instalar nada: imprime con el Chrome o el Edge que ya esta en la maquina,
en modo headless. Se eligio esa via en lugar de pandoc, wkhtmltopdf o LaTeX para que
cualquier integrante del grupo pueda regenerar un PDF sin instalar un toolchain, y
porque el limite de paginas se controla con CSS.

En Colab no corre: no hay Chrome headless. Los PDFs se generan siempre en local.
"""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

DOCS = Path(__file__).resolve().parent
RAIZ = DOCS.parent
ESTILO = DOCS / "estilo.css"
GENERAL = DOCS / "docGeneral_skinsMinecraftCvae.html"

PROYECTO = "Generador de skins de Minecraft"
SUBTITULO = "TP Integrador \u2014 Redes Neuronales Profundas \u2014 UTN FRM"

# Rutas habituales en Windows, Linux y macOS. El primero que exista es el que se usa.
NAVEGADORES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
]

# Estilo minimo que se le inyecta a la evidencia, que ya trae el CSS de nbconvert.
ESTILO_EVIDENCIA = """
@page { size: A4; margin: 15mm 14mm; }
body { font-size: 9pt !important; }
img, svg { max-width: 100% !important; height: auto !important; }
pre, .jp-OutputArea-output { white-space: pre-wrap !important; word-break: break-word; }
"""


def buscar_navegador() -> str:
    for ruta in NAVEGADORES:
        if Path(ruta).exists():
            return ruta
    raise SystemExit(
        "No se encontro Chrome ni Edge. Instala uno de los dos, o agrega su ruta "
        "a la lista NAVEGADORES de este script.")


def absolutizar(html: str, base: Path) -> str:
    """Reescribe las rutas relativas del fragmento a file:// absolutas.

    Hace falta porque el HTML armado se imprime desde una carpeta temporal, y porque
    el documento general junta fragmentos de dos carpetas distintas: una ruta como
    ../../data/results/x.png solo significa algo relativa a SU fragmento.
    """
    def resolver(ruta: str) -> str:
        if re.match(r"^(https?:|file:|data:|mailto:|#|/)", ruta):
            return ruta
        return (base / ruta).resolve().as_uri()

    html = re.sub(r'(<[^>]+\s(?:src|href)\s*=\s*")([^"]+)(")',
                  lambda m: m.group(1) + resolver(m.group(2)) + m.group(3), html)
    html = re.sub(r'(url\(\s*["\']?)([^"\')]+)(["\']?\s*\))',
                  lambda m: m.group(1) + resolver(m.group(2)) + m.group(3), html)
    return html


def etiqueta_de_paso(nombre: str) -> str:
    """'03_train' -> 'Paso 3'. Sin prefijo numerico devuelve cadena vacia.

    Los numeros 00 y 99 no son pasos: son los huecos de intro y cierre de
    docs/general/, y una cinta que dijera "Paso 0" seria mentira.
    """
    m = re.match(r"^(\d+)_", nombre)
    if not m or m.group(1) in ("00", "99"):
        return ""
    return "Paso %d" % int(m.group(1))


def envolver(cuerpo: str, clase: str, cinta: str) -> str:
    """Pone el esqueleto y el CSS compartido alrededor de uno o mas fragmentos."""
    return (
        "<!doctype html>\n"
        '<html lang="es">\n<head>\n<meta charset="utf-8">\n'
        '<link rel="stylesheet" href="%s">\n</head>\n'
        '<body class="%s">\n'
        '<p class="cinta">%s</p>\n%s\n</body>\n</html>\n'
        % (ESTILO.as_uri(), clase, cinta, cuerpo))


def imprimir(html: str, destino: Path) -> None:
    navegador = buscar_navegador()
    with tempfile.TemporaryDirectory() as tmp:
        fuente = Path(tmp) / "documento.html"
        fuente.write_text(html, encoding="utf-8")
        destino.parent.mkdir(parents=True, exist_ok=True)
        if destino.exists():
            destino.unlink()
        cmd = [
            navegador,
            "--headless",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            "--virtual-time-budget=5000",
            # Perfil propio y descartable. Sin esto, si el navegador ya esta abierto
            # --el caso normal mientras se escribe la documentacion-- el proceso
            # headless espera para siempre el lock del perfil por defecto y no
            # imprime nada.
            "--user-data-dir=%s" % (Path(tmp) / "perfil"),
            "--print-to-pdf=%s" % destino,
            fuente.as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    if not destino.exists():
        print(res.stdout)
        print(res.stderr, file=sys.stderr)
        raise SystemExit("El navegador no genero el PDF.")
    print("    %-52s %5d KB" % (destino.relative_to(RAIZ).as_posix(),
                                destino.stat().st_size // 1024))


def fragmentos_del_general() -> list[tuple[Path, str]]:
    """Intro, y por cada paso su narrativa seguida de su resumen. Omite los '_*'."""
    partes: list[tuple[Path, str]] = []
    intro = sorted((DOCS / "general").glob("00_*.html"))
    for f in intro:
        if not f.name.startswith("_"):
            partes.append((f, "intro"))
    numeros = set()
    for carpeta in ("general", "pasos"):
        for f in (DOCS / carpeta).glob("*.html"):
            m = re.match(r"^(\d+)_", f.name)
            if m and not f.name.startswith("_") and m.group(1) not in ("00", "99"):
                numeros.add(m.group(1))
    for n in sorted(numeros):
        for carpeta in ("general", "pasos"):
            for f in sorted((DOCS / carpeta).glob("%s_*.html" % n)):
                if not f.name.startswith("_"):
                    partes.append((f, carpeta))
    for f in sorted((DOCS / "general").glob("99_*.html")):
        if not f.name.startswith("_"):
            partes.append((f, "cierre"))
    return partes


def generar_general() -> None:
    partes = fragmentos_del_general()
    if not partes:
        raise SystemExit("No hay fragmentos en docs/general/ ni en docs/pasos/.")
    print("  ensamblando %d fragmento(s):" % len(partes))
    trozos = []
    for i, (f, origen) in enumerate(partes):
        print("    %s/%s" % (f.parent.name, f.name))
        cuerpo = absolutizar(f.read_text(encoding="utf-8"), f.parent)
        clase = "parte" + (" primera" if i == 0 else "")
        if origen == "pasos":
            clase += " doc-paso"
        trozos.append('<section class="%s">\n%s\n</section>' % (clase, cuerpo))
    html = envolver("\n".join(trozos), "doc-general", "%s &middot; %s" % (PROYECTO, SUBTITULO))
    GENERAL.write_text(html, encoding="utf-8")
    imprimir(html, GENERAL.with_suffix(".pdf"))


def generar_fragmento(fuente: Path) -> None:
    cuerpo = absolutizar(fuente.read_text(encoding="utf-8"), fuente.parent)
    etiqueta = etiqueta_de_paso(fuente.stem)
    cinta = PROYECTO + (" &middot; " + etiqueta if etiqueta else "") + " &middot; " + SUBTITULO
    clase = "doc-paso" if fuente.parent.name == "pasos" else "doc-general"
    imprimir(envolver(cuerpo, clase, cinta), fuente.with_suffix(".pdf"))


def generar_evidencia(fuente: Path) -> None:
    html = fuente.read_text(encoding="utf-8")
    estilo = "<style>%s</style>" % ESTILO_EVIDENCIA
    html = (html.replace("</head>", estilo + "\n</head>", 1)
            if "</head>" in html else estilo + html)
    imprimir(html, fuente.with_suffix(".pdf"))


def resolver_argumento(arg: str) -> Path:
    """Acepta una ruta (relativa a docs/ o a la raiz) o un numero de paso."""
    if re.fullmatch(r"\d+", arg):
        candidatos = sorted((DOCS / "pasos").glob("%s_*.html" % arg.zfill(2)))
        candidatos = [c for c in candidatos if not c.name.startswith("_")]
        if not candidatos:
            raise SystemExit("No hay resumen para el paso %s en docs/pasos/." % arg)
        return candidatos[0]
    for base in (DOCS, RAIZ, Path.cwd()):
        ruta = (base / arg)
        if ruta.exists():
            return ruta.resolve()
    raise SystemExit("No existe %s" % arg)


def main() -> None:
    args = sys.argv[1:]
    if not ESTILO.exists():
        raise SystemExit("Falta %s" % ESTILO)

    if not args:
        print("Documento general")
        generar_general()
        return

    if args[0] == "todo":
        for f in sorted((DOCS / "pasos").glob("*.html")):
            if not f.name.startswith("_"):
                print("Resumen: %s" % f.name)
                generar_fragmento(f)
        print("Documento general")
        generar_general()
        return

    fuente = resolver_argumento(args[0])
    if fuente.suffix != ".html":
        raise SystemExit("Se esperaba un .html, no %s" % fuente.name)
    carpeta = fuente.parent.name
    if carpeta == "corridas":
        print("Evidencia: %s" % fuente.name)
        generar_evidencia(fuente)
    elif carpeta in ("pasos", "general"):
        print("%s: %s" % ("Resumen" if carpeta == "pasos" else "Narrativa", fuente.name))
        generar_fragmento(fuente)
    else:
        raise SystemExit(
            "No se de que tipo es %s: tiene que estar en docs/pasos/, docs/corridas/ "
            "o docs/general/." % fuente.name)


if __name__ == "__main__":
    main()
