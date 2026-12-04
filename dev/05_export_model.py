# %%
"""
Paso 5 - Exportacion del modelo a prod/.

Convierte el checkpoint de entrenamiento en el unico puente entre `dev/` y
`prod/`: un archivo que la app carga con `weights_only=True`, sin bajar ninguna
guarda y sin descargar nada de internet al arrancar.

Contrato
--------
Lee    : data/checkpoints/<corrida>/mejor.pt   el modelo entrenado (paso 3)
         data/results/metrics.json             las metricas finales (paso 4)
Escribe: prod/modelo.pth                       el modelo exportado

No pisa destinos: si `prod/modelo.pth` ya existe, aborta. Se reexporta a proposito
con `FORZAR=1`, y solo justo antes de desplegar (AGENTS.md, seccion 5).

Parametros (variables de entorno, con default en `config.py`)
-------------------------------------------------------------
CORRIDA        carpeta del checkpoint a exportar         (default finetune)
DIR_RESULTS    de donde salen las metricas               (default data/results)
FORZAR         1 para sobrescribir prod/modelo.pth       (default 0)
"""

# %% [markdown]
# ## Arranque

# %%
import os
import sys
from pathlib import Path

URL_REPO = "https://github.com/sedeverino/skins-minecraft-vae"
EN_COLAB = "google.colab" in sys.modules
EN_KAGGLE = Path("/kaggle/working").exists()

if not Path("config.py").exists():
    if EN_COLAB or EN_KAGGLE:
        base = Path("/kaggle/working") if EN_KAGGLE else Path.cwd()
        os.chdir(base)
        if not (base / "repo").exists():
            os.system(f"git clone -q {URL_REPO} repo")
        os.chdir(base / "repo" / "dev")
        os.system("pip install -q pillow pyarrow huggingface_hub scikit-learn")
        if EN_KAGGLE:
            os.environ.setdefault("DIR_DATA", "/kaggle/temp/data")
    elif Path("../dev/config.py").exists():
        os.chdir("../dev")

print("Directorio de trabajo:", Path.cwd())

# %% [markdown]
# ## Entorno de la corrida

# %%
import json

import numpy as np
import torch

import config
import model_utils as mu
import skin_utils as su

info_entorno = config.imprimir_entorno()

# %% [markdown]
# ## Parametros

# %%
CORRIDA = config.env_str("CORRIDA", "finetune")
DIR_RESULTS = Path(config.env_str("DIR_RESULTS", str(config.DIR_RESULTS)))
FORZAR = config.env_bool("FORZAR", False)

DIR_CORRIDA = Path(config.env_str("DIR_CHECKPOINTS", str(config.DIR_CHECKPOINTS))) / CORRIDA
RUTA_SALIDA = config.RUTA_MODELO_EXPORTADO
LIMITE_MB = 100  # tope de GitHub para un archivo


def rel(ruta: Path) -> str:
    """La ruta relativa a la raiz del repo, o absoluta si cae afuera."""
    try:
        return Path(ruta).resolve().relative_to(config.RAIZ).as_posix()
    except ValueError:
        return str(ruta)


print(f"  Corrida a exportar : {CORRIDA}  ({rel(DIR_CORRIDA)})")
print(f"  Metricas           : {rel(DIR_RESULTS / 'metrics.json')}")
print(f"  Salida             : {rel(RUTA_SALIDA)}")
print(f"  Sobrescribir       : {FORZAR}")

# %% [markdown]
# ## El modelo exportado se reexporta a proposito, no en cada corrida
#
# Si dos personas exportan a la vez sobre `main`, el conflicto de un binario es feo
# de resolver. Por eso el paso aborta si el archivo existe y hay que pedir
# `FORZAR=1` explicitamente.

# %%
if RUTA_SALIDA.exists() and not FORZAR:
    raise SystemExit(
        f"ERROR: {rel(RUTA_SALIDA)} ya existe.\n"
        f"       Reexportar es deliberado: corre con FORZAR=1 si es lo que queres."
    )
if not (DIR_CORRIDA / "mejor.pt").exists():
    raise SystemExit(f"ERROR: falta {rel(DIR_CORRIDA / 'mejor.pt')}. Corre el paso 3.")
if not (DIR_RESULTS / "metrics.json").exists():
    raise SystemExit(f"ERROR: falta {rel(DIR_RESULTS / 'metrics.json')}. Corre el paso 4.")

# %% [markdown]
# ## Armado del archivo
#
# Solo tipos simples: tensores, numeros, strings, listas y diccionarios. Un objeto
# pickleado obligaria a la app a cargar con `weights_only=False`, que es ejecutar
# codigo arbitrario desde un archivo binario.
#
# Adentro van tambien **los parametros de preprocesamiento** --el bloque de la regla
# de `is_slim` y los umbrales de alfa-- y las **versiones de torch**: la app tiene
# que posprocesar con exactamente los mismos numeros con los que se entreno, y
# `prod/requirements.txt` tiene que pinear la version que guardo el modelo, no la
# del entorno local.

# %%
checkpoint = mu.cargar_checkpoint(DIR_CORRIDA / "mejor.pt", "cpu")
modelo = mu.modelo_del_checkpoint(checkpoint, "cpu")
metricas_paso4 = json.loads((DIR_RESULTS / "metrics.json").read_text(encoding="utf-8"))

resumen_metricas = {
    "perdida_prueba_beta1": metricas_paso4["reconstruccion"]["perdida_beta1"],
    "rmse_rgb_0_255": metricas_paso4["reconstruccion"]["rmse_rgb_0_255"],
    "mae_alfa_0_255": metricas_paso4["reconstruccion"]["mae_alfa_0_255"],
    "unidades_activas": metricas_paso4["latente"]["unidades_activas"],
    "is_slim": metricas_paso4["fidelidad_is_slim"]["crudo"],
    "mae_color_0_255": metricas_paso4["fidelidad_color"]["mae_0_255_crudo"],
}

exportado = mu.diccionario_exportacion(
    modelo,
    metricas=resumen_metricas,
    extra={
        "corrida": CORRIDA,
        "experimento": str(checkpoint["experimento"]),
        "epoch": int(checkpoint["epoch"]),
        "perdida_val_beta1": float(checkpoint["perdida_val_beta1"]),
        "beta_entrenamiento": float(checkpoint["beta"]),
        # str() obligatorio: los checkpoints anteriores al 4-dic-2026 guardaron
        # torch.__version__ como TorchVersion, y copiarlo tal cual acá haría que
        # modelo.pth NO cargue con weights_only=True en la app.
        "torch_entrenamiento": str(checkpoint["torch"]),
        "torchvision_entrenamiento": str(checkpoint["torchvision"]),
        "fecha_entrenamiento": str(checkpoint["fecha"]),
        "dataset": config.REPO_DATASET,
        "revision": config.REVISION,
    },
)

RUTA_SALIDA.parent.mkdir(parents=True, exist_ok=True)
torch.save(exportado, RUTA_SALIDA)
peso_mb = RUTA_SALIDA.stat().st_size / 1024**2
print(f"  {rel(RUTA_SALIDA)}   {peso_mb:,.1f} MB")
print(f"  claves: {', '.join(k for k in exportado if k != 'state_dict')}")

# %% [markdown]
# ## Prueba de humo
#
# Lo unico que detecta que `prod/utils.py` y los modulos de `dev/` se separaron.
# `prod/` no puede importar de `dev/` --tiene que poder correr solo en Streamlit
# Cloud--, asi que el codigo esta duplicado y nada garantiza que siga igual salvo
# compararlo: se carga el modelo con las dos implementaciones, se reconstruye una
# skin real y se genera una desde ruido, y los resultados tienen que coincidir.

# %%
sys.path.insert(0, str(config.DIR_PROD))
import utils as prod_utils  # noqa: E402

TOLERANCIA = 1e-6
problemas = []

# 1. La app carga el archivo con la guarda puesta, en un proceso LIMPIO.
#    Probarlo en este seria mentira: `cargar_checkpoint()` ya llamo acá a
#    `add_safe_globals`, y esa lista es global al proceso, asi que taparia
#    cualquier objeto no-basico que se haya colado en el archivo. La app arranca
#    sin ese permiso, y esta es la unica forma de reproducir su situacion.
import subprocess  # noqa: E402

prueba_limpia = subprocess.run(
    [sys.executable, "-c",
     "import sys; sys.path.insert(0, r'" + str(config.DIR_PROD) + "'); import utils; "
     "m, meta = utils.cargar_modelo(r'" + str(RUTA_SALIDA) + "'); "
     "print(meta['formato'], meta['arquitectura'])"],
    capture_output=True, text=True,
)
if prueba_limpia.returncode != 0:
    problemas.append("modelo.pth no carga en un proceso limpio con weights_only=True: "
                     + prueba_limpia.stderr.strip().splitlines()[-1])
    print(f"  carga en un proceso limpio           FALLA")
else:
    print(f"  carga en un proceso limpio           OK  ({prueba_limpia.stdout.strip()})")

modelo_prod, meta_prod = prod_utils.cargar_modelo(RUTA_SALIDA)
modelo_dev, meta_dev = mu.cargar_modelo(RUTA_SALIDA)

# 2. La misma skin real, reconstruida por las dos implementaciones.
prueba = mu.cargar_split("test", limite=4)
x = torch.stack([prueba[i][0] for i in range(4)])
img = mu.tensor_a_imagen(x[0])

rec_dev, _ = mu.reconstruir(modelo_dev, x)
rec_prod, _ = prod_utils.reconstruir(modelo_prod, x)
dif_rec = float((rec_dev - rec_prod).abs().max())

# 3. La misma generacion desde ruido, con el mismo z y la misma condicion.
c = su.condicion_pedida(1, (0.4, 0.5, 0.6))
z = mu.muestrear_z(1, modelo_dev.dim_latente, config.SEMILLA)
gen_dev = mu.generar(modelo_dev, [c], z=z)
gen_prod = prod_utils.generar(modelo_prod, [c], z=z)
dif_gen = float((gen_dev - gen_prod).abs().max())

# 4. El preprocesamiento: la condicion y el posprocesamiento tienen que coincidir.
dif_cond = float(np.abs(su.condicion(img) - prod_utils.condicion(img)).max())
pos_dev = su.posprocesar(mu.tensor_a_imagen(gen_dev[0]), is_slim=True)
pos_prod = prod_utils.posprocesar(prod_utils.tensor_a_imagen(gen_prod[0]), is_slim=True)
dif_pos = int(np.abs(pos_dev.astype(int) - pos_prod.astype(int)).max())

# 5. Lo generado tiene que ser una skin valida y respetar la condicion pedida.
su.validar_skin(pos_dev)
slim_detectado = su.detectar_is_slim(pos_dev)

for nombre, valor, tope in (
    ("reconstruccion dev vs prod", dif_rec, TOLERANCIA),
    ("generacion dev vs prod", dif_gen, TOLERANCIA),
    ("condicion dev vs prod", dif_cond, TOLERANCIA),
    ("posprocesamiento dev vs prod", dif_pos, 0),
):
    estado = "OK" if valor <= tope else "DIFIERE"
    print(f"  {nombre:<36} {estado}  (maxima diferencia {valor:.2e})")
    if valor > tope:
        problemas.append(f"{nombre}: {valor:.2e} supera la tolerancia {tope:.0e}")

print(f"  skin generada valida 64x64 RGBA      OK")
print(f"  se pidio slim y se detecta slim      {'OK' if slim_detectado else 'NO'}")
if not slim_detectado:
    problemas.append("se pidio slim y la skin posprocesada no se detecta como slim")

if peso_mb >= LIMITE_MB:
    problemas.append(f"modelo.pth pesa {peso_mb:.1f} MB y el limite de GitHub es {LIMITE_MB}")
print(f"  peso por debajo de {LIMITE_MB} MB            "
      f"{'OK' if peso_mb < LIMITE_MB else 'NO'}  ({peso_mb:,.1f} MB)")

# %% [markdown]
# ## El pin de prod/requirements.txt
#
# El checkpoint guarda la version de torch con la que se entreno, y **ese es el pin
# autoritativo**. Si no coincide con el de `prod/requirements.txt`, la app podria
# cargar los pesos con una version que los interprete distinto.

# %%
requisitos = (config.DIR_PROD / "requirements.txt").read_text(encoding="utf-8")
torch_entrenamiento = checkpoint["torch"].split("+")[0]
pineado = torch_entrenamiento in requisitos

print(f"  torch del entrenamiento : {checkpoint['torch']}")
print(f"  torch en prod/requirements.txt : "
      f"{'coincide' if pineado else 'NO coincide -- revisar'}")
if not pineado:
    print("  Nota: el entrenamiento fue en Kaggle con CUDA y la app corre en CPU, asi que\n"
          "        la rueda no puede ser la misma. Lo que importa es la version.")

# %% [markdown]
# ## Resumen

# %%
if problemas:
    print("\nPROBLEMAS:")
    for p in problemas:
        print(f"  - {p}")
    raise SystemExit(1)

print("=" * 72)
print("  Paso 5 terminado")
print("=" * 72)
print(f"  Modelo exportado  : {rel(RUTA_SALIDA)}  ({peso_mb:,.1f} MB)")
print(f"  Corrida           : {CORRIDA}, epoch {checkpoint['epoch']}")
print(f"  Latente           : {exportado['dim_latente']} dimensiones")
print(f"  Condicion         : {', '.join(exportado['campos_condicion'])}")
print(f"  is_slim accuracy  : {resumen_metricas['is_slim']['accuracy']:.4f}")
print(f"  Prueba de humo    : dev y prod dan el mismo resultado")
