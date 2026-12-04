# %%
"""
Paso 3 - Entrenamiento del CVAE con fine-tuning del encoder ResNet18.

Entrena el autoencoder variacional condicional en una o dos fases segun el
experimento, elige el mejor checkpoint por la perdida de validacion con beta = 1 y
guarda los pesos, las curvas y el manifiesto de la corrida.

Es el unico paso que necesita GPU: corre en Google Colab. Para verificarlo sin GPU
acepta SMOKE=1, que hace un epoch sobre un subconjunto chico en CPU y no escribe
checkpoint.

Contrato
--------
Lee    : data/processed/train.pt y val.pt   (paso 2)
Escribe: data/checkpoints/<corrida>/mejor.pt      el mejor checkpoint
         data/checkpoints/<corrida>/history.json  curvas por epoch
         data/checkpoints/<corrida>/manifest.json parametros, versiones, resultados
         data/checkpoints/<corrida>/curvas.png    figura de las curvas

NUNCA toca el conjunto de prueba: eso es del paso 4, una sola vez.

Experimentos (variable EXPERIMENTO)
-----------------------------------
scratch  (E0)  ResNet18 sin preentrenar, entrenamiento completo, un solo lr.
frozen   (E1)  Preentrenada, solo fase 1: encoder congelado, se entrenan las
               cabezas mu/logvar y el decoder.
finetune (E2)  Preentrenada, fase 1 + fase 2: se descongela todo con lr mas bajo.
               Es la configuracion candidata.

Parametros (variables de entorno, con default en `config.py`)
-------------------------------------------------------------
EXPERIMENTO  scratch | frozen | finetune        (default finetune)
BETA         peso del termino KL                (default 1.0)
LATENT_DIM   dimension del espacio latente      (default 128)
TAM_BATCH    tamanio del batch                  (default 128)
EPOCHS_FASE1 epochs de la fase 1                (default 20)
EPOCHS_FASE2 epochs de la fase 2                (default 15)
ETIQUETA     sufijo de la carpeta de la corrida (default sin sufijo)
SMOKE        1 para la prueba de humo en CPU    (default 0)
"""

# %% [markdown]
# # Como correr esto en Google Colab
#
# 1. **Abrir el notebook desde GitHub**, no desde el disco del runtime:
#    *File > Open notebook > GitHub*, pegar `sedeverino/skins-minecraft-vae` y
#    elegir `notebooks/03_train.ipynb`. Colab no abre notebooks del filesystem del
#    runtime, asi que clonar primero no sirve: lo que clona el repo es la celda de
#    arranque de abajo.
# 2. **Pedir GPU:** *Runtime > Change runtime type > T4 GPU*. Verificarlo en la
#    celda del entorno: tiene que decir `Dispositivo: cuda`.
# 3. **Preparar los datos** (celda "Preparar los datos en Colab"): el repo no trae
#    `data/`. Hay que generarlo en este runtime (~15 min) o restaurarlo de Drive.
# 4. **Elegir el experimento** en la celda de parametros, o dejar el default
#    (`finetune`).
# 5. *Runtime > Run all*.
# 6. **Antes de cerrar la sesion**, copiar los checkpoints a Drive (ultima celda):
#    el runtime se muere y se lleva `data/` con el entrenamiento adentro.
#
# Con los defaults son 35 epochs sobre 24.043 skins. En una T4 cada epoch ronda el
# medio minuto, asi que la corrida completa son unos 20-30 minutos.

# %% [markdown]
# ## Arranque
#
# Celda idempotente: deja el directorio de trabajo en `dev/` corra esto como
# script, como notebook local o en Colab.
#
# En Colab **no se instala `torch`**: el runtime ya trae uno compilado contra su
# CUDA, y forzar el pin de `dev/requirements.txt` es lento y puede romper la GPU
# (AGENTS.md, seccion 5). Solo se instala lo que falte.

# %%
import os
import sys
from pathlib import Path

URL_REPO = "https://github.com/sedeverino/skins-minecraft-vae"
EN_COLAB = "google.colab" in sys.modules
EN_KAGGLE = Path("/kaggle/working").exists()  # en Kaggle NO existe google.colab

if not Path("config.py").exists():
    if EN_COLAB or EN_KAGGLE:
        base = Path("/kaggle/working") if EN_KAGGLE else Path.cwd()
        os.chdir(base)
        if not (base / "repo").exists():  # el segundo notebook de la sesion ya lo encuentra
            os.system(f"git clone -q {URL_REPO} repo")
        os.chdir(base / "repo" / "dev")
        os.system("pip install -q pillow pyarrow huggingface_hub")
        if EN_KAGGLE:
            # /kaggle/working se guarda entero al hacer Save Version: las 30.000
            # skins del paso 1 no van ahi. /kaggle/temp es scratch, no se guarda.
            os.environ.setdefault("DIR_DATA", "/kaggle/temp/data")
    elif Path("../dev/config.py").exists():
        os.chdir("../dev")  # notebook corrido desde notebooks/

print("Directorio de trabajo:", Path.cwd())

# %% [markdown]
# ## Entorno de la corrida
#
# Primera pagina del PDF de evidencia. Lo que hay que mirar aca es la linea
# **Dispositivo**: si dice `cpu` y no estas en modo SMOKE, el entrenamiento va a
# tardar horas. En Colab: *Runtime > Change runtime type > GPU*.

# %%
import json
import time
from datetime import datetime

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import config
import model_utils as mu

info_entorno = config.imprimir_entorno()

# %% [markdown]
# ## Parametros

# %%
EXPERIMENTO = config.env_str("EXPERIMENTO", config.EXPERIMENTO)
BETA = config.env_float("BETA", config.BETA)
LATENT_DIM = config.env_int("LATENT_DIM", config.DIM_LATENTE)
TAM_BATCH = config.env_int("TAM_BATCH", config.TAM_BATCH)
EPOCHS_FASE1 = config.env_int("EPOCHS_FASE1", config.EPOCHS_FASE1)
EPOCHS_FASE2 = config.env_int("EPOCHS_FASE2", config.EPOCHS_FASE2)
LR_FASE1 = config.env_float("LR_FASE1", config.LR_FASE1)
LR_FASE2 = config.env_float("LR_FASE2", config.LR_FASE2)
ETIQUETA = config.env_str("ETIQUETA", "") or None
SMOKE = config.env_bool("SMOKE", config.SMOKE)
DIR_PROCESSED = Path(config.env_str("DIR_PROCESSED", str(config.DIR_PROCESSED)))

if EXPERIMENTO not in config.EXPERIMENTOS:
    raise SystemExit(f"ERROR: EXPERIMENTO={EXPERIMENTO!r}, esperaba uno de {config.EXPERIMENTOS}")

#: scratch entrena completo de una; frozen solo la fase 1; finetune las dos.
if EXPERIMENTO == "scratch":
    FASES = [("completa", config.EPOCHS_SCRATCH, config.LR_SCRATCH, False)]
elif EXPERIMENTO == "frozen":
    FASES = [("1 (encoder congelado)", EPOCHS_FASE1, LR_FASE1, True)]
else:
    FASES = [("1 (encoder congelado)", EPOCHS_FASE1, LR_FASE1, True),
             ("2 (todo descongelado)", EPOCHS_FASE2, LR_FASE2, False)]

if SMOKE:
    FASES = [(nombre, config.SMOKE_EPOCHS, lr, congelar) for nombre, _, lr, congelar in FASES]
    TAM_BATCH = config.SMOKE_BATCH

DISPOSITIVO = torch.device("cpu") if SMOKE else config.dispositivo()
USAR_AMP = config.USAR_AMP and DISPOSITIVO.type == "cuda"
DIR_CORRIDA = config.dir_corrida(EXPERIMENTO, ETIQUETA)
EPOCHS_TOTAL = sum(f[1] for f in FASES)


def rel(ruta: Path) -> str:
    try:
        return Path(ruta).resolve().relative_to(config.RAIZ).as_posix()
    except ValueError:
        return str(ruta)


print(f"  Experimento      : {EXPERIMENTO}" + ("   [SMOKE: prueba de humo]" if SMOKE else ""))
print(f"  Dispositivo      : {DISPOSITIVO}" + ("   (precision mixta)" if USAR_AMP else ""))
print(f"  Latente          : {LATENT_DIM}")
print(f"  Beta             : {BETA}  (calentamiento lineal en {config.EPOCHS_CALENTAMIENTO} epochs)")
print(f"  Batch            : {TAM_BATCH}")
print(f"  Epochs           : {EPOCHS_TOTAL} en {len(FASES)} fase(s)")
for nombre, epochs, lr, congelar in FASES:
    print(f"    fase {nombre:<24} {epochs:>3} epochs  lr {lr:<8}  encoder {'congelado' if congelar else 'entrenable'}")
print(f"  Salida           : {rel(DIR_CORRIDA)}" + ("   (SMOKE no escribe)" if SMOKE else ""))

config.fijar_semillas(deterministico=True)
if not SMOKE:
    config.exigir_destino_libre(DIR_CORRIDA)

# %% [markdown]
# ## Preparar los datos en Colab
#
# El repo transporta codigo, no datos: `data/` no se versiona (AGENTS.md, seccion
# 3). En local no hace falta nada, los pasos 1 y 2 ya corrieron. **En Colab hay que
# elegir una de las dos opciones** y descomentar la que corresponda.
#
# Cada notebook de Colab corre en su propia maquina virtual, asi que lo que
# generaron los notebooks 01 y 02 en otra pestania **no esta aca**. Por eso la
# opcion A corre los dos pasos como scripts en este mismo runtime.

# %%
# --- Opcion A: generar data/processed en este runtime (~15 min, baja 385 MB) ---
# !python 01_download_and_extract.py && python 02_preprocess_and_dataset.py

# --- Opcion B: restaurar de Drive (segundos, si ya lo guardaste en otra corrida) ---
# from google.colab import drive
# drive.mount("/content/drive")
# !mkdir -p ../data && cp -r "/content/drive/MyDrive/skins-minecraft-cvae/processed" ../data/

# %% [markdown]
# ## Datos
#
# Solo **train** y **validacion**. El conjunto de prueba no se abre en este paso:
# elegir el modelo o los hiperparametros mirando prueba invalida la evaluacion del
# paso 4 (AGENTS.md, seccion 8).
#
# Si falta `data/processed/`, en Colab hay que correr antes los notebooks 01 y 02
# en la misma sesion, o restaurar la carpeta desde Drive (ver la celda de Drive mas
# abajo).

# %%
if not (DIR_PROCESSED / "train.pt").exists():
    raise SystemExit(
        f"ERROR: falta {rel(DIR_PROCESSED / 'train.pt')}.\n"
        "       En local: correr antes 01_download_and_extract.py y 02_preprocess_and_dataset.py.\n"
        "       En Colab: correr antes los notebooks 01 y 02 en esta misma sesion, o montar\n"
        "       Drive y copiar data/processed/ desde la carpeta del grupo."
    )

limite = config.SMOKE_N if SMOKE else None
ds_train = mu.cargar_split("train", DIR_PROCESSED, limite=limite)
ds_val = mu.cargar_split("val", DIR_PROCESSED, limite=limite)
cargador_train = mu.crear_dataloader(ds_train, TAM_BATCH, mezclar=True)
cargador_val = mu.crear_dataloader(ds_val, TAM_BATCH, mezclar=False)

print(f"  train: {len(ds_train):>6,} skins  ({len(cargador_train)} batches)")
print(f"  val  : {len(ds_val):>6,} skins  ({len(cargador_val)} batches)")
print(f"  test :  no se abre en este paso")

# %% [markdown]
# ## El modelo
#
# * **Encoder:** ResNet18 con `conv1` de 4 canales --el alfa se inicializa con el
#   promedio de los filtros RGB-- y sin `maxpool`, para que con entradas de 64x64 el
#   mapa final sea de 4x4x512 y el pixel art no pierda detalle. Su salida (512) se
#   concatena con la condicion y alimenta `mu` y `logvar`.
# * **Decoder:** `[z, c]` -> lineal a 512x4x4 -> cuatro bloques de convolucion
#   transpuesta (4->8->16->32->64) -> convolucion de 4 canales -> `sigmoid`.
# * **Perdida:** MSE **sumada por imagen** + `beta * KL`. Sumada y no promediada por
#   pixel: asi los dos terminos quedan en la misma escala y `beta = 1` es el VAE
#   estandar.

# %%
modelo = mu.crear_modelo(
    dim_latente=LATENT_DIM,
    preentrenado=(EXPERIMENTO != "scratch"),
).to(DISPOSITIVO)

parametros = mu.contar_parametros(modelo)
print(f"  Encoder ResNet18 : {parametros['encoder_resnet']:>11,} parametros"
      + ("  (IMAGENET1K_V1)" if EXPERIMENTO != "scratch" else "  (al azar, weights=None)"))
print(f"  Cabezas mu/logvar: {parametros['encoder_cabezas']:>11,}")
print(f"  Decoder          : {parametros['decoder']:>11,}")
print(f"  TOTAL            : {parametros['total']:>11,}")

# %% [markdown]
# ## Entrenamiento
#
# Dos detalles que deciden si esto funciona o no:
#
# **El calentamiento de `beta`.** Arrancar con `beta` completo es la receta del
# colapso del posterior: al principio reconstruir es dificil y el camino mas barato
# para bajar la perdida es apagar el latente (KL = 0). Con el calentamiento lineal
# el modelo primero aprende a reconstruir y despues paga por la regularizacion.
#
# **La seleccion del mejor checkpoint se hace con `beta = 1` siempre**, se haya
# entrenado con el `beta` que se haya entrenado. Si se eligiera con el `beta` de
# entrenamiento, una corrida con `beta = 0,5` tendria una perdida mas baja solo por
# penalizar menos el KL, y las corridas no se podrian comparar entre si. El
# desempate es por el MSE de reconstruccion.

# %%
def correr_epoch(cargador, beta, optimizador=None, escalador=None):
    """Un epoch. Con `optimizador` entrena; sin el, evalua sin gradientes."""
    entrenando = optimizador is not None
    modelo.train(entrenando)
    sumas = {"total": 0.0, "reconstruccion": 0.0, "kl": 0.0}
    n = 0

    for x, c in cargador:
        x = x.to(DISPOSITIVO, non_blocking=True)
        c = c.to(DISPOSITIVO, non_blocking=True)
        with torch.set_grad_enabled(entrenando):
            with torch.autocast(device_type=DISPOSITIVO.type, enabled=USAR_AMP):
                salida = modelo(x, c)
            # La perdida va en float32 aunque el forward haya corrido en float16:
            # sumar 16.384 cuadrados en float16 pierde precision y el exp del KL
            # se va a infinito.
            perdida = mu.perdida_cvae(x, salida["rec"], salida["mu"], salida["logvar"], beta)

        if entrenando:
            optimizador.zero_grad(set_to_none=True)
            if escalador is not None:
                escalador.scale(perdida["total"]).backward()
                escalador.step(optimizador)
                escalador.update()
            else:
                perdida["total"].backward()
                optimizador.step()

        lote = x.size(0)
        n += lote
        for clave in sumas:
            sumas[clave] += float(perdida[clave].detach()) * lote

    return {clave: valor / n for clave, valor in sumas.items()}


historia: list[dict] = []
mejor = {"perdida_val": float("inf"), "reconstruccion_val": float("inf"), "epoch": -1}
mejor_estado = None
epoch_global = 0
reloj_total = time.perf_counter()

for nombre_fase, epochs_fase, lr_fase, congelar in FASES:
    modelo.congelar_encoder(congelar)
    entrenables = [p for p in modelo.parameters() if p.requires_grad]
    optimizador = torch.optim.Adam(entrenables, lr=lr_fase)
    escalador = torch.amp.GradScaler(DISPOSITIVO.type, enabled=USAR_AMP) if USAR_AMP else None

    print(f"\nFase {nombre_fase}: {epochs_fase} epochs, lr {lr_fase}, "
          f"{sum(p.numel() for p in entrenables):,} parametros entrenables")
    print(f"  {'epoch':>5} {'beta':>6} {'perdida':>11} {'recon':>10} {'KL':>8}  |"
          f" {'val b=1':>11} {'recon':>10} {'KL':>8} {'seg':>6}")

    for _ in range(epochs_fase):
        reloj = time.perf_counter()
        beta_epoch = mu.beta_del_epoch(epoch_global, BETA, config.EPOCHS_CALENTAMIENTO)
        tr = correr_epoch(cargador_train, beta_epoch, optimizador, escalador)
        # La validacion SIEMPRE con beta = 1: es el criterio de seleccion
        va = correr_epoch(cargador_val, 1.0)
        segundos = time.perf_counter() - reloj

        es_mejor = (va["total"] < mejor["perdida_val"] - 1e-9) or (
            abs(va["total"] - mejor["perdida_val"]) <= 1e-9
            and va["reconstruccion"] < mejor["reconstruccion_val"]
        )
        if es_mejor:
            mejor = {"perdida_val": va["total"], "reconstruccion_val": va["reconstruccion"],
                     "kl_val": va["kl"], "epoch": epoch_global, "fase": nombre_fase}
            mejor_estado = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}

        historia.append({
            "epoch": epoch_global, "fase": nombre_fase, "beta": beta_epoch, "lr": lr_fase,
            "train": tr, "val_beta1": va, "segundos": round(segundos, 2), "mejor": es_mejor,
        })
        print(f"  {epoch_global:>5} {beta_epoch:>6.3f} {tr['total']:>11.2f} {tr['reconstruccion']:>10.2f}"
              f" {tr['kl']:>8.2f}  | {va['total']:>11.2f} {va['reconstruccion']:>10.2f}"
              f" {va['kl']:>8.2f} {segundos:>6.1f}" + ("  <- mejor" if es_mejor else ""))
        epoch_global += 1

minutos = (time.perf_counter() - reloj_total) / 60
print(f"\nEntrenamiento terminado en {minutos:,.1f} min.")
print(f"Mejor epoch: {mejor['epoch']} (fase {mejor['fase']})  "
      f"perdida val b=1 = {mejor['perdida_val']:.2f}  "
      f"(recon {mejor['reconstruccion_val']:.2f} + KL {mejor['kl_val']:.2f})")

# %% [markdown]
# ## Curvas
#
# Tres paneles: la perdida de train contra la de validacion con `beta = 1`, la
# reconstruccion y el KL. Lo que hay que mirar: que el KL **no caiga a cero** --eso
# es el colapso del posterior-- y donde empieza la fase 2, que tiene que verse como
# un escalon hacia abajo si el fine-tuning aporta algo.

# %%
epochs = [h["epoch"] for h in historia]
inicio_fase2 = next((h["epoch"] for h in historia if h["fase"].startswith("2")), None)

fig, ejes = plt.subplots(1, 3, figsize=(15, 3.8))
series = [
    ("Perdida total", lambda h: h["train"]["total"], lambda h: h["val_beta1"]["total"]),
    ("Reconstruccion (MSE sumada)", lambda h: h["train"]["reconstruccion"], lambda h: h["val_beta1"]["reconstruccion"]),
    ("KL", lambda h: h["train"]["kl"], lambda h: h["val_beta1"]["kl"]),
]
for eje, (titulo, f_tr, f_va) in zip(ejes, series):
    eje.plot(epochs, [f_tr(h) for h in historia], label="train", color="#2980b9", linewidth=1.8)
    eje.plot(epochs, [f_va(h) for h in historia], label="val (beta=1)", color="#c0392b", linewidth=1.8)
    if inicio_fase2 is not None:
        eje.axvline(inicio_fase2 - 0.5, color="#7f8c8d", linestyle="--", linewidth=1, label="fase 2")
    eje.set(title=titulo, xlabel="epoch")
    eje.legend()
ejes[0].axvline(mejor["epoch"], color="#27ae60", linestyle=":", linewidth=1.5)
ejes[0].set_ylabel("perdida por imagen")

fig.suptitle(f"{EXPERIMENTO} - latente {LATENT_DIM}, beta {BETA}", y=1.04)
fig.tight_layout()
if not SMOKE:
    DIR_CORRIDA.mkdir(parents=True, exist_ok=True)
    fig.savefig(DIR_CORRIDA / "curvas.png", dpi=130, bbox_inches="tight")
    print(rel(DIR_CORRIDA / "curvas.png"))
plt.show()

# %% [markdown]
# ## Checkpoint y manifiesto
#
# Se guarda el **mejor** estado, no el ultimo: el ultimo epoch no tiene por que ser
# el mejor, y con `beta` creciendo durante el calentamiento la perdida puede subir
# al final. En modo SMOKE no se escribe nada: la prueba de humo verifica que el
# codigo corre, no produce un modelo.

# %%
manifiesto = {
    "paso": "03_train",
    "entorno": info_entorno,
    "parametros": {
        "experimento": EXPERIMENTO, "beta": BETA, "latente": LATENT_DIM,
        "tam_batch": TAM_BATCH, "epochs_total": EPOCHS_TOTAL,
        "fases": [{"nombre": n, "epochs": e, "lr": lr, "encoder_congelado": c} for n, e, lr, c in FASES],
        "epochs_calentamiento": config.EPOCHS_CALENTAMIENTO,
        "quitar_maxpool": config.QUITAR_MAXPOOL, "pesos_resnet": config.PESOS_RESNET,
        "semilla": config.SEMILLA, "amp": USAR_AMP, "smoke": SMOKE,
    },
    "datos": {"train": len(ds_train), "val": len(ds_val), "test": "no se abre en este paso"},
    "parametros_modelo": parametros,
    "mejor": mejor,
    "minutos": round(minutos, 2),
    "criterio_seleccion": "menor perdida de validacion con beta=1; desempate por MSE de reconstruccion",
}

if SMOKE:
    print("SMOKE: no se escribe checkpoint ni manifiesto.\n")
    print(json.dumps({k: v for k, v in manifiesto.items() if k != "entorno"}, indent=2, ensure_ascii=False))
else:
    DIR_CORRIDA.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": mejor_estado,
        "experimento": EXPERIMENTO,
        "dim_latente": LATENT_DIM,
        "dim_condicion": config.DIM_CONDICION,
        "campos_condicion": list(config.CAMPOS_CONDICION),
        "quitar_maxpool": config.QUITAR_MAXPOOL,
        "canales_decoder": list(config.CANALES_DECODER),
        "epoch": mejor["epoch"],
        "perdida_val_beta1": mejor["perdida_val"],
        "beta": BETA,
        # str() no es decorativo: torch.__version__ es un TorchVersion, y un
        # checkpoint que lo contenga NO carga con weights_only=True (el unpickler
        # seguro rechaza la clase). El paso 5 y prod/ dependen de esa guarda.
        "torch": str(torch.__version__),
        "torchvision": str(__import__("torchvision").__version__),
        "fecha": datetime.now().astimezone().isoformat(timespec="seconds"),
    }, DIR_CORRIDA / "mejor.pt")
    (DIR_CORRIDA / "history.json").write_text(json.dumps(historia, indent=2), encoding="utf-8")
    (DIR_CORRIDA / "manifest.json").write_text(
        json.dumps(manifiesto, indent=2, ensure_ascii=False), encoding="utf-8")
    for archivo in ("mejor.pt", "history.json", "manifest.json", "curvas.png"):
        ruta = DIR_CORRIDA / archivo
        print(f"  {rel(ruta):<48} {ruta.stat().st_size / 1024**2:>7,.1f} MB")

# %% [markdown]
# ## Guardar la corrida antes de cerrar la sesion
#
# **El runtime se muere y se lleva `data/` con el entrenamiento adentro.** Como se
# guarda depende de la plataforma, y no son intercambiables:
#
# | | Como persistir | Que hay que hacer |
# |---|---|---|
# | **Kaggle** | *Save Version* guarda `/kaggle/working` | La celda de abajo copia los checkpoints ahi; despues, boton **Save Version** |
# | **Colab** | Google Drive | La celda monta Drive y copia |
# | **Local** | ya esta en el disco | nada |
#
# En Kaggle **no existe `google.colab.drive`**: sus Add-ons integran Google Cloud
# Storage y BigQuery, no Drive. Y no hace falta: el mecanismo nativo es *Save
# Version*, que publica `/kaggle/working` como output del notebook, descargable y
# reutilizable como input de otro notebook.
#
# Por eso en Kaggle `data/` vive en `/kaggle/temp` (lo pone la celda de arranque):
# si estuviera en `/kaggle/working`, cada *Save Version* intentaria guardar tambien
# las 30.000 skins del paso 1.

# %%
if EN_KAGGLE:
    destino = Path("/kaggle/working/checkpoints")
    destino.parent.mkdir(parents=True, exist_ok=True)
    os.system(f'cp -r "{config.DIR_CHECKPOINTS}" "{destino}"')
    print(f"Copiado a {destino}. Ahora: boton 'Save Version' (Quick Save) para que quede.")
    for f in sorted(destino.rglob("*")):
        if f.is_file():
            print(f"  {f.relative_to(destino).as_posix():<40} {f.stat().st_size / 1024**2:>7,.1f} MB")
elif EN_COLAB:
    from google.colab import drive

    drive.mount("/content/drive")
    carpeta = "/content/drive/MyDrive/skins-minecraft-cvae"
    os.system(f'mkdir -p "{carpeta}"')
    os.system(f'cp -r "{config.DIR_CHECKPOINTS}" "{carpeta}/"')
    # Descomentar para no rehacer los pasos 1 y 2 en la proxima sesion (471 MB):
    # os.system(f'cp -r "{config.DIR_PROCESSED}" "{carpeta}/"')
    print(f"Copiado a {carpeta}")
else:
    print(f"Local: la corrida ya esta en {rel(config.DIR_CHECKPOINTS)}, no hay nada que copiar.")

# %% [markdown]
# ## Resumen

# %%
print("=" * 72)
print("  Paso 3 terminado" + ("  [SMOKE: prueba de humo, sin checkpoint]" if SMOKE else ""))
print("=" * 72)
print(f"  Experimento           : {EXPERIMENTO}")
print(f"  Dispositivo           : {DISPOSITIVO}")
print(f"  Epochs                : {EPOCHS_TOTAL} en {minutos:,.1f} min")
print(f"  Mejor epoch           : {mejor['epoch']} (fase {mejor['fase']})")
print(f"  Perdida val (beta=1)  : {mejor['perdida_val']:.2f}"
      f"  = recon {mejor['reconstruccion_val']:.2f} + KL {mejor['kl_val']:.2f}")
if not SMOKE:
    print(f"  Salida                : {rel(DIR_CORRIDA)}/")
print("=" * 72)
print("\nSiguiente: 04_evaluate_model.py (metricas sobre prueba, una sola vez).")
