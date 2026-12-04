"""
El modelo y todo lo que es torch: el CVAE, la perdida, los datasets y las
funciones de generar, reconstruir e interpolar.

Es la definicion autoritativa de la arquitectura. Se COPIA a `prod/utils.py`
--la app no puede importar de `dev/`-- y la prueba de humo del paso 5 existe para
detectar cuando las dos copias se separaron (AGENTS.md, seccion 8).

Arquitectura (ver AGENTS.md, seccion 4):

    skin (N, 4, 64, 64) ─► ResNet18 sin maxpool ─► 4x4x512 ─► pooling ─► 512 ┐
    condicion c (N, 4) ───────────────────────────────────────────────────────┴─► mu, logvar
    z = mu + exp(0.5 logvar) * eps
    [z, c] ─► lineal 512x4x4 ─► 4 ConvTranspose (4->8->16->32->64) ─► conv 4ch ─► sigmoid

Nota sobre `cargar_split` y `SkinsDataset`: son de datos, no de modelo, pero viven
aca porque son lo unico de torch que los pasos 3 y 4 necesitan compartir con el
paso 2, y un modulo que empieza con un numero (`02_preprocess_and_dataset.py`) no
se puede importar. El paso 2 los usa desde aca.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18

import config

# ---------------------------------------------------------------------------
# Encoder: ResNet18 preentrenada, adaptada a 4 canales y a entradas de 64x64
# ---------------------------------------------------------------------------


def construir_resnet(
    preentrenado: bool = True, quitar_maxpool: bool = config.QUITAR_MAXPOOL
) -> nn.Module:
    """ResNet18 lista para usar como encoder: 4 canales de entrada y sin `fc`.

    Tres cambios sobre la red de torchvision:

    1. `conv1` pasa de 3 a 4 canales. Las skins son RGBA y la transparencia es
       informacion (que partes del atlas se usan). Los filtros preentrenados de
       RGB se copian tal cual y el canal alfa arranca con el promedio de esos
       filtros, que es el equivalente a tratarlo como un canal de luminancia: no
       rompe las features aprendidas y deja que el ajuste las especialice.
    2. Se quita el `maxpool`. Con entradas de 64x64 el stem reduce demasiado rapido
       y el pixel art pierde detalle; sin el, el mapa final es de 4x4x512.
    3. `fc` se reemplaza por `Identity`: la salida del encoder es el vector de 512
       del pooling global, no una clasificacion de ImageNet.

    Con `preentrenado=False` es exactamente la misma arquitectura con pesos al azar:
    es el experimento E0 (`scratch`), el baseline que muestra que aporta ImageNet.
    """
    pesos = ResNet18_Weights.IMAGENET1K_V1 if preentrenado else None
    red = resnet18(weights=pesos)

    conv1_rgb = red.conv1
    conv1 = nn.Conv2d(
        config.CANALES,
        conv1_rgb.out_channels,
        kernel_size=conv1_rgb.kernel_size,
        stride=conv1_rgb.stride,
        padding=conv1_rgb.padding,
        bias=conv1_rgb.bias is not None,
    )
    if preentrenado:
        with torch.no_grad():
            conv1.weight[:, :3] = conv1_rgb.weight
            conv1.weight[:, 3:] = conv1_rgb.weight.mean(dim=1, keepdim=True)
    red.conv1 = conv1

    if quitar_maxpool:
        red.maxpool = nn.Identity()
    red.fc = nn.Identity()
    return red


class Encoder(nn.Module):
    """ResNet18 + las dos cabezas lineales que dan `mu` y `logvar`.

    La normalizacion vive adentro del modulo, como buffers: asi viaja dentro del
    `state_dict` y la app no puede equivocarse al preprocesar. Se normaliza SOLO el
    RGB con la media y el desvio de ImageNet; el alfa queda en 0-1, porque no viene
    de ImageNet y no tiene estadisticas que replicar (media 0 y desvio 1).
    """

    def __init__(
        self,
        dim_latente: int = config.DIM_LATENTE,
        dim_condicion: int = config.DIM_CONDICION,
        preentrenado: bool = True,
        quitar_maxpool: bool = config.QUITAR_MAXPOOL,
    ) -> None:
        super().__init__()
        self.resnet = construir_resnet(preentrenado, quitar_maxpool)
        self.a_mu = nn.Linear(config.DIM_FEATURES + dim_condicion, dim_latente)
        self.a_logvar = nn.Linear(config.DIM_FEATURES + dim_condicion, dim_latente)

        media = torch.tensor([*config.MEDIA_IMAGENET, 0.0]).view(1, config.CANALES, 1, 1)
        desvio = torch.tensor([*config.DESVIO_IMAGENET, 1.0]).view(1, config.CANALES, 1, 1)
        self.register_buffer("media", media)
        self.register_buffer("desvio", desvio)

    def normalizar(self, x: torch.Tensor) -> torch.Tensor:
        """Lleva una skin en 0-1 a la escala que espera la ResNet preentrenada."""
        return (x - self.media) / self.desvio

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rasgos = self.resnet(self.normalizar(x))
        juntos = torch.cat([rasgos, c], dim=1)
        mu = self.a_mu(juntos)
        logvar = self.a_logvar(juntos).clamp(config.LOGVAR_MIN, config.LOGVAR_MAX)
        return mu, logvar


# ---------------------------------------------------------------------------
# Decoder propio
# ---------------------------------------------------------------------------


class Decoder(nn.Module):
    """`[z, c]` -> skin de 64x64 RGBA en 0-1.

    Una capa lineal expande el latente a un mapa de 4x4x512 --el mismo tamano que
    deja el encoder-- y cuatro bloques de convolucion transpuesta lo duplican hasta
    64x64. La ultima es una convolucion comun de 3x3: la transpuesta deja patrones
    de tablero, y con pixel art eso se ve, asi que el ultimo paso suaviza los
    artefactos sin cambiar la resolucion. El `sigmoid` final deja la salida en 0-1,
    la misma escala que la entrada del encoder.
    """

    def __init__(
        self,
        dim_latente: int = config.DIM_LATENTE,
        dim_condicion: int = config.DIM_CONDICION,
        canales: tuple[int, ...] = config.CANALES_DECODER,
        lado: int = config.LADO_FEATURES,
    ) -> None:
        super().__init__()
        self.canales = tuple(canales)
        self.lado = lado

        self.proyeccion = nn.Sequential(
            nn.Linear(dim_latente + dim_condicion, self.canales[0] * lado * lado),
            nn.ReLU(inplace=True),
        )
        bloques: list[nn.Module] = []
        for entrada, salida in zip(self.canales[:-1], self.canales[1:]):
            bloques += [
                nn.ConvTranspose2d(entrada, salida, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(salida),
                nn.ReLU(inplace=True),
            ]
        self.bloques = nn.Sequential(*bloques)
        self.salida = nn.Conv2d(self.canales[-1], config.CANALES, kernel_size=3, padding=1)

    def forward(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = self.proyeccion(torch.cat([z, c], dim=1))
        h = h.view(-1, self.canales[0], self.lado, self.lado)
        return torch.sigmoid(self.salida(self.bloques(h)))


# ---------------------------------------------------------------------------
# El CVAE
# ---------------------------------------------------------------------------


class CVAE(nn.Module):
    """Autoencoder variacional condicional de skins."""

    def __init__(
        self,
        dim_latente: int = config.DIM_LATENTE,
        dim_condicion: int = config.DIM_CONDICION,
        preentrenado: bool = True,
        quitar_maxpool: bool = config.QUITAR_MAXPOOL,
        canales_decoder: tuple[int, ...] = config.CANALES_DECODER,
    ) -> None:
        super().__init__()
        self.dim_latente = dim_latente
        self.dim_condicion = dim_condicion
        self.quitar_maxpool = quitar_maxpool
        self.encoder_congelado = False
        self.encoder = Encoder(dim_latente, dim_condicion, preentrenado, quitar_maxpool)
        self.decoder = Decoder(dim_latente, dim_condicion, canales_decoder)

    # -- fases del entrenamiento ------------------------------------------
    def congelar_encoder(self, congelar: bool = True) -> None:
        """Congela o descongela la ResNet (no las cabezas `mu`/`logvar`).

        Fase 1: congelada, se entrenan las cabezas y el decoder. Fase 2 (solo el
        experimento `finetune`): descongelada con un lr mas bajo. Las cabezas se
        entrenan siempre: son nuevas y con pesos al azar, y dejarlas quietas no
        tendria sentido.
        """
        self.encoder_congelado = congelar
        for parametro in self.encoder.resnet.parameters():
            parametro.requires_grad = not congelar
        self.train(self.training)

    def train(self, modo: bool = True):
        """Igual que `nn.Module.train`, pero deja la ResNet en `eval` si esta congelada.

        Si no, sus capas BatchNorm seguirian actualizando `running_mean` y
        `running_var` con las skins, y el encoder "congelado" cambiaria de
        comportamiento epoch a epoch: la fase 1 dejaria de ser comparable.
        """
        super().train(modo)
        if modo and self.encoder_congelado:
            self.encoder.resnet.eval()
        return self

    # -- paso hacia adelante ----------------------------------------------
    def forward(self, x: torch.Tensor, c: torch.Tensor) -> dict[str, torch.Tensor]:
        mu, logvar = self.encoder(x, c)
        z = reparametrizar(mu, logvar) if self.training else mu
        return {"rec": self.decoder(z, c), "mu": mu, "logvar": logvar, "z": z}


def reparametrizar(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """`z = mu + exp(0.5 logvar) * eps`, con `eps ~ N(0, I)`.

    El truco de reparametrizacion: el muestreo queda fuera del camino del
    gradiente, asi que la red se puede entrenar por retropropagacion.
    """
    return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)


def crear_modelo(
    dim_latente: int = config.DIM_LATENTE,
    preentrenado: bool = True,
    quitar_maxpool: bool = config.QUITAR_MAXPOOL,
    canales_decoder: tuple[int, ...] = config.CANALES_DECODER,
) -> CVAE:
    """Arma el CVAE con los parametros de `config.py`."""
    return CVAE(
        dim_latente=dim_latente,
        dim_condicion=config.DIM_CONDICION,
        preentrenado=preentrenado,
        quitar_maxpool=quitar_maxpool,
        canales_decoder=canales_decoder,
    )


def contar_parametros(modelo: nn.Module) -> dict[str, int]:
    """Cantidad de parametros, en total, entrenables y por parte del modelo."""
    def total(modulo: nn.Module) -> int:
        return sum(p.numel() for p in modulo.parameters())

    cuenta = {
        "total": total(modelo),
        "entrenables": sum(p.numel() for p in modelo.parameters() if p.requires_grad),
    }
    if isinstance(modelo, CVAE):
        cuenta["encoder_resnet"] = total(modelo.encoder.resnet)
        cuenta["encoder_cabezas"] = total(modelo.encoder.a_mu) + total(modelo.encoder.a_logvar)
        cuenta["decoder"] = total(modelo.decoder)
    return cuenta


# ---------------------------------------------------------------------------
# Perdida
# ---------------------------------------------------------------------------


def perdida_cvae(
    x: torch.Tensor,
    rec: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Perdida del CVAE: `MSE sumada por imagen + beta * KL`.

    La reconstruccion se SUMA sobre los 4x64x64 valores de cada imagen y se
    promedia sobre el batch, no se promedia por pixel: asi los dos terminos quedan
    en la misma escala y `beta = 1` es el VAE estandar. Promediar por pixel
    equivale a dividir el primer termino por 16.384 y volveria irrelevante la
    reconstruccion frente al KL.

    Todo se calcula en `float32` incluso bajo `autocast`: la suma de 16.384
    cuadrados en `float16` pierde precision, y el `exp` del KL se va a infinito.
    """
    x = x.float()
    rec = rec.float()
    mu = mu.float()
    logvar = logvar.float()

    reconstruccion = ((rec - x) ** 2).flatten(1).sum(dim=1).mean()
    kl = (-0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1)).mean()
    return {"total": reconstruccion + beta * kl, "reconstruccion": reconstruccion, "kl": kl}


def beta_del_epoch(
    epoch: int,
    beta: float = config.BETA,
    epochs_calentamiento: int = config.EPOCHS_CALENTAMIENTO,
) -> float:
    """`beta` del epoch `epoch` (desde 0), con calentamiento lineal desde 0.

    Arrancar con `beta` completo es la receta del colapso del posterior: al
    principio reconstruir es dificil y el camino mas barato para bajar la perdida
    es apagar el latente (KL = 0). Con el calentamiento, el modelo primero aprende
    a reconstruir y despues paga por la regularizacion.

    En el primer epoch vale `beta / epochs_calentamiento`, no 0: un epoch entero
    sin ningun termino KL deja el latente arbitrariamente lejos de la normal.
    """
    if epochs_calentamiento <= 0:
        return float(beta)
    return float(beta) * min(1.0, (epoch + 1) / epochs_calentamiento)


# ---------------------------------------------------------------------------
# Dataset y DataLoader (paso 2, y lo usan los pasos 3 y 4)
# ---------------------------------------------------------------------------


class SkinsDataset(Dataset):
    """Las skins de un split, con su condicion.

    Guarda las imagenes en `uint8` y las convierte a `float32` en 0-1 al pedirlas:
    una skin son 4x64x64 = 16 KiB en `uint8`, asi que las 24.043 de train ocupan
    375 MiB, y en `float32` serian 1,5 GiB. En Colab esa diferencia es real. La
    conversion por item es barata al lado del forward.
    """

    def __init__(self, imagenes: torch.Tensor, condiciones: torch.Tensor, ids: list[str]) -> None:
        if len(imagenes) != len(condiciones) or len(imagenes) != len(ids):
            raise ValueError("imagenes, condiciones e ids tienen que tener el mismo largo")
        self.imagenes = imagenes
        self.condiciones = condiciones.float()
        self.ids = list(ids)

    def __len__(self) -> int:
        return len(self.imagenes)

    def __getitem__(self, indice: int) -> tuple[torch.Tensor, torch.Tensor]:
        imagen = self.imagenes[indice].float() / 255.0
        return imagen, self.condiciones[indice]


def cargar_split(
    split: str, directorio: Path | str = config.DIR_PROCESSED, limite: int | None = None
) -> SkinsDataset:
    """Lee `<directorio>/<split>.pt` y devuelve el `SkinsDataset` armado.

    Carga con `weights_only=True`, que es el default de `torch.load`: en el `.pt`
    hay tensores y listas de strings, no objetos pickleados, justamente para no
    tener que bajar esa guarda (AGENTS.md, seccion 4).

    `limite` recorta las primeras N skins y es para `SMOKE=1`.
    """
    if split not in config.SPLITS:
        raise ValueError(f"split invalido: {split!r} (esperaba uno de {config.SPLITS})")
    ruta = Path(directorio) / f"{split}.pt"
    if not ruta.exists():
        raise FileNotFoundError(f"falta {ruta}: hay que correr antes el paso 2")

    datos = torch.load(ruta, map_location="cpu", weights_only=True)
    imagenes, condiciones, ids = datos["imagenes"], datos["condiciones"], datos["ids"]
    if limite is not None:
        imagenes, condiciones, ids = imagenes[:limite], condiciones[:limite], ids[:limite]
    return SkinsDataset(imagenes, condiciones, ids)


def crear_dataloader(
    dataset: Dataset,
    tam_batch: int = config.TAM_BATCH,
    mezclar: bool = True,
    num_workers: int = config.NUM_WORKERS,
    semilla: int = config.SEMILLA,
) -> DataLoader:
    """`DataLoader` con el orden de mezcla fijado por la semilla."""
    generador = torch.Generator().manual_seed(semilla) if mezclar else None
    return DataLoader(
        dataset,
        batch_size=tam_batch,
        shuffle=mezclar,
        num_workers=num_workers,
        generator=generador,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def leer_manifiesto(directorio: Path | str = config.DIR_PROCESSED) -> dict:
    """Lee el `manifest.json` que dejo el paso correspondiente."""
    return json.loads((Path(directorio) / "manifest.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Frontera entre numpy y torch
# ---------------------------------------------------------------------------


def imagen_a_tensor(img: np.ndarray) -> torch.Tensor:
    """Skin `(64, 64, 4)` uint8 o float -> tensor `(4, 64, 64)` float32 en 0-1."""
    arreglo = np.asarray(img)
    if arreglo.dtype == np.uint8:
        arreglo = arreglo.astype(np.float32) / 255.0
    else:
        arreglo = np.clip(arreglo.astype(np.float32), 0.0, 1.0)
    return torch.from_numpy(np.ascontiguousarray(arreglo.transpose(2, 0, 1)))


def lote_a_tensor(imagenes) -> torch.Tensor:
    """Varias skins -> tensor `(N, 4, 64, 64)` float32 en 0-1."""
    return torch.stack([imagen_a_tensor(i) for i in imagenes])


def tensor_a_imagenes(tensor: torch.Tensor) -> list[np.ndarray]:
    """Tensor `(N, 4, 64, 64)` o `(4, 64, 64)` en 0-1 -> lista de skins uint8 HWC."""
    datos = tensor.detach().float().clamp(0.0, 1.0).cpu()
    if datos.dim() == 3:
        datos = datos.unsqueeze(0)
    arreglo = (datos.permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)
    return [arreglo[i] for i in range(arreglo.shape[0])]


def tensor_a_imagen(tensor: torch.Tensor) -> np.ndarray:
    """Igual que `tensor_a_imagenes`, para una sola skin."""
    return tensor_a_imagenes(tensor)[0]


def condiciones_a_tensor(condiciones) -> torch.Tensor:
    """Condiciones (array, lista de arrays o tensor) -> tensor `(N, 4)` float32."""
    if isinstance(condiciones, torch.Tensor):
        tensor = condiciones.detach().float()
    else:
        tensor = torch.as_tensor(np.asarray(condiciones, dtype=np.float32))
    if tensor.dim() == 1:
        tensor = tensor.unsqueeze(0)
    if tensor.shape[1] != config.DIM_CONDICION:
        raise ValueError(f"la condicion tiene que ser de {config.DIM_CONDICION} valores")
    return tensor


# ---------------------------------------------------------------------------
# Generar, reconstruir e interpolar (paso 4 y la app)
# ---------------------------------------------------------------------------


def muestrear_z(
    cantidad: int,
    dim_latente: int = config.DIM_LATENTE,
    semilla: int | None = None,
    dispositivo: torch.device | str = "cpu",
) -> torch.Tensor:
    """`z ~ N(0, I)` de forma `(cantidad, dim_latente)`.

    Con `semilla` usa un generador propio en vez de tocar el estado global de
    torch: asi la app puede repetir una skin por su semilla sin alterar el resto.
    """
    if semilla is None:
        return torch.randn(cantidad, dim_latente, device=dispositivo)
    generador = torch.Generator(device="cpu").manual_seed(int(semilla))
    return torch.randn(cantidad, dim_latente, generator=generador).to(dispositivo)


@torch.no_grad()
def generar(
    modelo: CVAE,
    condiciones,
    z: torch.Tensor | None = None,
    semilla: int | None = None,
) -> torch.Tensor:
    """Genera skins con la condicion pedida: `(N, 4, 64, 64)` float en 0-1.

    Devuelve la salida cruda del decoder. El posprocesamiento (alfa binarizado,
    bloque slim) es de `skin_utils.posprocesar`, para que el paso 4 pueda medir las
    dos cosas: lo que produce el modelo y lo que ve el usuario.
    """
    modelo.eval()
    c = condiciones_a_tensor(condiciones).to(_dispositivo_de(modelo))
    if z is None:
        z = muestrear_z(c.shape[0], modelo.dim_latente, semilla, _dispositivo_de(modelo))
    z = z.to(_dispositivo_de(modelo))
    if z.shape[0] != c.shape[0]:
        raise ValueError(f"z trae {z.shape[0]} filas y la condicion {c.shape[0]}")
    return modelo.decoder(z, c)


@torch.no_grad()
def reconstruir(
    modelo: CVAE, x: torch.Tensor, condiciones=None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reconstruye skins y devuelve `(reconstruccion, mu)`.

    Usa `mu` y no una muestra de la posterior: una reconstruccion tiene que ser
    reproducible. Si se pasa `condiciones`, decodifica con esa condicion en vez de
    la de la skin --es lo que hace la app para pasar una skin a slim o recolorearla
    manteniendo su latente--.
    """
    modelo.eval()
    dispositivo = _dispositivo_de(modelo)
    x = x.to(dispositivo).float()
    if x.dim() == 3:
        x = x.unsqueeze(0)

    c_origen = _condicion_de_las_imagenes(x).to(dispositivo)
    mu, _ = modelo.encoder(x, c_origen)
    c_destino = c_origen if condiciones is None else condiciones_a_tensor(condiciones).to(dispositivo)
    return modelo.decoder(mu, c_destino), mu


@torch.no_grad()
def interpolar(
    modelo: CVAE,
    z0: torch.Tensor,
    c0: torch.Tensor,
    z1: torch.Tensor,
    c1: torch.Tensor,
    pasos: int = config.N_PASOS_INTERPOLACION,
) -> torch.Tensor:
    """Interpola linealmente latente Y condicion, y devuelve `(pasos, 4, 64, 64)`.

    Las dos cosas a la vez: si se interpolara solo `z`, el color medio y el tipo de
    brazos saltarian de golpe en el medio de la secuencia.
    """
    if pasos < 2:
        raise ValueError("hacen falta al menos 2 pasos")
    modelo.eval()
    dispositivo = _dispositivo_de(modelo)
    z0, z1 = z0.reshape(1, -1).to(dispositivo), z1.reshape(1, -1).to(dispositivo)
    c0 = condiciones_a_tensor(c0).to(dispositivo)
    c1 = condiciones_a_tensor(c1).to(dispositivo)

    pesos = torch.linspace(0.0, 1.0, pasos, device=dispositivo).view(-1, 1)
    z = z0 * (1.0 - pesos) + z1 * pesos
    c = c0 * (1.0 - pesos) + c1 * pesos
    return modelo.decoder(z, c)


def _dispositivo_de(modelo: nn.Module) -> torch.device:
    return next(modelo.parameters()).device


def _condicion_de_las_imagenes(x: torch.Tensor) -> torch.Tensor:
    """Calcula la condicion de un lote de tensores, con la regla de `skin_utils`.

    Importa `skin_utils` adentro para no crear un import circular en la copia de
    `prod/utils.py`, donde las dos mitades viven en el mismo archivo.
    """
    import skin_utils

    imagenes = tensor_a_imagenes(x)
    return torch.stack([torch.from_numpy(skin_utils.condicion(i)) for i in imagenes])


# ---------------------------------------------------------------------------
# Exportacion y carga del modelo (paso 5 y la app)
# ---------------------------------------------------------------------------

#: Version del formato de `modelo.pth`. Si cambia la estructura del diccionario,
#: subirla, para que la app pueda rechazar un archivo viejo con un mensaje claro.
FORMATO_MODELO = 1


def diccionario_exportacion(
    modelo: CVAE, metricas: dict | None = None, extra: dict | None = None
) -> dict:
    """Arma el diccionario que escribe el paso 5 en `prod/modelo.pth`.

    Solo tipos simples (tensores, numeros, strings, listas y diccionarios) para que
    la app lo cargue con `weights_only=True` sin bajar ninguna guarda. Incluye los
    parametros de preprocesamiento --la regla de `is_slim` y los umbrales de alfa--
    porque la app tiene que posprocesar con exactamente los mismos numeros con los
    que se entreno, y las versiones de torch, que son el pin autoritativo de
    `prod/requirements.txt`.
    """
    import torchvision

    return {
        "formato": FORMATO_MODELO,
        "state_dict": {k: v.cpu() for k, v in modelo.state_dict().items()},
        "arquitectura": "cvae-resnet18-convtranspose",
        "dim_latente": int(modelo.dim_latente),
        "dim_condicion": int(modelo.dim_condicion),
        "campos_condicion": list(config.CAMPOS_CONDICION),
        "canales_decoder": list(modelo.decoder.canales),
        "quitar_maxpool": bool(modelo.quitar_maxpool),
        "preprocesamiento": {
            "alto": config.ALTO,
            "ancho": config.ANCHO,
            "canales": config.CANALES,
            "bloque_slim": list(config.BLOQUE_SLIM),
            "umbral_alfa_slim": config.UMBRAL_ALFA_SLIM,
            "umbral_alfa_binario": config.UMBRAL_ALFA_BINARIO,
            "media_imagenet": list(config.MEDIA_IMAGENET),
            "desvio_imagenet": list(config.DESVIO_IMAGENET),
        },
        "metricas": metricas or {},
        # str() a proposito: torch.__version__ es un TorchVersion, y weights_only=True
        # rechaza cualquier clase que no sea un tipo basico.
        "versiones": {"torch": str(torch.__version__), "torchvision": str(torchvision.__version__)},
        "extra": extra or {},
    }


def cargar_checkpoint(
    ruta: Path | str,
    dispositivo: torch.device | str = "cpu",
) -> dict:
    """Carga un checkpoint del paso 3 (`mejor.pt`) con la guarda `weights_only` puesta.

    Permite explicitamente `TorchVersion` porque los checkpoints anteriores al
    4-dic-2026 guardaron `torch.__version__` sin pasarlo por `str()`, y el
    unpickler seguro rechaza cualquier clase que no este en su lista. Es una clase
    que hereda de `str`, asi que admitirla no baja la guarda de verdad: sigue
    siendo imposible que el archivo ejecute codigo arbitrario al cargarse. Los
    checkpoints nuevos no la necesitan, pero no cuesta nada seguir leyendo los viejos.
    """
    from torch.torch_version import TorchVersion

    torch.serialization.add_safe_globals([TorchVersion])
    datos = torch.load(Path(ruta), map_location=dispositivo, weights_only=True)
    faltan = {"state_dict", "dim_latente", "dim_condicion", "quitar_maxpool"} - set(datos)
    if faltan:
        raise ValueError(f"{Path(ruta).name} no parece un checkpoint del paso 3: falta {sorted(faltan)}")
    return datos


def modelo_del_checkpoint(
    datos: dict,
    dispositivo: torch.device | str = "cpu",
) -> CVAE:
    """Reconstruye el CVAE de un checkpoint y le carga los pesos, en modo `eval`."""
    modelo = CVAE(
        dim_latente=int(datos["dim_latente"]),
        dim_condicion=int(datos["dim_condicion"]),
        preentrenado=False,
        quitar_maxpool=bool(datos["quitar_maxpool"]),
        canales_decoder=tuple(datos["canales_decoder"]),
    )
    modelo.load_state_dict(datos["state_dict"])
    modelo.to(dispositivo).eval()
    return modelo


def cargar_modelo(
    ruta: Path | str = config.RUTA_MODELO_EXPORTADO,
    dispositivo: torch.device | str = "cpu",
) -> tuple[CVAE, dict]:
    """Carga `modelo.pth` y devuelve `(modelo en eval, metadatos)`.

    Construye la red con `preentrenado=False` y le pone los pesos del archivo: la
    app no descarga nada de internet al arrancar (AGENTS.md, seccion 7).
    """
    datos = torch.load(Path(ruta), map_location=dispositivo, weights_only=True)
    if datos.get("formato") != FORMATO_MODELO:
        raise ValueError(
            f"modelo.pth es del formato {datos.get('formato')!r} y este codigo espera "
            f"{FORMATO_MODELO}: hay que volver a correr el paso 5"
        )
    modelo = CVAE(
        dim_latente=int(datos["dim_latente"]),
        dim_condicion=int(datos["dim_condicion"]),
        preentrenado=False,
        quitar_maxpool=bool(datos["quitar_maxpool"]),
        canales_decoder=tuple(datos["canales_decoder"]),
    )
    modelo.load_state_dict(datos["state_dict"])
    modelo.to(dispositivo).eval()
    return modelo, {k: v for k, v in datos.items() if k != "state_dict"}
