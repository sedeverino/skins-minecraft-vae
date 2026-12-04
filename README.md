# Generador de skins de Minecraft con un VAE condicional

Trabajo Práctico Integrador de **Redes Neuronales Profundas**, Ingeniería en Sistemas de
Información, UTN Facultad Regional Mendoza.

## Objetivo

Generar **skins de Minecraft** —imágenes de 64x64 píxeles RGBA donde cada región del atlas tiene un
significado fijo (cabeza, torso, brazos, piernas)— con un **autoencoder variacional condicional
(CVAE)**, y exponerlo en una app web.

El modelo aprende a comprimir las skins en un espacio latente de 128 dimensiones y a reconstruirlas,
y la **condición** permite controlar qué se genera: el tipo de brazos (*classic* o *slim*) y el color
medio de la skin.

```
skin 64x64 RGBA ──► encoder ResNet18 (fine-tuning) ──┐
condición c ─────────────────────────────────────────┴─► mu, logvar ──► z (128)
c = [is_slim, color medio R, G, B]                                        │
                                                                          ▼
                                       skin generada 64x64 RGBA ◄── decoder (ConvT) ◄── [z, c]
```

El **encoder** es una **ResNet18 preentrenada en ImageNet y ajustada** (*fine-tuning*), con `conv1`
adaptada a 4 canales para aprovechar el canal alfa; el **decoder** es propio, a base de convoluciones
transpuestas. Se entrena en **PyTorch** sobre un subconjunto de 30.000 skins únicas del dataset
público [`javi22/minecraft-skins`](https://huggingface.co/datasets/javi22/minecraft-skins).

La app, en **Streamlit**, ofrece tres cosas: **generar** skins con la condición que se pida,
**interpolar** entre dos de ellas, y **subir** una skin para reconstruirla y cambiarle la condición
manteniendo su latente. Cada skin se puede descargar como el PNG real de 64x64, usable en el juego.

## Estructura del repositorio

```
dev/        Fuente de verdad. Los 5 pasos del pipeline, cada uno un script .py en formato
            percent (01_download_and_extract.py ... 05_export_model.py), más los módulos
            compartidos sin número (config.py, skin_utils.py, model_utils.py).
notebooks/  Un notebook (.ipynb) por cada script de dev/, generado con jupytext y guardado
            limpio, sin outputs. Es lo que se abre en Colab. Nunca se edita a mano.
prod/       App de Streamlit desplegable. Es lo único que necesita el deploy.
docs/       Plan del proyecto, el generador de PDF con su hoja de estilo, y la documentación
            de cada paso.
data/       Todo lo que genera el pipeline: crudos, skins extraídas, tensores, checkpoints y
            resultados. No se versiona: se regenera corriendo el pipeline.
```

La cátedra pide la estructura `data/` + `dev/` + `prod/`. Las dos carpetas de más son
**`notebooks/`** y **`docs/`**: la consigna ubica los notebooks de desarrollo dentro de `dev/`, pero
acá `dev/` guarda el código fuente y los notebooks se generan desde ahí, así que viven aparte.

El pipeline es de cinco pasos, en orden estricto —cada uno consume lo que produjo el anterior— y se
corre desde `dev/`:

| Paso | Script | Consume | Produce |
|---|---|---|---|
| 1 | `01_download_and_extract.py` | `javi22/minecraft-skins` en Hugging Face | `data/raw/`, `data/skins/` |
| 2 | `02_preprocess_and_dataset.py` | `data/skins/` | `data/processed/` |
| 3 | `03_train.py` | `data/processed/` | `data/checkpoints/` |
| 4 | `04_evaluate_model.py` | `data/checkpoints/`, `data/processed/` | `data/results/` |
| 5 | `05_export_model.py` | `data/checkpoints/` | `prod/modelo.pth` |

## Más documentación

- **[`AGENTS.md`](AGENTS.md)** — cómo se trabaja sobre este repo y qué no hay que romper: stack,
  decisiones técnicas, pipeline, flujo de trabajo y convenciones.
- **[`docs/plan-proyecto.md`](docs/plan-proyecto.md)** — el plan por etapa, con los requisitos de la
  cátedra y su estado.
