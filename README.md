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

## La app

```bash
pip install -r prod/requirements.txt     # Python 3.11 o 3.12
streamlit run prod/app.py
```

Corre en CPU y no descarga nada de internet: el encoder se construye con `weights=None` y los pesos
salen de `prod/modelo.pth`. Ver **[`prod/README.md`](prod/README.md)** para el detalle.

**Desplegada en:** <https://skins-minecraft-vae-redes-neuronales-utn-frm.streamlit.app/>

## Resultados

Medidos una sola vez sobre el conjunto de prueba (2.987 skins) y 2.000 skins generadas, con el
modelo que se exporta a `prod/` (E2′ `finetune_f2_largo`, epoch 49):

| | |
|---|---|
| Fidelidad de `is_slim` | accuracy **0,999** · F1 macro **0,999** · MCC **0,998** |
| Error del color medio | 12,7 de 255 |
| RMSE de reconstrucción | 36,1 de 255 |
| Pérdida de prueba (β = 1) | 394,9 — contra 399,1 en validación, sin sobreajuste |

Se corrieron cuatro entrenamientos comparables. **El fine-tuning aporta mucho sobre dejar el encoder
congelado** (438,3 contra 682,6 de pérdida de validación, y 399,1 alargando la fase 2), que es lo
que el trabajo tenía que demostrar. Pero el resultado completo es más interesante: **el mismo modelo
entrenado desde cero reconstruye mejor** (365,9), aunque **respeta peor la condición de color** (21,3
contra 12,7 de error). El detalle está en los resúmenes de los pasos 3 y 4.

## Más documentación

- **[`AGENTS.md`](AGENTS.md)** — cómo se trabaja sobre este repo y qué no hay que romper: stack,
  decisiones técnicas, pipeline, flujo de trabajo y convenciones.
- **[`docs/plan-proyecto.md`](docs/plan-proyecto.md)** — el plan por etapa, con los requisitos de la
  cátedra y su estado.
