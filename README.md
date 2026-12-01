# Reconstrução 3D e estimativa dimensional de peças a partir de uma única imagem

Versão final do código do Trabalho de Conclusão de Curso (UFAL). A partir de **uma única foto RGB**
de uma peça, a pipeline detecta o objeto, estima a profundidade, gera uma nuvem de pontos 3D
(`.ply`) e compara as medidas obtidas com as medidas reais da peça.

Dois detectores são comparados: **YOLOv8m** e **RT-DETR-L**.

## Conteúdo da pasta

| Item | Descrição |
|------|-----------|
| [`Treinamentos.ipynb`](Treinamentos.ipynb) | Treinamento e validação dos dois detectores (executado no Kaggle, com GPU). |
| [`yolo-peca_finalConclusao.ipynb`](yolo-peca_finalConclusao.ipynb) | Pipeline de reconstrução 3D e avaliação usando o **YOLOv8**. |
| [`rt-detr_finalConclusion.ipynb`](rt-detr_finalConclusion.ipynb) | Pipeline de reconstrução 3D e avaliação usando o **RT-DETR**. |
| `bestyolo.pt` | Pesos treinados do YOLOv8m (~50 MB). |
| `bestRTDETR.pt` | Pesos treinados do RT-DETR-L (~64 MB). |
| `requirements.txt` | Dependências Python para executar os notebooks. |
| `TCC-31/` | As 8 fotos de teste usadas no experimento final. |
| `resultados/` | Tabelas e gráficos exportados com as métricas de cada detector. |

### `TCC-31/` — imagens de teste

`airpulse.jpg`, `control_2.jpg`, `fenda.jpg`, `glasses.jpg`, `key.jpg`, `motor.jpg`, `nivel.jpg`, `valve.jpg`.

### `resultados/`

```
resultados/
├── comparacao_modelos.csv          # métricas agregadas YOLO × RT-DETR lado a lado
├── YOLO/
│   ├── reconstrucoes.csv           # por imagem: caixa detectada, mediana de Z, fator k, nº de pontos, dimensões da nuvem
│   ├── erros_por_peca.csv          # por peça: medida real × medida no MeshLab, erro absoluto (cm) e percentual
│   ├── metricas.csv                # MAE, RMSE, MAPE e erro percentual médio/mediano/desvio
│   └── erros_dimensionais_por_peca.png
└── RT-DETR/
    └── (mesmos arquivos)
```

Os arquivos de `resultados/` foram gerados a partir das 8 imagens de `TCC-31/`. As colunas
`L_nuvem_cm`, `A_nuvem_cm` e `P_nuvem_cm` de `reconstrucoes.csv` são as dimensões da caixa
envolvente da nuvem inteira. Já as medidas usadas na avaliação são as feitas manualmente no
MeshLab (veja [Avaliação](#avaliação)).

## Pipeline

```
imagem (TCC-31/)
   │
   ├─► 1. Detecção da peça ........ YOLOv8 / RT-DETR → caixa de maior área
   ├─► 2. Profundidade métrica .... Depth Anything V2 Metric Indoor (Hugging Face), recortada na caixa
   │                                correção de escala: k = 0,31 m / mediana(Z da peça)
   ├─► 3. Nuvem de pontos ......... intrínsecos estimados (sensor 6,51 × 4,90 mm, focal equivalente 25 mm)
   │                                reprojeção pinhole → ply/<modelo>/<imagem>.ply
   └─► 4. Avaliação dimensional ... medidas no MeshLab × medidas reais → MAE, RMSE, MAPE
```

Os dois notebooks usam o mesmo modelo de profundidade,
`depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf`. Assim, a única diferença entre eles é o
detector.

## Treinamento (`Treinamentos.ipynb`)

Os detectores foram treinados no Kaggle num dataset próprio com 10 classes de peças automotivas
(`bandeja_polo`, `bombadagua`, `bujao_carter`, `eixo_parcial`, `fusivel_tipo_maxi`, `porta_escova`,
`rele_5terminais`, `sensor_de_temperatura`, `tensor_da_correia_dentada`, `terminal_de_direcao`).

| | YOLOv8m | RT-DETR-L |
|---|---|---|
| Pesos iniciais | `yolov8m.pt` | `rtdetr-l.pt` |
| Épocas | 40 | 50 |
| `imgsz` | 320 | 320 |
| `batch` | 8 | 4 |
| Data augmentation | mosaic 0,5 · mixup 0,3 · fliplr 0,5 · flipud 0,1 · scale 0,3 · translate 0,05 · shear 0,05 · HSV | igual |

O notebook também inclui a validação no conjunto de teste, a análise de erro de IoU, as curvas de
loss/mAP e a comparação entre ground truth e predição.

> Os caminhos desse notebook apontam para `/kaggle/input/...`. Para rodar fora do Kaggle, é preciso
> ajustar os caminhos do dataset e do `data.yaml`. **Não é necessário treinar de novo** para
> reproduzir os resultados: os pesos já estão em `bestyolo.pt` e `bestRTDETR.pt`.

## Como executar

Requisitos: Python 3.10. Funciona em CPU.

```bash
pip install -r requirements.txt
```

Versões testadas: Python 3.10.11, numpy 2.2.6, pandas 2.3.3, matplotlib 3.10.9, pillow 12.3.0,
opencv 5.0.0, torch 2.14.1, transformers 5.19.0, ultralytics 8.4.174.

> `Treinamentos.ipynb` foi feito para o Kaggle e instala as próprias dependências com `!pip install`
> nas primeiras células. O `requirements.txt` cobre os notebooks de reconstrução.

Abra um dos notebooks **a partir desta pasta** (os caminhos `TCC-31/`, `bestyolo.pt` e
`bestRTDETR.pt` são relativos) e execute todas as células em ordem:

```bash
jupyter notebook yolo-peca_finalConclusao.ipynb
jupyter notebook rt-detr_finalConclusion.ipynb
```

Na primeira execução, o modelo Depth Anything (~400 MB) é baixado automaticamente do Hugging Face.
As nuvens de pontos são salvas em `ply/YOLO/` e `ply/RT-DETR/` e podem ser abertas no
[MeshLab](https://www.meshlab.net/) para medir comprimento (L) e altura (A) da peça.

## Avaliação

As medidas obtidas no MeshLab (`medidas_meshlab`) são comparadas com as medidas reais das peças
(`medidas_ref`, em cm):

| Peça | Comprimento Horizontal real | Comprimento Vertical real |
|------|-------:|-------:|
| airpulse | 14,0 | 10,5 |
| control | 16,0 | 14,0 |
| nivel | 30,5 | 6,5 |
| valve | 12,5 | 6,0 |
| motor | 21,0 | 12,0 |
| fenda | 17,0 | 2,1 |
| key | 13,5 | 3,0 |
| glasses | 15,59 | 5,0 |

## Resultados (`resultados/comparacao_modelos.csv`)

| Métrica | YOLOv8 | RT-DETR |
|---------|-------:|--------:|
| Peças avaliadas | 5 | 7 |
| MAE comprimento (cm) | 0,99 | 1,04 |
| MAE altura (cm) | 1,48 | 0,80 |
| RMSE comprimento (cm) | 1,05 | 1,25 |
| RMSE altura (cm) | 1,68 | 1,12 |
| MAPE comprimento (%) | 5,95 | 6,27 |
| MAPE altura (%) | 15,22 | 10,43 |
| Erro percentual médio (%) | 10,59 | 8,35 |
| Erro percentual mediano (%) | 9,90 | 5,67 |
| Desvio padrão do erro (%) | 8,50 | 7,80 |
| Imagens com detecção | 5 de 8 | 7 de 8 |

O RT-DETR detectou 7 imagensm, apenas não detectando o  `control`. O YOLO não detectou `fenda`, `glasses` e `key`, por isso foi avaliado em menos peças.
