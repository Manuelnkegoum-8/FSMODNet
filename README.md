# FSMODNet: A Closer Look at Few-Shot Detection in Multispectral Data

[![arXiv](https://img.shields.io/badge/arXiv-2509.20905-b31b1b.svg)](https://arxiv.org/abs/2509.20905)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)
[![Journal](https://img.shields.io/badge/Journal-IVC_2026-blue.svg)](LINK_TO_IVC_PAPER_HERE)

Official implementation of **"FSMODNet: A Closer Look at Few-Shot Detection in Multispectral Data"**.

## 🔥 Updates

- [2026-01-11] FSMODNet: A Closer Look at Few-Shot Detection in Multispectral Data** has been accepted by **IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing**. [Link](https://www.google.com/url?sa=t&source=web&rct=j&opi=89978449&url=https://www.sciencedirect.com/science/article/pii/S0262885626002593&ved=2ahUKEwigkpiV-76YAxVgK_sDHVTPDGYQFnoECCQQAQ&usg=AOvVaw1pUUy5cReSxfmBiR3BM5NX)


## 📄 Introduction

<p align="center">
  <img src="figs/fsmodnet.png" alt="FSMODNet Framework Architecture" width="90%">
</p>

Few-shot multispectral object detection (FSMOD) addresses the challenge of detecting objects across visible (RGB) and thermal (IR) modalities with minimal annotated data. In this paper, we explore this complex task and introduce **FSMODNet**, a framework that leverages cross-modality feature integration to improve detection performance in low-data regimes. By effectively combining the unique strengths of visible and thermal imagery using deformable attention, FSMODNet demonstrates robust adaptability across varying illumination and environmental conditions.

## 🧩 Installation
1. Clone this repo
    ```bash
    git clone https://github.com/Manuelnkegoum-8/FSMODNet.git
    cd FSMODNet
    ```

2. Install required packages
    ```bash
    pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
    pip install natten==0.20.1+torch270cu128 -f https://whl.natten.org
    pip install -r requirements.txt
    ```
3. Compiling CUDA operators
    ```bash
    cd models/dino/ops
    python setup.py build install
    python test.py
    cd ../../..
    ```


## 📁 Datasets 

Download and place FLIR and M3FD datasets in **data/** with the expected folder structure.

### FLIR
```bash
data/FLIR/
    ├── Coco_Annotations/         
    ├── JPEGImages/
    ├── few_shot/                 
```

### M3FD
You need to put each dataset imgs in the directory according to the train.txt and val.txt.

```bash
data/M3FD/
    ├── Coco_Annotations/     
    ├── train.txt
    ├── test.txt
    ├── visible/
        ├── train/
        ├── test/
    ├── infrared/
       ├── train/
       ├── test/
    ├── few_shot/            
``` 


## 🏁 Training

### Base training
We take FLIR as example. First, create meta_learning.sh and copy the following commands to it.

```bash
dataset=flir
split=1
backbone=resnet50
exps_dir=exps
output_dir=$exps_dir/${dataset}/split${split}/${backbone}
python training.py --config configs/fsmodnet/meta_learning/${dataset}_${split}.py --output_dir $output_dir
```

Then run the command below
```bash
./meta_learning.sh
```

### Few-shot finetuning
We take FLIR as example. First, create fs.sh and copy the following commands to it.

```bash
dataset=flir
split=1
spectrum=both
backbone=resnet50
exps_dir=exps
ckpt=$exps_dir/${dataset}/split${split}/${backbone}/detector.ckpt

for shot in 5 10
do
    for seed in 1 2 3 4 5 6 7 8 9 10
    do
    output_dir=$exps_dir/${dataset}/split${split}/${backbone}/${shot}shot/seed${seed}
    python training.py  --config configs/fsmodnet/meta_learning/few_shot/${dataset}_${split}.py  --output_dir $output_dir --checkpoint $ckpt \
        --cfg-options train_data.ann_file=few_shot/seed${seed}/${shot}.json  support_data.ann_file=few_shot/seed${seed}/${shot}.json
    done
done
```
Then run the command below
```bash
./fs.sh
```

## 📊 Main Results

Performance evaluated on novel classes ($nAP_{50}$) on the **FLIR** and **M3FD** datasets across three dataset splits under 5-shot, 10-shot, and 30-shot settings.

### 1. FLIR Dataset Results

| Split | Modality | 5-shot | 10-shot | 30-shot |
| :---: | :---: | :---: | :---: | :---: |
| **Split 1** | **RGB+IR** | **30.67** | **36.56** | **49.70** |
| **Split 2** | **RGB+IR** | **27.05** | **29.76** | **42.47** |
| **Split 3** | **RGB+IR** | **32.04** | **37.20** | **46.18** |

### 2. M3FD Dataset Results

| Split | Modality | 5-shot | 10-shot | 30-shot |
| :---: | :---: | :---: | :---: | :---: |
| **Split 1** | **RGB+IR** | **29.43** | **40.11** | **47.32** |
| **Split 2** | **RGB+IR** | **37.02** | **47.22** | **52.18** |
| **Split 3** | **RGB+IR** | **25.14** | **42.71** | **48.77** |

    
## 📌 Citation
```bibtex
@article{nkegoum2026fsmodnet,
  title={Fsmodnet: A closer look at few-shot detection in multispectral data},
  author={Nkegoum, Manuel and Pham, Minh-Tan and Fromont, {\'E}lisa and Avignon, Bruno and Lef{\`e}vre, S{\'e}bastien},
  journal={Image and Vision Computing},
  pages={106152},
  year={2026},
  publisher={Elsevier}
}
```


## 👍 Acknowledgements
FSMODNet is built on previous works such as [Meta-DETR](https://github.com/ZhangGongjie/Meta-DETR),[DINO-DETR](https://github.com/IDEA-Research/DINO) and [NATTEN](https://github.com/SHI-Labs/NATTEN). We sincerely thank the authors of these foundational works for making their code and research publicly available, which greatly facilitated the development of FSMODNet.
