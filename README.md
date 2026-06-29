# HMSE-TENet

## Introduction 

This paper proposes a hierarchical multi-scale topology-enhanced network (HMS-TENet).In this network, the topological relationships between EEG channels are investigated by means of a topological self-aware attention module, and the attention weights are generated from the topological relationships.Then the EEG and EOG features are fused in the split-band fusion module, in which it combines the split-band fusion fusion method proposed in this paper to fuse the features of EOG with the features of different frequency bands of EEG respectively.For fusing features, more effective features are obtained by using different scales of receptive fields and sampling sizes on hierarchical multiscale modules.Finally, the final feature extraction is performed in the residual network module then selected to perform classification and regression tasks.
![img.png](img.png)
## Requirements
In this folder path, use the CMD command to the terminal, (if it is a virtual environment, please switch first), and then execute the following code to install the dependency package.
```
pip install -r requirements.txt
```
It contains the following five packages.

* numpy==1.26.2
* python==3.9.18
* scipy==1.7.3
* torch==1.8.2

## File and folder contents

* **model.network** : Contains the definition of the network structure of the HMS-TENet network

## SEED-VIG reproduction commands

This branch keeps the original HMS-TENet structure and adds the minimum code needed to reproduce it on the local SEED-VIG EEG+EOG classification task.

Run a one-batch smoke test:

```bash
conda run -n torch python experiments/train_original_hmstenet.py --data-root ..\data\SEED-VIG --epochs 1 --batch-size 2 --max-batches 1 --eval-max-batches 1 --fold 0 --run-dir runs\hmstenet_original_smoke --device cpu
```

Run fold 0 on GPU:

```bash
conda run -n torch python experiments/train_original_hmstenet.py --data-root ..\data\SEED-VIG --epochs 20 --batch-size 16 --fold 0 --run-dir runs\hmstenet_original_f0 --tensorboard --early-stopping-patience 5 --early-stopping-min-delta 0.0001 --device cuda
```

Summarize five folds after `f0` to `f4` finish:

```bash
conda run -n torch python experiments/summarize_folds.py --run-root runs --prefix hmstenet_original_f --folds 0 1 2 3 4
```



