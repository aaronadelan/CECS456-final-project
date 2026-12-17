# CECS456 Final Project
The objective is to use the FER-2013 dataset to classify facial expressions into seven emotion classes from 48x48 grayscale images.  

## FER-2013 Dataset  
The dataset used in this project is the FER-2013 from kaggle.com.  
https://www.kaggle.com/datasets/msambare/fer2013  

The dataset is automatically downloaded using KaggleHub if it is not already present.

## Installing dependencies (Requires Python 3.9+) 
To install the required Python dependencies, run the following command in the root directory of the repository.
```bash
pip install -r requirements.txt
```  

## Get the class distribution figure
Run the following command:
```bash
python eda.py
```  

## How to train the model
To train the baseline model, run:  
```bash
python train.py --epochs 20 --batch_size 64 --lr 0.001 --seed 0
```  
To train the model without data augmentation:
```bash
python train.py --epochs 20 --batch_size 64 --lr 0.001 --seed 0 --no-augment
```  

Both configurations use the Adam optimizer and cross-entropy loss without batch normalization or class weighting.  

The model parameters from the epoch with the highest validation accuracy are automatically saved in the corresponding folder under `results/`.  


## How to evaluate the model
The saved model parameters and experimental configurations for the baseline and no-augmentation models are provided in the `results/` directory. These models can be evaluated without retraining.

To evaluate all trained models on the test set:  

```bash
python evaluate.py
```  

To evaluate only the two configurations discussed in the report:  

```bash
python evaluate.py --runs cnn_bn0_aug1_cw0_ep20 cnn_bn0_aug0_cw0_ep20
```  

The evaluation script automatically loads the saved model parameters and generates the corresponding test metrics, confusion matrices, and examples of correct and incorrect predictions.

## Results

The training and evaluation scripts save the following files in each configuration's results folder:  

- `best_model.pt` - Saved model parameters
- `config.json` - Experimental settings
- `history.json` - Training and validation history
- `curves.png` - Loss and accuracy graphs
- `test_metrics.json` - Test accuracy and macro-F1 scores
- `classification_report.txt` - Per-class classification metrics
- `confusion_matrix.png` - Confusion matrix visualization
- `confusion_matrix.csv` - Confusion matrix values
- `examples.png` - Examples of correct and incorrect predictions

A comparison of the evaluated configurations is saved in `results/comparison.csv`.  


## Contributions and Citations
This project was worked on individually by Aaron Adelantar. All implementation, experimentation, and analysis were performed independently.

The custom CNN architecture was inspired by Professor Wenlu Zhang's Fall 2026 PyTorch demonstration (demo_cnn_pytorch.ipynb) and modified for facial expression recognition.
