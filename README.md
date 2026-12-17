# CECS456-final-project
Use the FER-2013 dataset to classify facial expressions into seven emotion classes from 48x48 grayscale images.  

## FER-2013 Dataset  
The dataset used in this project is the FER-2013 from kaggle.com.  
https://www.kaggle.com/datasets/msambare/fer2013  

The dataset is automatically downloaded using KaggleHub if it is not already present.

## Downloading dependencies  
To download the required Python dependencies, run the followin commands in the root directory of the repository.:
```bash
pip install -r requirements.txt
```  

## How to train the model
To train the baseline model, run:  
```bash
python train.py --epochs 20 --batch_size 64 --lr 0.001 --seed 0
```  
To train the model without data augmentation
```bash
python train.py --epochs 20 --batch_size 64 --lr 0.001 --seed 0 --no-augment
```  

Both configurations use the Adam optimizer and cross-entropy loss without batch normalization or class weighting.  

The model parameters from the epoch with the highest validation accuracy are automatically saved in the corresponding folder under `results/`.  

