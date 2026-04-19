# DKERC

Source code for paper "DKERC: A Signed and Entropy-driven Dynamic Knowledge
Selection Framework for Emotion Recognition in Conversation"

## Requirements

The code has been tested under Python 3.8, with the following packages installed (along with their dependencies):

- torch 2.3.0+cu121
- transformers 4.40.2
- tqdm 4.67.1
- gensim 4.3.2
- dgl 2.0.0+cu121
- fuzzywuzzy 0.18.0
- nltk 3.8.1
- scikit-learn 1.3.2
- numpy 1.24.1
- pandas 2.0.3


## Files in the folder

- **/data:** Contains both the MELD and EmoryNLP datasets.
- **/glove:**  Includes GloVe embedding files.
- **/roberta_large:** Stores the pretrained RoBERTa model from HuggingFace.
- **configs.py:** Defines the model's hyperparameters.
- **dataloader_10.py:** Handles data loading and preprocessing.
- **model_dd.py:** Contains the definition of the model architecture.
- **train_dd.py:** Implements model training and evaluation using distributed data parallelism.


### ERC Task

**train and test DKERC on MELD dataset by**

```
# train and test DKERC.
python train_dd.py --data_type meld
```




