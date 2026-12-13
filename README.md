

# News Topic Classification (DSC311)

## 1. Project Title
News Topic Classification with Pretrained Transformers (AG News)

## 2. Project Description
The goal is to classify news articles into 4 topics: World, Sports, Business and Sci/Tech.
We compare a classical baseline (TF-IDF + Logistic Regression) with 5 pretrained Hugging Face models, all fine-tuned on the same data split:
RoBERTa-base, BERT-base, ELECTRA-small, DistilBERT and MiniLM .
We evaluate with accuracy, precision, recall, macro F1 and a confusion matrix, and we also report model size and inference time.
Explainability is done with LIME.

## 3. Dataset Source
- Dataset: AG News, loaded from Hugging Face: https://huggingface.co/datasets/fancyzhx/ag_news
- Classes: World, Sports, Business, Sci/Tech.
- We use a documented subset so training fits on Google Colab: 6000 train, 1000 validation and 1500 test articles.
- The training and validation samples come from the official train split. The test samples come from the official test split.
- The split was created once in notebook 01 and saved as CSV files in `data/`. All models use these same files.
- Random seed: 42.

## 4. Setup Instructions
1. Open the notebooks in Google Colab (File > Upload notebook). A GPU is used for the transformer models (Runtime > Change runtime type > GPU).
2. Install the dependencies. Colab already has most of them. For a local setup run:
   `pip install -r requirements.txt`
3. The notebooks use the `datasets`, `transformers`, `scikit-learn` and `lime` libraries.

## 5. How to Run Notebooks
1. Run `notebooks/01_data_and_baseline.ipynb` first. It loads the data, runs the EDA and preprocessing, saves `train.csv`, `val.csv` and `test.csv`, trains the baseline and saves `baseline.json`.
2. For each model notebook (DistilBERT, BERT-base, RoBERTa, MiniLM, ELECTRA-small): upload the three CSV files when asked, run all cells, and download the results JSON file at the end.
3. Run `notebooks/COMPARISON.ipynb`: upload the baseline JSON and the five model JSON files, and run all cells. It builds the comparison table and the charts.

Same setup for all models (fair comparison):
- Same train/validation/test split.
- Seed 42.
- Training budget: 1 epoch, batch size 32, max length 64.
- The test set is used only for the final evaluation.
- Learning rate differs per model: RoBERTa, BERT-base, DistilBERT 2e-5; MiniLM 5e-5; ELECTRA-small 1e-4. These are common default values and were not tuned.
- Hyperparameter tuning was done for the baseline only: the C value of Logistic Regression was chosen on the validation set.
- Device: Google Colab GPU [T4 GPU]

## 6. Model Results
Results on the 1500-sample test set (macro F1 is the main metric):

- RoBERTa-base: accuracy 0.9013, macro F1 0.9014. It is the best model and the largest one (about 499 MB).
- BERT-base: accuracy 0.8940, macro F1 0.8940, about 438 MB.
- ELECTRA-small: accuracy 0.8893, macro F1 0.8895, about 54 MB.
- DistilBERT: accuracy 0.8880, macro F1 0.8878, about 268 MB.
- TF-IDF + Logistic Regression (baseline): accuracy 0.8847, macro F1 0.8839, 3.7 MB. The best C (10) was chosen on the validation set.
- MiniLM: accuracy 0.8827, macro F1 0.8826, about 133 MB.

All models reach a similar score. The gap between the best and the lowest macro F1 is about 0.02.

## 7. Comparison Table


| Model | Accuracy | Precision | Recall | Macro F1 | Params (M) | Size (MB) | Train time (s) | Inference (ms/sample) |
|---|---|---|---|---|---|---|---|---|
| RoBERTa-base | 0.9013 | 0.9032 | 0.9027 | 0.9014 | 124.6487 | 498.5948 | 22.7794 | 49.1255 |
| BERT-base | 0.8940 | 0.8962 | 0.8953 | 0.8940 | 109.4853 | 437.9413 | 21.4244 | 13.5130 |
| ELECTRA-small | 0.8893 | 0.8903 | 0.8902 | 0.8895 | 13.5498 | 54.1993 | 28.1108 | 13.4684 |
| DistilBERT | 0.8880 | 0.8900 | 0.8892 | 0.8878 | 66.9565 | 267.8262 | 25.0044 | 14.0948 |
| TF-IDF + LogReg (baseline) | 0.8847 | 0.8836 | 0.8849 | 0.8839 | - | 3.6780 | 9.3745 | 0.0787 |
| MiniLM | 0.8827 | 0.8836 | 0.8837 | 0.8826 | 33.3615 | 133.4462 | 13.9113 | 13.5542 |


## 8. Performance Graphs


![Comparison charts](docs/comparison_table.png)
![Comparison charts](docs/Accuracy_VS_size.png)
![Comparison charts](docs/performance_graph.png)
![Baseline confusion matrix](docs/confusion_matrix_baseline.png)
![RoBERTa confusion matrix](docs/roberta_confusion_matrix.png)

Comparison summary: accuracy is similar across models, so size and speed decide which one to use. RoBERTa gives the best F1 but is the largest. ELECTRA-small has the best size/score balance among the transformers. The TF-IDF baseline is tiny and fast with a close F1.

## 9. Explainability Examples
We used LIME on RoBERTa-base for one correctly classified article and one wrongly classified article. LIME shows which words pushed the prediction toward a class.
### LIME Explanation (Roberta)
![LIME explanations for RoBERTa-base: correct example (top) and wrong example (bottom)](docs/Roberta_Lime.jpeg)

**Correct example (true: Sports, predicted: Sports).** The model gave 0.94 probability to Sports. LIME shows that the words "cricket" (0.49), "Australia" (0.25) and "series" (0.20) pushed the prediction most strongly toward Sports. These are clear sports words, so the model is right for the right reason. Only a few neutral words such as "month" and "own" pushed slightly against Sports (about 0.10 each).

**Wrong example (true: World, predicted: Business).** The model gave 0.49 to Business and 0.42 to World, so it was not confident. This is a news article about China's inflation, which sits between World and Business. Words like "October", "rate", "sharply" and "economy" pushed the prediction toward Business (0.05 to 0.09 each). The word "AFP" (a news agency name) pushed against Business with weight 0.30, but it was not enough. The mistake is understandable because the topic is economic news, and the model relied on many small economic words.

### LIME Explanation (DistilBERT)

![DistilBERT LIME](docs/Distilbirt%20Lime.png)

**Example 1: correct prediction (Sports)**
- The model predicted Sports with probability 0.86.
- Sport words such as "cricket", "series", and "test" pushed the prediction toward Sports.
- The model used the right clues.

**Example 2: wrong prediction (World predicted as Business)**
- The true class is World, but the model predicted Business with probability 0.65.
- Economy words such as "inflation", "prices", and "rate" pushed the prediction toward Business.
- The article is about China's economy, so the topic overlaps with Business. This explains the error.


## 10. Team Roles
 name | id | role
1.Rawan Mohamed Khairy|931240134|

2.Shrouk Farhan Gomaa|931240172|

3.Rawan Mohamed Mostafa|931260198|

4.Sama Essam Ewis|931240162|

5.Omar Mohamed Mostafa|931240240|
## Saved Models links
1.DistelBert:(https://drive.google.com/drive/folders/1NeEEmxDm31Ja4WTLjk1-0ATW4acGtsZC?usp=drive_link)

2.electra:(https://drive.google.com/drive/folders/1Tc_Yi4-FaJs83Y_bB5og4-ReEGktpwJ3?usp=sharing)

3.roberta:(https://drive.google.com/drive/folders/1SlW2WG-wXK8czeT_r0bO06NS0K2pYJvG?usp=sharing)

4.Bert:(https://drive.google.com/drive/folders/1stgDMmvcMdfk2BWUcrBPUbQI9ckKb8Cy?usp=sharing)

5.MiniLM:(https://drive.google.com/drive/folders/1_JcgAq0GHtMY0wuJari6k80bAfoHD8fY?usp=sharing)


## 11. Bonus: FastAPI Service

A small FastAPI service serves the trained models for single-article
prediction. The code is in `app.py` and the page in `index.html`.

- `GET /` returns the demo page.
- `GET /health` returns the service status and the loaded models.
- `POST /predict` takes JSON `{"text": "...", "model_name": "roberta"}` and
  returns `{"model", "label", "confidence", "latency_ms"}`.
- `model_name` is one of `roberta`, `bert`, `distilbert`, `electra`,
  `minilm`. The default is `roberta`, the best model in section 6.

How to run it:

1. Download the model folders from the Drive links above.
2. Put each one inside a `models/` folder at the repo root, named
   `models/roberta`, `models/bert`, `models/distilbert`, `models/electra`,
   `models/minilm`.
3. `pip install -r requirements.txt` (this installs fastapi and uvicorn).
4. `uvicorn app:app --host 0.0.0.0 --port 8000`
5. Open `http://127.0.0.1:8000`.

Example request:

```

curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Apple shares rose after the company reported record profit.", "model_name": "roberta"}'
```

Example response:

```json
{"model": "roberta", "label": "Business", "confidence": 0.5391, "latency_ms": 238.0}
```

The first request for a model is slower because the weights are loaded then.


![Demo](docs/prediction%20example%20on%20business%20text.png)



## 12.Bonus: Quantization

The best model (RoBERTa-base) was also converted to 8-bit integers with PyTorch dynamic quantization (torch.ao.quantization.quantize_dynamic on the Linear layers). The weights are not retrained: the same trained model is converted and then evaluated on the same 1500 test articles.

| Model | Size (MB) | Accuracy | Macro F1 | CPU latency (ms/sample) |
|---|---|---|---|---|
| RoBERTa-base fp32 | 498.66 | 0.9013 | 0.9014 | 160.01 |
| RoBERTa-base int8 (dynamic) | 242.14 | 0.8973 | 0.8974 | 191.17 |

The script that produces these numbers is bonus_quantize.py and it prints them as JSON. Latency is measured on CPU with batch size 1, because dynamic quantization speeds up CPU inference and is not used on the GPU. These milliseconds are therefore not comparable with the GPU numbers in section 7.

What the numbers show: quantization halved the model size (498.66 to 242.14 MB) at a cost of 0.4 accuracy points (0.9013 to 0.8973). CPU latency did not improve on this machine (160.01 to 191.17 ms per sample). Dynamic quantization converts only the Linear layers, so the embeddings and attention stay in fp32 and the per-layer quantize and dequantize overhead dominates for 64-token inputs on a shared CPU. A static quantization setup with calibration would be needed to see a speed gain here.






