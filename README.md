# Model Comparison: Classical ML vs. DistilBERT

## AI Email Spam Detector

An end-to-end machine learning project that classifies SMS messages as HAM (legitimate) or SPAM using two approaches: a traditional machine learning pipeline and a fine-tuned DistilBERT transformer model.

The project compares both approaches, evaluates their performance, analyzes classification errors, and provides a FastAPI backend for making predictions.

Project status: Machine learning models and FastAPI backend completed. React frontend in progress.

GitHub: https://github.com/rotokpa/email-spam-detector

⸻

Table of Contents

1. Project Overview
2. Project Objectives
3. Dataset
4. Data Preparation and Exploratory Analysis
5. Machine Learning Approaches
6. Model Evaluation
7. Error Analysis
8. FastAPI Backend
9. Project Structure
10. Installation and Setup
11. Running the API
12. API Usage
13. Technology Stack
14. Current Development Status
15. Future Improvements

⸻

Project Overview

Spam messages are a common problem in digital communication. This project explores how machine learning and deep learning can identify unwanted messages while minimizing the incorrect classification of legitimate messages.

Two models were developed and evaluated:

* Classical Machine Learning: Character-level TF-IDF feature extraction combined with Logistic Regression.
* Deep Learning: Fine-tuned DistilBERT using PyTorch and Hugging Face Transformers.

Both models were evaluated using a held-out test dataset. Their results were compared using accuracy, precision, recall, F1-score, and confusion matrices.

The trained models are also integrated into a FastAPI backend through separate prediction endpoints.

Project Objectives

* Collect and prepare a real-world SMS spam dataset.
* Perform exploratory data analysis and data cleaning.
* Build a traditional machine learning baseline.
* Fine-tune a transformer-based language model.
* Compare classical machine learning with deep learning.
* Evaluate model performance using appropriate classification metrics.
* Analyze false positives and false negatives.
* Build a FastAPI backend that exposes both models through REST endpoints.
* Develop a React frontend to interact with the prediction API.

Dataset

The project uses the SMS Spam Collection Dataset from the UCI Machine Learning Repository.

Dataset source: https://archive.ics.uci.edu/dataset/228/sms+spam+collection

The dataset contains SMS messages classified into two categories:

Label	Description
Ham	Legitimate messages
Spam	Unwanted or unsolicited messages

Dataset distribution

The original dataset contained 5,572 messages.

Category	Count	Percentage
Ham	4,825	86.59%
Spam	747	13.41%
Total	5,572	100%

During data cleaning, 403 duplicate messages were identified and removed.

The resulting cleaned dataset contained 5,169 unique messages.

Data Preparation and Exploratory Analysis

The data preparation process included:

* Inspecting the dataset structure and column names.
* Checking for missing values.
* Examining the distribution of ham and spam messages.
* Identifying and removing duplicate messages.
* Converting categorical labels into numerical values.
* Splitting the cleaned dataset into training, validation, and test sets.

Label encoding

The target labels were converted into numerical values:

* ham = 0
* spam = 1

Dataset splitting

The cleaned dataset was divided into three subsets:

Dataset	Number of messages
Training	3,618
Validation	775
Testing	776
Total	5,169

The class distribution was maintained across the three subsets to preserve the original imbalance between ham and spam messages.

Machine Learning Approaches

1. Classical Machine Learning — TF-IDF and Logistic Regression

The first approach uses a traditional machine learning pipeline.

Feature extraction: Character-level TF-IDF.

Character n-grams from 3 to 5 characters were used to represent messages as numerical feature vectors.

Character-level features can capture useful patterns in message text, including unusual spelling, short promotional expressions, and variations in words.

Classifier: Logistic Regression.

Class weighting was used to account for the imbalance between ham and spam messages.

The classification threshold was selected using validation data rather than relying exclusively on the default threshold.

2. Deep Learning — DistilBERT

The second approach uses distilbert-base-uncased, a pretrained transformer model fine-tuned for binary text classification.

Implementation:

* PyTorch
* Hugging Face Transformers
* DistilBERT
* AutoModelForSequenceClassification
* DataCollatorWithPadding

The model was fine-tuned on the cleaned SMS dataset.

Training configuration:

Parameter	Value
Base model	distilbert-base-uncased
Number of classes	2
Maximum sequence length	128
Batch size	16
Learning rate	2e-5
Weight decay	0.01
Epochs	3
Optimizer	AdamW

The best model checkpoint was selected using validation F1-score.

Model Evaluation

Both models were evaluated on the same cleaned test dataset containing 776 messages.

Test performance comparison

Metric	Classical ML	DistilBERT
Accuracy	98.84%	99.36%
Precision	97.85%	100.00%
Recall	92.86%	94.90%
F1-score	95.29%	97.38%

Confusion matrices

Classical Machine Learning

	Predicted Ham	Predicted Spam
Actual Ham	676	2
Actual Spam	7	91

DistilBERT

	Predicted Ham	Predicted Spam
Actual Ham	678	0
Actual Spam	5	93

Evaluation findings

DistilBERT achieved the stronger overall test performance.

It achieved:

* 99.36% accuracy.
* 100% precision.
* 94.90% recall.
* 97.38% F1-score.
* Zero false positives on the test set.

The classical model also performed strongly, with 98.84% accuracy and a 95.29% F1-score.

The results demonstrate that both approaches can classify SMS messages effectively, while the transformer model achieved better results on this test dataset.

Error Analysis

Model evaluation was followed by an examination of incorrectly classified messages.

The purpose was to understand where the models struggled rather than relying on evaluation metrics alone.

The analysis considered:

* False positives: legitimate messages classified as spam.
* False negatives: spam messages classified as legitimate.
* Message length and token length.
* The wording and context of misclassified messages.

Some spam messages resemble ordinary conversations, notifications, or promotional messages. This can make them difficult to distinguish from legitimate messages based on text alone.

The analysis also showed that message length can be relevant to classification errors, although length by itself is not sufficient to determine whether a message is spam.

This step helped identify limitations that may guide future improvements.

FastAPI Backend

The trained models have been integrated into a FastAPI backend to make predictions through HTTP endpoints.

The backend provides separate endpoints for the two classification approaches.

Available endpoints

Method	Endpoint	Description
GET	/	Root endpoint
POST	/predict/classical	Predicts using TF-IDF and Logistic Regression
POST	/predict/distilbert	Predicts using the fine-tuned DistilBERT model

Prediction request

Both prediction endpoints accept a JSON request containing a message.

Example:

{
  "message": "Congratulations! You have won a free prize. Call now!"
}

Prediction response

The API returns the message, spam probability, numerical prediction, and predicted label.

Example response format:

{
  "message": "Congratulations! You have won a free prize. Call now!",
  "spam_probability": 0.98,
  "prediction": 1,
  "label": "spam"
}

The example values above illustrate the response format; actual probabilities and predictions depend on the input message and selected model.

Prediction labels

Prediction	Label
0	ham
1	spam

Interactive API documentation

FastAPI automatically provides interactive API documentation through Swagger UI.

After starting the backend locally, open:

http://127.0.0.1:8000/docs

From Swagger UI, you can:

1. Select either prediction endpoint.
2. Open the endpoint’s request section.
3. Enter a message in JSON format.
4. Execute the request.
5. Inspect the returned prediction.

Backend status: Implemented and tested locally using Uvicorn and Swagger UI.

The API is not yet presented as a publicly deployed service.

Project Structure

The project includes separate areas for data, notebooks, model artifacts, source code, and tests.

email-spam-detector/
│
├── data/
│   └── raw/
│
├── notebooks/
│
├── models/
│
├── src/
│   └── api.py
│
├── tests/
│
├── requirements.txt
├── README.md
└── .gitignore

The structure above highlights the main project areas. Additional files and directories may be present in the repository.

Installation and Setup

1. Clone the repository

git clone https://github.com/rotokpa/email-spam-detector.git

2. Navigate into the project directory

cd email-spam-detector

3. Create a virtual environment

python -m venv .venv

4. Activate the virtual environment

Linux/macOS:

source .venv/bin/activate

Windows:

.venv\Scripts\activate

5. Install dependencies

pip install -r requirements.txt

Running the API

Start the FastAPI application from the project root:

uvicorn src.api:app --reload

The local API will be available at:

http://127.0.0.1:8000

Interactive API documentation:

http://127.0.0.1:8000/docs

The DistilBERT model and the classical model artifacts must be available at the paths expected by the backend code.

API Usage

You can test the endpoints using Swagger UI, Postman, or Python.

Example Python request:

import requests
url = "http://127.0.0.1:8000/predict/distilbert"
payload = {
    "message": "Congratulations! You have won a free prize."
}
response = requests.post(url, json=payload)
print(response.json())

To use the classical model instead, change the URL to:

http://127.0.0.1:8000/predict/classical

Both endpoints accept the same message input structure but use different models to generate predictions.

Technology Stack

Area	Technologies
Programming language	Python
Data analysis	Pandas, NumPy
Visualization	Matplotlib
Classical machine learning	Scikit-learn
Deep learning	PyTorch
NLP and transformers	Hugging Face Transformers
Model architecture	DistilBERT
Feature extraction	TF-IDF
Backend	FastAPI
API server	Uvicorn
Development	JupyterLab
Version control	Git and GitHub
Frontend	React, Vite, JavaScript, CSS (in progress)

Current Development Status

Component	Status
Dataset collection and preparation	Completed
Exploratory data analysis	Completed
Classical ML model	Completed
DistilBERT fine-tuning	Completed
Model evaluation and comparison	Completed
Error analysis	Completed
FastAPI backend	Completed
Local API testing with Swagger UI	Completed
React frontend	In progress
Frontend/API integration	Planned
Docker containerization	Planned
Public deployment	Planned
Live demo	Planned

Future Improvements

The next development stages are:

1. Complete the React frontend: Build a responsive interface with a model selector, message input, prediction result, spam probability, loading indicators, and error handling.
2. Connect the frontend to FastAPI: Allow users to choose between the classical model and DistilBERT and receive predictions through the backend.
3. Dockerize the application: Package the backend and frontend to make the application easier to run and deploy.
4. Deploy the application: Make the project publicly accessible and provide a live demonstration.
5. Further model improvements: Explore additional evaluation methods, threshold selection, and model optimization.

Conclusion

This project demonstrates the development and comparison of two NLP classification approaches, from data preparation and model training to evaluation and backend API integration.

The comparison between TF-IDF with Logistic Regression and fine-tuned DistilBERT highlights the strengths of both traditional machine learning and transformer-based deep learning.

With the FastAPI backend implemented and the React frontend under development, the project is progressing toward a complete, interactive machine learning application.
