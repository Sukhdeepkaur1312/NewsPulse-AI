# NewsPulse AI
### Automated News Categorization and Summarization Dashboard

**NewsPulse AI** is a locally hosted, web-based news analytics application that combines Machine Learning (ML) and Natural Language Processing (NLP) to automate news categorization and text summarization.

The application transforms unstructured news content into organized and concise information through an interactive dashboard, making news analysis more efficient and accessible.

---

## 1. Project Overview

NewsPulse AI addresses the challenge of processing large amounts of textual news content by integrating two major NLP capabilities:

- **News Categorization:** Automatically identifies and predicts the appropriate category of a given news article using a trained Machine Learning classification model.
- **Text Summarization:** Generates concise summaries of news articles while retaining their essential information.

The application provides a unified interface for submitting news content, viewing predicted categories, and accessing summarized results.

## 2. Key Features

- Automated classification of news articles.
- NLP-based text preprocessing and feature extraction.
- TF-IDF-based text representation.
- Machine Learning-based category prediction.
- Automatic news summarization.
- Interactive web-based dashboard.
- Day and Dark interface themes.
- REST API endpoint for prediction.
- Locally hosted application for privacy-conscious processing.

## 3. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Natural Language Processing | NLP |
| Feature Extraction | TF-IDF |
| Data Processing | Pandas, NumPy |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |
| Development Environment | Visual Studio Code |
| Version Control | Git and GitHub |

## 4. System Architecture

The application follows a modular architecture consisting of the following stages:

1. **Data Preparation:** Cleaning, preprocessing, and preparing the news dataset.
2. **Feature Extraction:** Converting textual content into numerical features using TF-IDF.
3. **Model Training:** Training the classification model using prepared news data.
4. **News Prediction:** Processing user input and predicting its relevant news category.
5. **Text Summarization:** Generating a concise representation of the submitted article.
6. **Web Application:** Displaying the classification and summarization results through a Flask-based dashboard.

## 5. Project Structure

```text
NewsPulse-AI/
│
├── data_prep.py
├── train_classifier.py
├── predict.py
├── server.py
├── summarizer.py
├── test_api.py
│
├── models/
│   └── confusion_matrix.csv
│
├── templates/
│   └── index.html
│
├── .gitignore
└── NewsPulse_AI_Training_Report_Final.docx
```

## 6. Installation and Execution

### Prerequisites

- Python 3.x
- Git
- pip package manager

### Step 1: Clone the Repository

```bash
git clone https://github.com/Sukhdeepkaur1312/NewsPulse-AI.git
```

### Step 2: Navigate to the Project Directory

```bash
cd NewsPulse-AI
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment on Windows:

```bash
venv\Scripts\activate
```

### Step 4: Install Dependencies

Install the Python packages required by the project. Refer to the project's dependency list or imports in the source files.

### Step 5: Prepare Model Files

The trained model artifacts and datasets are not included in this repository because of their file sizes. Prepare the required local datasets and generate the trained model files using the training pipeline before running prediction.

### Step 6: Run the Application

```bash
python server.py
```

### Step 7: Access the Dashboard

Open the following address in your web browser:

```text
http://127.0.0.1:5000
```

## 7. API Testing

NewsPulse AI includes a REST API for news prediction.

The API can be tested using an HTTP client such as Postman by sending a POST request to the prediction endpoint exposed by the Flask application.

The API accepts news text and returns the corresponding prediction output.

## 8. Dataset

The project uses the **News Category Dataset** available on Kaggle.

Dataset Source: [News Category Dataset – Kaggle](https://www.kaggle.com/datasets/rmisra/news-category-dataset)

The dataset is used for text preprocessing, feature extraction, and supervised news classification.

## 9. Project Objectives

- Automate the categorization of textual news content.
- Reduce the effort required to understand lengthy news articles.
- Demonstrate the practical application of Machine Learning and NLP.
- Develop an integrated and user-friendly news analytics application.
- Apply software development and ML concepts to a real-world text analytics problem.

## 10. Developer

**Sukhdeep Kaur**  
Computer Science and Engineering  
Guru Nanak Dev Engineering College, Ludhiana

Developed as part of a four-week Data Science training programme.

## 11. Repository

GitHub: [NewsPulse AI](https://github.com/Sukhdeepkaur1312/NewsPulse-AI)

---

*NewsPulse AI — Transforming unstructured news into structured insights.*
