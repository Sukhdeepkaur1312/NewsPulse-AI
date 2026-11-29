# NewsPulse AI
### Automated News Categorization and Summarization Dashboard

## Project Description

NewsPulse AI is a web-based text analytics application developed using Machine Learning and Natural Language Processing (NLP). It automates the categorization of news articles and generates concise summaries, transforming unstructured news content into organized and meaningful information.

## Key Features

- Automated news categorization using a trained Machine Learning model.
- Text preprocessing and TF-IDF-based feature extraction.
- Automatic text summarization.
- Interactive web dashboard with Day and Dark themes.
- REST API for news prediction.
- Local application deployment.

## Technologies Used

- **Programming Language:** Python
- **Machine Learning:** Scikit-learn, Logistic Regression
- **Natural Language Processing:** TF-IDF, Text Summarization
- **Backend:** Flask
- **Frontend:** HTML, CSS, JavaScript
- **Data Processing:** Pandas, NumPy
- **Development Tools:** Visual Studio Code, Git, GitHub

## Project Structure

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
├── templates/
│
├── .gitignore
└── NewsPulse_AI_Training_Report_Final.docx
```

## Installation and Execution

**1. Clone the Repository**

```bash
git clone https://github.com/Sukhdeepkaur1312/NewsPulse-AI.git
```

**2. Navigate to the Project Directory**

```bash
cd NewsPulse-AI
```

**3. Create and Activate Virtual Environment**

```bash
python -m venv venv
venv\Scripts\activate
```

**4. Install Dependencies**

Install the required Python packages.

**5. Run the Application**

```bash
python server.py
```

Access the application at: `http://127.0.0.1:5000`

*Note: Dataset and trained model files are maintained locally and are not included in this repository. They must be prepared before running the application.*

## Project Outcome

The project demonstrates the integration of Machine Learning and NLP in a web-based application for automated news analysis, categorization, and summarization.

## Developer

**Sukhdeep Kaur**  
Computer Science and Engineering  
Guru Nanak Dev Engineering College, Ludhiana

**Project Domain:** Data Science

**Training Duration:** 30 June 2026 – 27 July 2026

---

*Developed as part of the Four-Week Data Science Training Programme.*
