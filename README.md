# NewsPulse AI
### Automated News Categorization and Summarization Dashboard

## Project Description

NewsPulse AI is a web-based text analytics application developed using Machine Learning and Natural Language Processing (NLP). It automates news categorization and generates concise summaries, transforming unstructured news content into organized and meaningful information.

## Key Features

- Automated news categorization.
- Text preprocessing and TF-IDF-based feature extraction.
- Automatic text summarization.
- Interactive dashboard with Day and Dark themes.
- REST API for news prediction.
- Local application deployment.

## Technologies Used

- **Programming Language:** Python
- **Machine Learning:** Scikit-learn
- **Natural Language Processing:** NLP, TF-IDF
- **Backend:** Flask
- **Frontend:** HTML, CSS, JavaScript
- **Data Processing:** Pandas, NumPy
- **Development Tools:** VS Code, Git, GitHub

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
│   └── confusion_matrix.csv
│
├── templates/
│   └── index.html
│
└── .gitignore
```

## Installation and Execution

**1. Clone the repository**

```bash
git clone https://github.com/Sukhdeepkaur1312/NewsPulse-AI.git
```

**2. Navigate to the project directory**

```bash
cd NewsPulse-AI
```

**3. Create and activate a virtual environment**

```bash
python -m venv venv
venv\Scripts\activate
```

**4. Install the required dependencies.**

**5. Run the application**

```bash
python server.py
```

Open the application at `http://127.0.0.1:5000`.

*Note: Dataset and trained model files are maintained locally and are not included in this repository.*

## Developer

**Sukhdeep Kaur**  
Computer Science and Engineering  
Guru Nanak Dev Engineering College, Ludhiana

**Project Domain:** Data Science

**Training Duration:** 30 June 2026 – 27 July 2026

---

*Developed as part of the Four-Week Data Science Training Programme.*
