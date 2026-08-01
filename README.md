# PBL20K6 - ML Regression Web App

A Flask-based web app to upload CSV data, run regression models, visualize results, and get AI-assisted explanations.

## Features

- Upload CSV datasets
- Data cleaning utilities
- Train and evaluate:
  - Linear Regression
  - Decision Tree Regressor
  - Random Forest Regressor
- R2 score reporting
- Model visualization (tree plots)
- AI helper integration for column suggestions and result explanations

## Project Structure

- `server.py` - Flask app entry point
- `data_cleaner.py` - data preparation helpers
- `linear_regression.py` - linear model logic
- `decision_tree.py` - decision tree model logic
- `random_forest.py` - random forest model logic
- `gemini_helper.py` - AI helper functions
- `templates/` - HTML templates
- `static/` - static assets
- `uploads/` - uploaded files (ignored in git)

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_api_key_here
```

## Run

```bash
python server.py
```

Then open `http://127.0.0.1:1113`.

## GitHub Push (first time)

```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin <your-github-repo-url>
git push -u origin main
```
