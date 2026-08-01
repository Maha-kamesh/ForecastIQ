# server.py
# FINAL OPTIMIZED VERSION (Port 1113 Updated)

from flask import Flask, render_template, request
import pandas as pd
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.tree import plot_tree

from linear_regression import run_linear
from decision_tree import run_tree
from random_forest import run_forest
from gemini_helper import suggest_columns, explain_result

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
STATIC_FOLDER = "static"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

df = None


# ---------------------------------------------------
# HOME PAGE
# ---------------------------------------------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/linear_regression")
def linear_regression_page():
    return render_template("linear_regression.html")

@app.route("/decision_tree")
def decision_tree_page():
    return render_template("decision_tree.html")

@app.route("/random_forest")
def random_forest_page():
    return render_template("random_forest.html")

# ---------------------------------------------------
# UPLOAD DATASET
# ---------------------------------------------------
@app.route("/upload", methods=["POST"])
def upload():

    global df

    if "file" not in request.files:
        return "No file selected."

    file = request.files["file"]

    if file.filename == "":
        return "Please choose file."

    os.makedirs(UPLOAD_FOLDER, exist_ok=True)

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    try:
        if file.filename.lower().endswith(".csv"):
            df = pd.read_csv(filepath)

        elif file.filename.lower().endswith(".xlsx"):
            df = pd.read_excel(filepath)

        else:
            return "Only CSV / Excel files supported."

        df = df.loc[:, ~df.columns.duplicated()]

    except Exception as e:
        return f"File Read Error: {e}"

    columns = df.columns.tolist()

    suggestions = suggest_columns(columns)
    
    if suggestions:
        suggestions = suggestions.replace('**', '').replace('* ', '• ')

    return render_template(
        "dashboard.html",
        cols=columns,
        suggestions=suggestions
    )


# ---------------------------------------------------
# PREDICT
# ---------------------------------------------------
@app.route("/predict", methods=["POST"])
def predict():

    global df

    if df is None:
        return "Upload dataset first."

    x_col = request.form.get("x_col")
    y_col = request.form.get("y_col")
    model_name = request.form.get("model")

    if not x_col or not y_col or not model_name:
        return "Missing input values."

    try:

        if model_name == "Linear Regression":
            if not x_col or not y_col:
                return "Missing input values for Linear Regression."
                
            df[x_col] = pd.to_numeric(df[x_col], errors="coerce")
            df[y_col] = pd.to_numeric(df[y_col], errors="coerce")
            clean_df = df[[x_col, y_col]].dropna()

            if len(clean_df) < 5:
                return "Not enough numeric rows."

            pred, score, graph_y = run_linear(clean_df, x_col, y_col)
            feature_names_plot = [x_col]
            x_cols_str = x_col

        elif model_name in ["Decision Tree", "Random Forest"]:
            y_col_smart = request.form.get("y_col_smart")
            if not y_col_smart:
                return "Missing Target Column."
            
            numeric_df = df.select_dtypes(include=[np.number]).dropna()
            if y_col_smart not in numeric_df.columns:
                return "Target column must be numeric and not contain only NaNs."
                
            x_cols = [c for c in numeric_df.columns if c != y_col_smart]
            if len(x_cols) == 0:
                return "Not enough feature columns."
                
            clean_df = numeric_df
            if len(clean_df) < 5:
                return "Not enough numeric rows."
                
            if model_name == "Decision Tree":
                pred, score, graph_y, model = run_tree(clean_df, x_cols, y_col_smart)
            else:
                pred, score, graph_y, model = run_forest(clean_df, x_cols, y_col_smart)
                
            feature_names_plot = x_cols
            x_cols_str = ", ".join(x_cols)
            y_col = y_col_smart
            x_col = x_cols[0]

        else:
            return "Invalid model selected."

        # -----------------------------------------
        # Create Graph
        # -----------------------------------------
        os.makedirs(STATIC_FOLDER, exist_ok=True)

        chart_path = os.path.join(STATIC_FOLDER, "chart.png")

        X = clean_df[x_col].values
        Y = clean_df[y_col].values

        plt.figure(figsize=(12, 6))

        # Linear Regression
        if model_name == "Linear Regression":

            order = np.argsort(X)

            plt.scatter(X, Y, color="blue", alpha=0.6, label="Actual")

            plt.plot(
                X[order],
                np.array(graph_y)[order],
                color="red",
                linewidth=2,
                label="Regression Line"
            )

            plt.title("Linear Regression")
            plt.xlabel(x_col)
            plt.ylabel(y_col)
            plt.legend()

        # Decision Tree
        elif model_name == "Decision Tree":

            plt.clf()
            plt.figure(figsize=(16, 8))

            plot_tree(
                model,
                feature_names=feature_names_plot,
                filled=True,
                rounded=True,
                fontsize=8,
                max_depth=3
            )

            plt.title("Decision Tree Visualization")

        # Random Forest
        else:

            plt.clf()

            fig, axes = plt.subplots(2, 2, figsize=(18, 10))
            axes = axes.flatten()

            for i in range(4):

                plot_tree(
                    model.estimators_[i],
                    feature_names=feature_names_plot,
                    filled=True,
                    rounded=True,
                    fontsize=6,
                    max_depth=3,
                    ax=axes[i]
                )

                axes[i].set_title(f"Tree {i+1}")

            plt.suptitle(
                "Random Forest Visualization",
                fontsize=16,
                fontweight="bold"
            )

        plt.tight_layout()
        plt.savefig(chart_path)
        plt.close()

        # -----------------------------------------
        # AI Insights
        # -----------------------------------------
        insight = explain_result(
            model_name,
            x_cols_str,
            y_col,
            pred,
            score
        )
        
        if insight:
            insight = insight.replace('**', '').replace('* ', '• ')

        display_score = max(0, round(float(score) * 100, 2))
        score_str = f"{display_score}%"

        return render_template(
            "result.html",
            pred=round(float(pred), 2),
            score=score_str,
            model=model_name,
            chart="chart.png",
            insight=insight
        )

    except Exception as e:
        return f"Prediction Error: {e}"


# ---------------------------------------------------
# RUN APP
# ---------------------------------------------------
if __name__ == "__main__":

    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(STATIC_FOLDER, exist_ok=True)

    app.run(debug=True, port=1113, use_reloader=False)