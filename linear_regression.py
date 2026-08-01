# linear_regression.py
# FINAL VERSION

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


def run_linear(df, x_col, y_col):

    X = df[[x_col]]
    y = df[y_col]

    model = LinearRegression()
    model.fit(X, y)

    graph_y = model.predict(X)

    future_x = [[df[x_col].max() + 1]]
    pred = model.predict(future_x)[0]

    score = r2_score(y, graph_y)

    return pred, score, graph_y