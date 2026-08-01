# decision_tree.py
# FINAL VERSION
# Returns actual tree model

from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score


def run_tree(df, x_cols, y_col):

    X = df[x_cols]
    y = df[y_col]

    model = DecisionTreeRegressor(
        max_depth=10,
        random_state=42
    )

    model.fit(X, y)

    graph_y = model.predict(X)

    future_x = [df[x_cols].max().values + 1]
    pred = model.predict(future_x)[0]

    score = r2_score(y, graph_y)

    return pred, score, graph_y, model