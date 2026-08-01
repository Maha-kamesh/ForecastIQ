# random_forest.py
# FINAL VERSION
# Returns forest model (4 trees)

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score


def run_forest(df, x_cols, y_col):

    X = df[x_cols]
    y = df[y_col]

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        random_state=42
    )

    model.fit(X, y)

    graph_y = model.predict(X)

    future_x = [df[x_cols].max().values + 1]
    pred = model.predict(future_x)[0]

    score = r2_score(y, graph_y)

    return pred, score, graph_y, model