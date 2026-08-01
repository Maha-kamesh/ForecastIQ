import pandas as pd
from sklearn.tree import DecisionTreeRegressor

df = pd.DataFrame({
    'Ad Spend': [100, 200, 300, 400, 500],
    'Sales': [10, 20, 30, 40, 50],
})
df.columns = ['Ad Spend', 'Ad Spend'] # duplicate name

try:
    X = df[['Ad Spend']]
    y = df.iloc[:, 1]
    
    model = DecisionTreeRegressor(max_depth=4, random_state=42)
    model.fit(X, y)
    
    # max() on duplicate columns returns a Series
    future_x = [[df['Ad Spend'].max() + 1]]
    pred = model.predict(future_x)[0]
    print(pred)
except Exception as e:
    print(f"Error: {e}")
