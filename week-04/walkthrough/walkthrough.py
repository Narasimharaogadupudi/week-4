"""
Illustrative walkthrough starter only.
Replace the tiny sample below with the exact Sheet 3 Hands-On Code Walkthrough
inputs and code when you have that material. This is not an exact reproduction.
"""
from sklearn.tree import DecisionTreeClassifier

# Clearly labeled illustrative sample data (not supplied Sheet 3 data).
X = [[1, 1], [1, 2], [2, 1], [8, 8], [8, 9], [9, 8]]
y = [0, 0, 0, 1, 1, 1]

model = DecisionTreeClassifier(max_depth=2, random_state=42)
model.fit(X, y)

print("Illustrative walkthrough starter – replace with Sheet 3 supplied inputs.")
print("Training accuracy:", round(model.score(X, y), 4))
print("Prediction for [2, 2]:", int(model.predict([[2, 2]])[0]))
