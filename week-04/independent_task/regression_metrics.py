"""Small numeric example for regression evaluation metrics."""
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

actual = [3.0, -0.5, 2.0, 7.0]
predicted = [2.5, 0.0, 2.0, 8.0]

mae = mean_absolute_error(actual, predicted)
mse = mean_squared_error(actual, predicted)
r2 = r2_score(actual, predicted)

result = (
    "WEEK 04 – REGRESSION METRICS\n"
    f"Actual values: {actual}\n"
    f"Predicted values: {predicted}\n"
    f"MAE: {mae:.4f}\n"
    f"MSE: {mse:.4f}\n"
    f"R2: {r2:.4f}\n"
    "Observation: MAE is the average absolute prediction error; MSE penalizes larger errors more strongly.\n"
)
out = Path(__file__).resolve().parents[1] / "outputs" / "regression_results.txt"
out.write_text(result, encoding="utf-8")
print(result)
