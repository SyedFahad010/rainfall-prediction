import os
from flask import Flask, render_template, request
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import pickle

# Flask with explicit template folder
app = Flask(__name__, template_folder=os.path.join(os.getcwd(), 'templates'))

df = pd.read_csv(r"C:\Users\User3\Desktop\rainfall prediction\usa_rain_prediction_dataset_2024_2025.csv")
df = df[df['Location'] == 'New York']

# Features and target
X = df.drop(columns=['Date', 'Location', 'Rain Tomorrow'])
y = df['Rain Tomorrow']

X = pd.get_dummies(X)
X = X.fillna(0)

# Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save model
with open('best_random_forest.pkl', 'wb') as f:
    pickle.dump(model, f)

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        try:
            input_data = [float(request.form.get(col, 0)) for col in X.columns]
            pred_value = model.predict([input_data])[0]
            # Convert 0/1 to readable answer
            prediction = "Yes, it will rain tomorrow." if pred_value == 1 else "No, it will not rain tomorrow."
        except Exception as e:
            prediction = f"Error: {e}"
    return render_template('index.html', columns=X.columns, prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)


