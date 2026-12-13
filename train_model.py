import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Step 1: Chhota aur clean dataset banana (1 = Skill aati hai, 0 = Nahi aati)
data = [
    # [Python, SQL, Math_Stats, Web_Dev, Communication, Career_Role]
    [1, 1, 1, 0, 1, "Data Scientist"],
    [1, 1, 1, 0, 0, "Data Scientist"],
    [1, 0, 1, 0, 1, "ML Engineer"],
    [1, 1, 1, 0, 0, "ML Engineer"],
    [0, 1, 0, 0, 1, "Data Analyst"],
    [1, 1, 0, 0, 1, "Data Analyst"],
    [0, 0, 0, 1, 1, "Web Developer"],
    [0, 1, 0, 1, 0, "Web Developer"],
    [1, 0, 0, 1, 1, "Full Stack Developer"],
    [1, 1, 0, 1, 1, "Full Stack Developer"],
    [0, 0, 0, 0, 1, "Product / Business Analyst"],
    [0, 1, 0, 0, 1, "Product / Business Analyst"],
] * 10  # Pattern achhe se seekhne ke liye data ko 10x repeat kiya hai

columns = ["Python", "SQL", "Math_Stats", "Web_Dev", "Communication", "Career_Role"]
df = pd.DataFrame(data, columns=columns)

# Step 2: Input (X) aur Output (y) ko alag karna
X = df[["Python", "SQL", "Math_Stats", "Web_Dev", "Communication"]]
y = df["Career_Role"]

# Step 3: Data ko Training (80%) aur Testing (20%) mein baantna
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 4: Machine Learning Model (Random Forest) train karna
model = RandomForestClassifier(n_estimators=50, random_state=42)
model.fit(X_train, y_train)

# Step 5: Model ki accuracy check karna
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"Model successfully trained! Accuracy: {accuracy * 100:.2f}%")

# Step 6: Trained model ko save karna taaki app.py mein use ho sake
joblib.dump(model, "career_model.pkl")
print("Model 'career_model.pkl' naam se save ho gaya hai!")
