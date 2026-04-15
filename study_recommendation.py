

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder



data = {
    'name': ['Asha', 'Ravi', 'Kiran', 'Meena', 'Arun'],
    'maths': [85, 45, 60, 30, 75],
    'science': [78, 50, 65, 35, 80],
    'english': [90, 40, 55, 25, 70],
    'level': ['High', 'Low', 'Medium', 'Low', 'High']
}

df = pd.DataFrame(data)

print("\n===== STUDENT DATA =====")
print(df)



def rule_based_recommend(row):
    rec = []

    if row['maths'] < 50:
        rec.append("Maths: Basic Algebra (YouTube, NCERT)")
    elif row['maths'] < 70:
        rec.append("Maths: Practice Problems (RS Aggarwal)")
    else:
        rec.append("Maths: Advanced Problems")

    if row['science'] < 50:
        rec.append("Science: Fundamentals (NCERT Videos)")
    elif row['science'] < 70:
        rec.append("Science: Concept Practice")
    else:
        rec.append("Science: Advanced Topics")

    if row['english'] < 50:
        rec.append("English: Grammar Basics (Wren & Martin)")
    elif row['english'] < 70:
        rec.append("English: Writing Practice")
    else:
        rec.append("English: Advanced Reading")

    return " | ".join(rec)

df['Rule_Recommendation'] = df.apply(rule_based_recommend, axis=1)

print("\n===== RULE-BASED RECOMMENDATIONS =====")
for i in range(len(df)):
    print(df.loc[i, 'name'], "->", df.loc[i, 'Rule_Recommendation'])


le = LabelEncoder()
df['level_encoded'] = le.fit_transform(df['level'])


X = df[['maths', 'science', 'english']]
y = df['level_encoded']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)


model = DecisionTreeClassifier()
model.fit(X_train, y_train)



print("\n===== ENTER NEW STUDENT MARKS =====")

maths = int(input("Enter Maths marks: "))
science = int(input("Enter Science marks: "))
english = int(input("Enter English marks: "))

sample = [[maths, science, english]]

pred = model.predict(sample)
predicted_level = le.inverse_transform(pred)[0]

print("\nPredicted Performance Level:", predicted_level)



def smart_recommend(level):
    if level == "Low":
        return "Focus on basics, watch beginner videos, revise daily."
    elif level == "Medium":
        return "Practice problems, revise concepts, take mock tests."
    else:
        return "Solve advanced problems, attempt competitive exams."

final_rec = smart_recommend(predicted_level)

print("Recommended Study Plan:", final_rec)



print("\n===== PROJECT COMPLETE =====")
print("System combined Rule-Based + Machine Learning Recommendation")