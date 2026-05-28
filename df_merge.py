import pandas as pd

students = {
    "id": [1, 2, 3],
    "name": ["A", "B", "C"]
}

marks = {
    "id": [1, 2, 3],
    "marks": [85, 90, 78]
}

df_students = pd.DataFrame(students)
df_marks = pd.DataFrame(marks)
df_merged = pd.merge(df_students, df_marks, on="id")
print(df_merged)