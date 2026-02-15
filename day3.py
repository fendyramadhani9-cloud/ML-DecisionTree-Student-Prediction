import pandas as fen
from sklearn.model_selection import train_test_split as tts
from sklearn.tree import DecisionTreeClassifier as DTc
from sklearn.metrics import accuracy_score as acs

df = fen.read_csv("data.csv")

# Hapus spasi di nama kolom
df.columns = df.columns.str.strip()

print(df.columns)

X = df[["jam"]]
y = df["Kelulusan"]

X_train, X_test, y_train, y_test = tts(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)


model = DTc()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = acs(y_test, y_pred)

print("Akurasi:", accuracy)
print("X_train:\n", X_train)
print("X_test:\n", X_test)
