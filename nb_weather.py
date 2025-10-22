# =============================================================
# 🌤️ Naive Bayes Weather Classification
# =============================================================
# Tugas: Melakukan perhitungan Naive Bayes menggunakan dataset cuaca
#        dan membandingkan hasilnya dengan perhitungan manual di Excel.
# =============================================================

# 1️⃣ Import library yang dibutuhkan
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import CategoricalNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 2️⃣ Membaca dataset (ganti path sesuai lokasi file CSV kamu)
df = pd.read_csv("data/weather_classification_data.csv")

# Melihat 5 data teratas
print("=== Preview Dataset ===")
print(df.head(), "\n")

# =============================================================
# 3️⃣ Menentukan fitur (X) dan label (y)
#    - Fitur (X): kolom input yang mempengaruhi cuaca (kondisi langit, musim, lokasi)
#    - Label (y): hasil cuaca yang ingin diprediksi (Weather Type)
# =============================================================
X = df[['Cloud Cover', 'Season', 'Location']]
y = df['Weather Type']

# =============================================================
# 4️⃣ Mengubah data kategorikal menjadi numerik (Label Encoding)
#    Karena Naive Bayes hanya bisa menghitung angka, bukan string
# =============================================================
encoder = LabelEncoder()
for col in X.columns:
    X[col] = encoder.fit_transform(X[col])

label_encoder_y = LabelEncoder()
y = label_encoder_y.fit_transform(y)

# Tampilkan hasil encoding agar kamu tahu perubahan nilainya
print("=== Data Setelah Encoding ===")
print(X.head())
print("=== Label Setelah Encoding ===")
print(y[:10], "\n")

# =============================================================
# 5️⃣ Membagi data menjadi data latih (train) dan data uji (test)
#    - train_size = 80% untuk melatih model
#    - test_size = 20% untuk menguji akurasi model
# =============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Jumlah data latih:", len(X_train))
print("Jumlah data uji:", len(X_test), "\n")

# =============================================================
# 6️⃣ Melatih model Naive Bayes kategori
#    Rumus dasar: P(y|x) = P(x|y) * P(y) / P(x)
#    Di mana:
#      - P(y): probabilitas kelas (Yes, No, Rainy, Sunny, dll)
#      - P(x|y): probabilitas fitur muncul pada kelas y
#      - P(y|x): hasil prediksi (posterior probability)
# =============================================================
model = CategoricalNB()
model.fit(X_train, y_train)

# =============================================================
# 7️⃣ Melakukan prediksi terhadap data uji
# =============================================================
y_pred = model.predict(X_test)

# =============================================================
# 8️⃣ Evaluasi hasil model
# =============================================================
print("=== Evaluasi Model ===")
print("Akurasi :", round(accuracy_score(y_test, y_pred) * 100, 2), "%\n")
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred), "\n")

# =============================================================
# 9️⃣ Contoh perhitungan manual (x_test & y_test)
#    Misalnya kita ambil data baru:
#    Cloud Cover = overcast, Season = Winter, Location = inland
# =============================================================
x_test_manual = pd.DataFrame({
    'Cloud Cover': ['overcast'],
    'Season': ['Winter'],
    'Location': ['inland']
})

# Encode data uji manual dengan label encoder yang sama
for col in x_test_manual.columns:
    x_test_manual[col] = encoder.fit_transform(x_test_manual[col])

# Prediksi hasilnya
y_pred_manual = model.predict(x_test_manual)
predicted_label = label_encoder_y.inverse_transform(y_pred_manual)[0]

print("=== Prediksi Manual ===")
print("Input :", x_test_manual)
print("Hasil Prediksi Cuaca :", predicted_label, "\n")
