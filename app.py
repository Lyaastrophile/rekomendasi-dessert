from flask import Flask, render_template, request
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# ---------- preprocessing ----------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def split_bahan(text):
    text = clean_text(text)
    return [b.strip() for b in text.split() if b.strip()]

# ---------- load dataset ----------
data = pd.read_excel("dataset_dessert2.xlsx")
data["bahan_bersih"] = data["bahan_bersih"].fillna("")
data["nama_dessert"] = data["nama_dessert"].fillna("")
data["bahan"] = data["bahan"].fillna("")

# TF-IDF matrix untuk semua resep
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(data["bahan_bersih"])

@app.route("/", methods=["GET", "POST"])
def index():
    rekomendasi = []
    input_user = ""

    if request.method == "POST":
        input_user = request.form.get("bahan", "")
        input_clean = clean_text(input_user)

        # vector user
        user_vector = vectorizer.transform([input_clean])
        similarity_scores = cosine_similarity(user_vector, tfidf_matrix)[0]

        threshold = 0.30  # boleh kecil biar banyak rekomendasi muncul

        # ambil semua index yang >= threshold
        top_indices = [i for i, s in enumerate(similarity_scores) if s >= threshold]
        top_indices = sorted(top_indices, key=lambda i: similarity_scores[i], reverse=True)

        # set bahan user
        user_set = set(split_bahan(input_user))

        for idx in top_indices:
            resep_nama = str(data.iloc[idx]["nama_dessert"])
            resep_bahan_asli = str(data.iloc[idx]["bahan"])
            resep_bahan_bersih = str(data.iloc[idx]["bahan_bersih"])

            resep_set = set(split_bahan(resep_bahan_bersih))

            # bahan yang kurang (yang ada di resep tapi tidak ada di input user)
            bahan_kurang = sorted(list(resep_set - user_set))

            # ✅ STATUS BERDASARKAN SET (BUKAN SKOR)
            # kalau semua bahan resep ada di input user -> lengkap
            if resep_set.issubset(user_set):
                status = "Cocok 100% (bahan lengkap)"
            else:
                status = "Butuh bahan tambahan"

            rekomendasi.append({
                "id": idx,
                "nama": resep_nama,
                "status": status,
                "bahan": resep_bahan_asli,
                "bahan_kurang": bahan_kurang
            })

        return render_template("hasil.html", input_user=input_user, rekomendasi=rekomendasi)

    return render_template("index.html")


@app.route("/detail/<int:id_resep>")
def detail(id_resep):
    row = data.iloc[id_resep]

    # ambil bahan
    bahan_list = [b.strip() for b in str(row["bahan"]).split(",") if b.strip()]

    # ambil langkah, kalau kosong tetap list kosong
    langkah_list = [l.strip() for l in str(row.get("langkah", "")).split("\n") if l.strip()]

    resep = {
        "nama": str(row["nama_dessert"]),
        "bahan_list": bahan_list,
        "langkah_list": langkah_list  # <-- tambahkan ini
    }

    return render_template("detail.html", resep=resep)



if __name__ == "__main__":
    app.run(debug=True)
