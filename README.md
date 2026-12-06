# ML Laboratuvarı

Öğrencilerin hiperparametreleri değiştirip modelin nasıl değiştiğini **anında** gördüğü Streamlit uygulaması. Açık ve koyu tema desteklidir (sağ üstteki ⋮ → Settings → Theme).

## Bölümler
| Bölüm | İçerik |
|---|---|
| 🎯 Sınıflandırma | k-NN, Naive Bayes (Bayes teoremi hesap makinesiyle), Lojistik Regresyon, Karar Ağacı (Gini/entropi, budama), Random Forest, AdaBoost, Gradient Boosting, SVM, XGBoost, LightGBM, CatBoost. Karar sınırı, karmaşıklık matrisi (TP/TN/FP/FN), eşik, accuracy/precision/recall/F1, **ROC–AUC**, hiperparametre taraması, karşılaştırma. |
| 📉 Regresyon | Doğrusal/polinom (Ridge, Lasso, ElasticNet), k-NN, Karar Ağacı, Random Forest, AdaBoost, Gradient Boosting, SVR, XGBoost, LightGBM, CatBoost. MAE, MSE, RMSE, R² adım adım. |
| 🧮 Çoklu regresyon ve L1/L2 | Ev fiyatı veri seti, basit ve çoklu regresyon karşılaştırması, katsayı yorumu, Ridge/Lasso/ElasticNet katsayıları ve katsayı yolları. |
| 🌳 Gini, entropi ve budama | Gini ve entropi hesap makinesi, "tenis oynar mı?" verisiyle bilgi kazancı, maliyet-karmaşıklık budaması (ccp_alpha). |
| 📏 Metrik Laboratuvarı | TP/TN/FP/FN ve eşik, ROC–AUC, doğruluk tuzağı, MAE/MSE/RMSE, çapraz doğrulama, yanlılık–varyans dengesi. |
| 🔍 Grid / Random Search | SVM, Random Forest ve k-NN için Grid Search ısı haritası, Random Search, çapraz doğrulama ve pipeline. |
| 🔵 Kümeleme | K-Means (adım adım, dirsek), hiyerarşik kümeleme (dendrogram, bağlantı yöntemleri), DBSCAN (çekirdek/sınır/gürültü, k-uzaklık grafiği). |
| 🧭 PCA | 2B sezgi (boy-kilo), İris/Şarap/Meme kanseri/El yazısı rakamlar ile scree grafiği, 2B izdüşüm, yükler, rakam geri çatma. |
| ❓ Rehber | Grafik okuma, metrik sözlüğü, haftalara göre içerik tablosu ve deney listesi. |

## Kendi bilgisayarınızda çalıştırma
```bash
pip install -r requirements.txt
streamlit run app.py
```
`app.py` dosyasının adını değiştirebilirsiniz (ör. `ml_laboratuvari.py`); çalıştırırken yeni adı yazmanız yeterli. `requirements.txt` ve `.streamlit/config.toml` adları değişmemelidir.

## İnternette yayınlama (ücretsiz, Streamlit Community Cloud)
1. Bu klasördeki dosyaları (`app.py`, `requirements.txt`, `README.md`, `.streamlit/config.toml`) bir GitHub deposuna yükleyin.
2. https://share.streamlit.io adresine GitHub hesabınızla girin → **Create app** → depoyu ve ana dosyayı seçin → **Deploy**.
3. Bağlantıyı öğrencilerle paylaşın; öğrencilerin hiçbir şey kurmasına gerek yoktur.

> XGBoost, LightGBM veya CatBoost kurulu değilse uygulama yine çalışır; o algoritmalar menüde görünmez.

Öğr. Gör. Hatice Tekiş · Kapadokya Üniversitesi
