# -*- coding: utf-8 -*-
"""
Makine Öğrenmesi Laboratuvarı
Sınıflandırma · Regresyon · Çoklu regresyon ve L1/L2 · Gini ve budama · Metrikler · Grid Search · Kümeleme · PCA
Öğr. Gör. Hatice Tekiş · Kapadokya Üniversitesi

Çalıştırmak için:  streamlit run app.py
"""
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LinearSegmentedColormap, to_rgb, to_hex
from matplotlib.patches import Rectangle
import streamlit as st
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.stats import loguniform, randint
from sklearn.datasets import (make_moons, make_circles, make_blobs, make_classification, load_iris, load_wine,
                              load_breast_cancer, load_digits)
from sklearn.model_selection import (train_test_split, KFold, StratifiedKFold, cross_val_score, GridSearchCV,
                                     RandomizedSearchCV)
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor, AdaBoostClassifier, AdaBoostRegressor,
                              GradientBoostingClassifier, GradientBoostingRegressor)
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.svm import SVC, SVR
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve,
                             roc_auc_score, mean_absolute_error, mean_squared_error, r2_score)

try:
    from xgboost import XGBClassifier, XGBRegressor
except ImportError:
    XGBClassifier = XGBRegressor = None
try:
    from lightgbm import LGBMClassifier, LGBMRegressor
except ImportError:
    LGBMClassifier = LGBMRegressor = None
try:
    from catboost import CatBoostClassifier, CatBoostRegressor
except ImportError:
    CatBoostClassifier = CatBoostRegressor = None

st.set_page_config(page_title="ML Laboratuvarı", page_icon="🧪", layout="wide")

# ====================================================================== tema ve renkler
# Gün batımı paleti: lacivert → mor → magenta → pembe → turuncu → sarı
P_NAVY, P_PURPLE, P_MAGENTA, P_ROSE, P_ORANGE, P_YELLOW = "#251F60", "#592991", "#932A85", "#DA415F", "#EC714D", "#F2CA59"
try:
    KOYU = st.context.theme.type == "dark"
except Exception:
    KOYU = False


def karistir(a, b, t):
    a, b = np.array(to_rgb(a)), np.array(to_rgb(b))
    return to_hex(a * (1 - t) + b * t)


if KOYU:
    BGC, TXT, SOFT, GRAYC, GRID, HI = "#17153B", "#F4F0FF", "#C9C3E8", "#8F89BF", "#3A3570", "#FFFFFF"
    C0, C1 = "#F7A35C", "#C9A0FF"                 # Sınıf 0 = turuncu, Sınıf 1 = mor
    R0, R1 = karistir(BGC, P_ORANGE, 0.30), karistir(BGC, P_PURPLE, 0.80)
    ACC, TEST_C, VURGU = P_YELLOW, P_YELLOW, P_ROSE
    HUCRE = {"ok": "#3B2C78", "fp": "#5C3440", "fn": "#5E2145"}
    LILA = "#A98BE8"
    KM_COLORS = [P_YELLOW, "#F0708A", "#A98BE8", P_ORANGE, "#5EC8E5", "#E36FC7", "#7BD389", "#B9B4DA"]
else:
    BGC, TXT, SOFT, GRAYC, GRID, HI = "#FFFFFF", "#1E1A4D", "#5A5480", "#9A96B8", "#E6E3F1", "#1E1A4D"
    C0, C1 = "#E0652E", P_PURPLE
    R0, R1 = karistir(BGC, P_ORANGE, 0.22), karistir(BGC, P_PURPLE, 0.20)
    ACC, TEST_C, VURGU = P_MAGENTA, P_ORANGE, P_ROSE
    HUCRE = {"ok": "#EEE6F8", "fp": "#FDE6DA", "fn": "#FBDDE5"}
    LILA = "#7B52C9"
    KM_COLORS = [P_ORANGE, P_ROSE, P_PURPLE, "#C99A1C", "#1F8FB0", P_MAGENTA, "#3C9A55", "#6E6A8F"]
GOOD, AMBER, RED = LILA, P_ORANGE, "#E8455F"
BG = ListedColormap([R0, R1])
PT = ListedColormap([C0, C1])
PROB = LinearSegmentedColormap.from_list("gunbatimi", [C0, BGC, C1])
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": BGC, "axes.facecolor": BGC, "savefig.facecolor": BGC, "text.color": TXT,
                     "axes.labelcolor": TXT, "axes.edgecolor": GRAYC, "xtick.color": SOFT, "ytick.color": SOFT,
                     "axes.titlecolor": TXT, "axes.titleweight": "bold", "grid.color": GRID, "legend.labelcolor": TXT})

st.markdown(f"""<style>
h1, h2, h3, h4 {{ color: {TXT}; }}
div[data-testid="stMetricValue"] {{ color: {ACC}; }}
.serit {{ height: 5px; border-radius: 3px; margin: 0 0 0.8rem 0;
          background: linear-gradient(90deg, {P_NAVY}, {P_PURPLE}, {P_MAGENTA}, {P_ROSE}, {P_ORANGE}, {P_YELLOW}); }}
.hero {{ border-left: 4px solid {P_ROSE}; padding: 0.2rem 0 0.4rem 1rem; margin: 0.2rem 0 1rem 0; }}
.hero .kick {{ font-size: 0.78rem; letter-spacing: 0.14em; color: {P_ORANGE}; font-weight: 600; text-transform: uppercase; }}
.hero .q {{ font-family: Georgia, 'Times New Roman', serif; font-size: 2.4rem; line-height: 1.15; color: {TXT}; }}
.hero .q i {{ color: {ACC}; }}
.hero .s {{ color: {SOFT}; font-size: 1rem; margin-top: 0.3rem; }}
.cell {{ border-radius: 10px; padding: 0.6rem 0.8rem; margin-bottom: 0.5rem; }}
</style>""", unsafe_allow_html=True)


def hero(kicker, soru, alt):
    st.markdown(f'<div class="serit"></div><div class="hero"><div class="kick">{kicker}</div><div class="q">{soru}</div>'
                f'<div class="s">{alt}</div></div>', unsafe_allow_html=True)


def tr(v, d=1):
    return f"{v:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def yuzde(v, d=1):
    return "%" + tr(v * 100, d)


def log_secenek(a, b, n=13):
    return [float(f"{v:.3g}") for v in np.logspace(np.log10(a), np.log10(b), n)]


def goster(fig):
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)


def html_kalin(t):
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)


LR_SEC = [0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]

# ====================================================================== SINIFLANDIRMA
@st.cache_data
def sinif_veri(tur, n, gurultu, tohum):
    if tur == "İki ay (moons)":
        return make_moons(n_samples=n, noise=gurultu, random_state=tohum)
    if tur == "İç içe halkalar (circles)":
        return make_circles(n_samples=n, noise=gurultu * 0.5, factor=0.45, random_state=tohum)
    if tur == "İki küme (blobs)":
        return make_blobs(n_samples=n, centers=2, cluster_std=0.8 + gurultu * 4, random_state=tohum)
    if tur == "Dengesiz veri (%15 pozitif)":
        return make_classification(n_samples=n, n_features=2, n_redundant=0, n_informative=2, n_clusters_per_class=1,
                                   weights=[0.85], flip_y=gurultu * 0.1, class_sep=0.9 - gurultu, random_state=tohum)
    return make_classification(n_samples=n, n_features=2, n_redundant=0, n_informative=2, n_clusters_per_class=1,
                               flip_y=gurultu * 0.3, class_sep=1.2, random_state=tohum)


S_ALGOS = ["k-NN", "Naive Bayes", "Lojistik Regresyon", "Karar Ağacı", "Random Forest", "AdaBoost", "Gradient Boosting",
           "SVM"]
if XGBClassifier: S_ALGOS.append("XGBoost")
if LGBMClassifier: S_ALGOS.append("LightGBM")
if CatBoostClassifier: S_ALGOS.append("CatBoost")


def sinif_model(ad, p):
    if ad == "k-NN":
        m = KNeighborsClassifier(n_neighbors=p["k"], weights=p["weights"], metric=p["metric"])
        return make_pipeline(StandardScaler(), m) if p.get("olcek", True) else m
    if ad == "Naive Bayes":
        return GaussianNB(var_smoothing=p["var_smoothing"])
    if ad == "Karar Ağacı":
        return DecisionTreeClassifier(max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                      criterion=p["criterion"], ccp_alpha=p.get("ccp_alpha", 0.0), random_state=0)
    if ad == "Random Forest":
        return RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                                      max_features=p["max_features"], random_state=0, n_jobs=-1)
    if ad == "AdaBoost":
        return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=p["max_depth"]),
                                  n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], random_state=0)
    if ad == "Gradient Boosting":
        return GradientBoostingClassifier(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
                                          max_depth=p["max_depth"], subsample=p["subsample"], random_state=0)
    if ad == "Lojistik Regresyon":
        return make_pipeline(PolynomialFeatures(p["degree"], include_bias=False), StandardScaler(),
                             LogisticRegression(C=p["C"], max_iter=5000))
    if ad == "SVM":
        return make_pipeline(StandardScaler(), SVC(kernel=p["kernel"], C=p["C"], gamma=p["gamma"],
                                                   degree=p["degree"], random_state=0))
    if ad == "XGBoost":
        return XGBClassifier(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
                             max_depth=p["max_depth"], subsample=p["subsample"], verbosity=0)
    if ad == "LightGBM":
        return LGBMClassifier(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
                              num_leaves=p["num_leaves"], min_child_samples=p["min_child_samples"], verbose=-1)
    if ad == "CatBoost":
        return CatBoostClassifier(iterations=p["iterations"], learning_rate=p["learning_rate"], depth=p["depth"],
                                  verbose=0, random_seed=0, thread_count=2, allow_writing_files=False)


def sinif_panel(ad, s, kp="c_"):
    p = {}
    if ad == "k-NN":
        p["k"] = s.slider("k (komşu sayısı)", 1, 75, 5, key=kp + "k",
                          help="Yeni bir örneğin sınıfına karar verirken bakılan en yakın komşu sayısı.")
        p["weights"] = s.radio("Oylama", ["uniform", "distance"], key=kp + "w",
                               format_func=lambda v: "Eşit oy" if v == "uniform" else "Yakın olanın oyu daha ağır")
        p["metric"] = s.radio("Uzaklık ölçüsü", ["euclidean", "manhattan"], key=kp + "m",
                              format_func=lambda v: "Öklid (kuş uçuşu)" if v == "euclidean" else "Manhattan (blok blok)")
        p["olcek"] = s.checkbox("Ölçeklendir (StandardScaler)", True, key=kp + "o")
    elif ad == "Naive Bayes":
        p["var_smoothing"] = s.select_slider("var_smoothing (varyans yumuşatma)", log_secenek(1e-9, 1.0, 10),
                                             value=1e-9, key=kp + "vs",
                                             help="Varyanslara eklenen küçük pay. Büyüdükçe dağılımlar genişler, sınır yumuşar.")
    elif ad == "Karar Ağacı":
        sinirsiz = s.checkbox("Derinlik sınırı yok", False, key=kp + "inf")
        p["max_depth"] = None if sinirsiz else s.slider("max_depth (en fazla kaç kat soru)", 1, 20, 3, key=kp + "d")
        p["min_samples_leaf"] = s.slider("min_samples_leaf (bir yaprakta en az örnek)", 1, 50, 1, key=kp + "l")
        p["criterion"] = s.radio("Bölme ölçütü", ["gini", "entropy"], key=kp + "c", horizontal=True,
                                 format_func=lambda v: "Gini" if v == "gini" else "Entropi (bilgi kazancı)")
        p["ccp_alpha"] = s.select_slider("ccp_alpha (budama)", [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1],
                                         value=0.0, key=kp + "ccp", help="Büyüdükçe az katkı sağlayan dallar budanır.")
    elif ad == "Random Forest":
        p["n_estimators"] = s.slider("n_estimators (ağaç sayısı)", 1, 300, 100, key=kp + "n")
        sinirsiz = s.checkbox("Ağaç derinliği sınırsız", True, key=kp + "inf")
        p["max_depth"] = None if sinirsiz else s.slider("max_depth", 1, 20, 5, key=kp + "d")
        p["max_features"] = s.radio("max_features (her bölmede bakılan özellik)", ["sqrt", None], key=kp + "f",
                                    format_func=lambda v: "Rastgele alt küme (sqrt)" if v else "Hepsi")
    elif ad == "AdaBoost":
        p["n_estimators"] = s.slider("n_estimators (zayıf öğrenici sayısı)", 1, 300, 50, key=kp + "n")
        p["learning_rate"] = s.select_slider("learning_rate", LR_SEC, value=1.0, key=kp + "lr")
        p["max_depth"] = s.slider("Zayıf öğrenicinin derinliği", 1, 5, 1, key=kp + "d",
                                  help="1 = karar kütüğü (tek soruluk ağaç). AdaBoost'un klasik hâli budur.")
    elif ad == "Gradient Boosting":
        p["n_estimators"] = s.slider("n_estimators (ağaç sayısı)", 1, 400, 100, key=kp + "n")
        p["learning_rate"] = s.select_slider("learning_rate", LR_SEC, value=0.1, key=kp + "lr")
        p["max_depth"] = s.slider("max_depth", 1, 8, 3, key=kp + "d")
        p["subsample"] = s.slider("subsample", 0.3, 1.0, 1.0, 0.1, key=kp + "ss")
    elif ad == "Lojistik Regresyon":
        p["C"] = s.select_slider("C (düzenlileştirme tersi)", log_secenek(0.001, 1000), value=1.0, key=kp + "C",
                                 help="Küçük C: daha basit model. Büyük C: veriye daha sıkı uyum.")
        p["degree"] = s.slider("Polinom derecesi (özellik türetme)", 1, 6, 1, key=kp + "deg",
                               help="1 = düz çizgi. 2 ve üstü: x₁², x₁·x₂ ... eklenir, sınır eğrilir.")
    elif ad == "SVM":
        p["kernel"] = s.radio("Çekirdek (kernel)", ["linear", "poly", "rbf"], index=2, key=kp + "k",
                              format_func={"linear": "Doğrusal", "poly": "Polinom", "rbf": "RBF (Gaussian)"}.get)
        p["C"] = s.select_slider("C (hataya tolerans)", log_secenek(0.01, 1000, 11), value=1.0, key=kp + "C",
                                 help="Küçük C: geniş marj, bazı hatalara izin. Büyük C: dar marj, ezber riski.")
        p["gamma"] = s.select_slider("γ gamma (bir noktanın etki alanı)", log_secenek(0.01, 100, 9), value=1.0,
                                     key=kp + "g", disabled=p["kernel"] == "linear",
                                     help="Küçük γ: yumuşak sınır. Büyük γ: noktaların etrafında adacıklar.")
        p["degree"] = s.slider("Polinom derecesi", 2, 6, 3, key=kp + "deg", disabled=p["kernel"] != "poly")
    elif ad == "XGBoost":
        p["n_estimators"] = s.slider("n_estimators (ağaç sayısı)", 1, 500, 100, key=kp + "n")
        p["learning_rate"] = s.select_slider("learning_rate (öğrenme oranı)", LR_SEC, value=0.1, key=kp + "lr")
        p["max_depth"] = s.slider("max_depth", 1, 10, 3, key=kp + "d")
        p["subsample"] = s.slider("subsample (her ağaçta kullanılan veri oranı)", 0.3, 1.0, 1.0, 0.1, key=kp + "ss")
    elif ad == "LightGBM":
        p["n_estimators"] = s.slider("n_estimators (ağaç sayısı)", 1, 500, 100, key=kp + "n")
        p["learning_rate"] = s.select_slider("learning_rate (öğrenme oranı)", LR_SEC, value=0.1, key=kp + "lr")
        p["num_leaves"] = s.slider("num_leaves (ağaç başına yaprak)", 2, 64, 15, key=kp + "nl")
        p["min_child_samples"] = s.slider("min_child_samples (yaprakta en az örnek)", 1, 50, 10, key=kp + "mc")
    elif ad == "CatBoost":
        p["iterations"] = s.slider("iterations (ağaç sayısı)", 1, 500, 100, key=kp + "n")
        p["learning_rate"] = s.select_slider("learning_rate (öğrenme oranı)", LR_SEC, value=0.1, key=kp + "lr")
        p["depth"] = s.slider("depth (simetrik ağaç derinliği)", 1, 10, 4, key=kp + "d")
    return p


S_HERO = {
    "k-NN": ("Komşuna <i>bak.</i>", "Yeni çıkan bir film bilim kurgu mu, dram mı? En çok benzediği k filme bakar, çoğunluğa uyarız."),
    "Naive Bayes": ("Olasılıkla <i>düşün.</i>", "E-postada \"bedava\" ve \"kazandınız\" geçiyorsa spam olma olasılığı nedir? Bayes teoremiyle hesaplarız."),
    "Lojistik Regresyon": ("İptal <i>eder mi?</i>", "Son girişinden bu yana geçen güne bakıp müşterinin aboneliği iptal etme olasılığını hesaplarız."),
    "Karar Ağacı": ("Soru <i>sorarak.</i>", "Bugün spor yapar mısın? Hava güzel mi? Enerjin var mı? Evet/hayır sorularıyla karara varırız."),
    "Random Forest": ("Kalabalığın <i>bilgeliği.</i>", "Tek bir uzmana değil, yüzlerce uzmanın oylamasına güveniriz."),
    "AdaBoost": ("Zor olana <i>odaklan.</i>", "Her turda, önceki öğrenicilerin yanıldığı örneklerin ağırlığı artırılır; sonraki öğrenici onlara odaklanır."),
    "Gradient Boosting": ("Hatayı <i>adım adım</i> küçült.", "Her yeni ağaç, kalan hatayı (artığı) tahmin eder; tahminler küçük adımlarla düzeltilir."),
    "SVM": ("En geniş <i>boşluk.</i>", "İki grubu ayıran ve ikisine de olabildiğince uzak duran çizgiyi ararız."),
    "XGBoost": ("Hatadan <i>öğren.</i>", "Gradient boosting'in düzenlileştirilmiş, hızlı hâli."),
    "LightGBM": ("Hızlı, <i>yaprak yaprak.</i>", "Hatayı en çok azaltacak yaprağı bölerek büyük veride hızla öğrenir."),
    "CatBoost": ("Kategoriler <i>dostu.</i>", "Şehir, marka gibi kategorik bilgileri kendisi sayıya çevirerek öğrenir."),
}
S_ACIKLAMA = {
    "k-NN": "Yeni örneğe **en yakın k komşuya** bakar, çoğunluk hangi sınıftaysa onu söyler. **k küçükse** tek bir gürültülü "
            "nokta bile kararı değiştirir (adacıklar, ezber). **k büyükse** sınır düzleşir, ayrıntılar kaybolur.",
    "Naive Bayes": "Her sınıf için özelliklerin **normal dağılım** gösterdiğini ve özelliklerin birbirinden **bağımsız** olduğunu "
                   "(\"saf/naive\" varsayım) kabul eder. Bayes teoremiyle her sınıfın olasılığını hesaplar. Sınırı genellikle "
                   "**yumuşak bir eğri** (elips/parabol) şeklindedir. Çok hızlıdır, az veriyle bile çalışır.",
    "Karar Ağacı": "Veriyi **evet/hayır sorularıyla** (\"x₁ ≤ 0,5 mi?\") parçalara böler. Her soru, **Gini** ya da **entropiyi** en "
                   "çok azaltan bölmedir. Sınır **yatay ve dikey çizgilerden** oluşur. **ccp_alpha** ile budama yaparak gereksiz dalları kesebilirsiniz.",
    "Random Forest": "Bootstrap örnekleriyle **çok sayıda ağaç** eğitir (**bagging**), **oylarını** birleştirir. Tek ağacın ezberlediği "
                     "tuhaf kutular oylamada birbirini götürür.",
    "AdaBoost": "Genellikle **tek soruluk ağaçlarla (karar kütüğü)** başlar. Her turda **yanlış sınıflanan örneklerin ağırlığı artar**; "
                "sonraki kütük onları doğru bilmeye çalışır. Sonuç, kütüklerin **ağırlıklı oylamasıdır**. n_estimators = 1 yapıp tek kütüğü görün.",
    "Gradient Boosting": "Ağaçları **sırayla** ekler; her yeni ağaç, öncekilerin **artığını** (hata yönünü) öğrenir. **learning_rate** "
                         "her adımın büyüklüğüdür: küçük oran + çok ağaç genellikle daha iyi genelleme sağlar.",
    "Lojistik Regresyon": "Özelliklerin ağırlıklı toplamını **sigmoid** ile 0–1 arası olasılığa çevirir. Derece 1 iken sınır **düz bir "
                          "çizgidir**. Polinom derecesini artırınca yeni özellikler eklenir ve sınır eğrilir.",
    "SVM": "Sınıflar arasındaki **boşluğu (marjı) en geniş** yapan sınırı arar. Halkalı noktalar **destek vektörleri**: sınırı yalnızca "
           "onlar belirler. **γ** büyüdükçe her nokta yalnızca çevresini etkiler.",
    "XGBoost": "Gradient boosting'e **düzenlileştirme**, eksik değer desteği ve hız eklenmiş hâli.",
    "LightGBM": "Ağacı **yaprak yaprak** büyüten hızlı boosting. **num_leaves** büyüdükçe ağaçlar karmaşıklaşır.",
    "CatBoost": "**Simetrik ağaçlarla** boosting; kategorik verilerde güçlüdür, varsayılan ayarlarla bile iyi sonuç verir.",
}
SENARYO = {
    "Hastalık taraması": dict(pos="hasta", neg="sağlıklı",
                              fp="Sağlıklı kişi boşuna endişelenir, gereksiz ek tetkik yapılır.",
                              fn="Hasta kişi gözden kaçar, tedavi gecikir. Bu senaryoda en tehlikeli hata budur → **recall** önemli.",
                              odak="recall"),
    "Spam filtresi": dict(pos="spam", neg="normal e-posta",
                          fp="Önemli bir e-posta spam klasörüne düşer ve kaçırılır. Bu senaryoda en can yakan hata budur → **precision** önemli.",
                          fn="Bir spam gelen kutusuna düşer; can sıkıcı ama zararı küçük.", odak="precision"),
    "Abonelik iptali": dict(pos="iptal eden", neg="kalan müşteri",
                            fp="Zaten kalacak müşteriye boşuna indirim teklif edilir (küçük maliyet).",
                            fn="Gidecek müşteri fark edilmez ve kaybedilir → **recall** önemli.", odak="recall"),
    "Kredi dolandırıcılığı": dict(pos="dolandırıcılık", neg="normal işlem",
                                  fp="Normal bir işlem engellenir, müşteri rahatsız olur.",
                                  fn="Dolandırıcılık fark edilmez, para kaybedilir → **recall** önemli.", odak="recall"),
}

# ====================================================================== REGRESYON (tek özellik)
R_VERI = {
    "Teslimat süresi (doğrusal)": dict(x="Mesafe (km)", y="Teslimat süresi (dk)", birim="dk", soru="Teslim <i>kaç dakika?</i>",
                                       alt="Kuryenin gideceği mesafeye bakarak teslimatın kaç dakika süreceğini tahmin ediyoruz."),
    "Günlük trafik (dalgalı)": dict(x="Günün saati", y="Saatlik araç sayısı", birim="araç", soru="Yol saat kaçta <i>tıkanır?</i>",
                                    alt="Günün saatine bakarak köprüden geçecek araç sayısını tahmin ediyoruz (sabah ve akşam zirvesi var)."),
    "Isınma ve enerji (eğri)": dict(x="Dış sıcaklık (°C)", y="Günlük enerji tüketimi (kWh)", birim="kWh",
                                    soru="Bugün ne kadar <i>enerji harcarız?</i>",
                                    alt="Hava çok soğuksa ısıtma, çok sıcaksa klima çalışır: tüketim U şeklinde değişir."),
}


@st.cache_data
def reg_veri(tur, n, gurultu, tohum):
    rng = np.random.default_rng(tohum)
    if tur.startswith("Teslimat"):
        x = rng.uniform(0.5, 20, n); y = 2.4 * x + 8.7 + rng.normal(0, 1 + gurultu * 10, n)
    elif tur.startswith("Günlük"):
        x = rng.uniform(0, 24, n)
        y = (400 + 1400 * np.exp(-(x - 8.5) ** 2 / 2) + 1700 * np.exp(-(x - 18) ** 2 / 3)
             + 300 * np.exp(-(x - 13) ** 2 / 6) + rng.normal(0, 30 + gurultu * 350, n))
        y = np.clip(y, 0, None)
    else:
        x = rng.uniform(-10, 35, n); y = 0.12 * (x - 18) ** 2 + 20 + rng.normal(0, 2 + gurultu * 14, n)
    return x.reshape(-1, 1), y


R_ALGOS = ["Doğrusal Regresyon", "k-NN Regresyon", "Karar Ağacı Regresyon", "Random Forest Regresyon",
           "AdaBoost Regresyon", "Gradient Boosting Regresyon", "SVR"]
if XGBRegressor: R_ALGOS.append("XGBoost Regresyon")
if LGBMRegressor: R_ALGOS.append("LightGBM Regresyon")
if CatBoostRegressor: R_ALGOS.append("CatBoost Regresyon")


def duzenli(tur, alpha):
    if tur == "Ridge (L2)": return Ridge(alpha=alpha)
    if tur == "Lasso (L1)": return Lasso(alpha=alpha, max_iter=50000)
    if tur == "ElasticNet (L1+L2)": return ElasticNet(alpha=alpha, l1_ratio=0.5, max_iter=50000)
    return LinearRegression()


def reg_model(ad, p):
    if ad == "Doğrusal Regresyon":
        return TransformedTargetRegressor(
            regressor=make_pipeline(PolynomialFeatures(p["degree"], include_bias=False), StandardScaler(),
                                    duzenli(p["reg"], p["alpha"])), transformer=StandardScaler())
    if ad == "k-NN Regresyon":
        return KNeighborsRegressor(n_neighbors=p["k"], weights=p["weights"])
    if ad == "Karar Ağacı Regresyon":
        return DecisionTreeRegressor(max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"], random_state=0)
    if ad == "Random Forest Regresyon":
        return RandomForestRegressor(n_estimators=p["n_estimators"], max_depth=p["max_depth"], random_state=0, n_jobs=-1)
    if ad == "AdaBoost Regresyon":
        return AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=p["max_depth"]), n_estimators=p["n_estimators"],
                                 learning_rate=p["learning_rate"], random_state=0)
    if ad == "Gradient Boosting Regresyon":
        return GradientBoostingRegressor(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
                                         max_depth=p["max_depth"], random_state=0)
    if ad == "SVR":
        return TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(), SVR(kernel=p["kernel"], C=p["C"], epsilon=p["epsilon"], gamma=p["gamma"])),
            transformer=StandardScaler())
    if ad == "XGBoost Regresyon":
        return XGBRegressor(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], max_depth=p["max_depth"], verbosity=0)
    if ad == "LightGBM Regresyon":
        return LGBMRegressor(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], num_leaves=p["num_leaves"],
                             min_child_samples=p["min_child_samples"], verbose=-1)
    if ad == "CatBoost Regresyon":
        return CatBoostRegressor(iterations=p["iterations"], learning_rate=p["learning_rate"], depth=p["depth"],
                                 verbose=0, random_seed=0, thread_count=2, allow_writing_files=False)


REG_TURLERI = ["Yok", "Ridge (L2)", "Lasso (L1)", "ElasticNet (L1+L2)"]


def reg_panel(ad, s, kp="r_"):
    p = {}
    if ad == "Doğrusal Regresyon":
        p["degree"] = s.slider("Polinom derecesi", 1, 15, 1, key=kp + "deg",
                               help="1 = düz çizgi (y = a·x + b). Arttıkça x², x³ … eklenir, çizgi kıvrılır.")
        p["reg"] = s.radio("Düzenlileştirme", REG_TURLERI, key=kp + "rt", horizontal=False)
        p["alpha"] = s.select_slider("α (düzenlileştirme gücü)", log_secenek(0.0001, 10, 11), value=0.01, key=kp + "a",
                                     disabled=p["reg"] == "Yok", help="Büyüdükçe katsayılar küçültülür, eğri sakinleşir.")
    elif ad == "k-NN Regresyon":
        p["k"] = s.slider("k (komşu sayısı)", 1, 60, 5, key=kp + "k", help="Tahmin = en yakın k örneğin ortalaması.")
        p["weights"] = s.radio("Ortalama türü", ["uniform", "distance"], key=kp + "w",
                               format_func=lambda v: "Düz ortalama" if v == "uniform" else "Yakın olan daha ağır")
    elif ad == "Karar Ağacı Regresyon":
        sinirsiz = s.checkbox("Derinlik sınırı yok", False, key=kp + "inf")
        p["max_depth"] = None if sinirsiz else s.slider("max_depth", 1, 15, 3, key=kp + "d")
        p["min_samples_leaf"] = s.slider("min_samples_leaf", 1, 40, 1, key=kp + "l")
    elif ad == "Random Forest Regresyon":
        p["n_estimators"] = s.slider("n_estimators (ağaç sayısı)", 1, 300, 100, key=kp + "n")
        sinirsiz = s.checkbox("Ağaç derinliği sınırsız", True, key=kp + "inf")
        p["max_depth"] = None if sinirsiz else s.slider("max_depth", 1, 15, 5, key=kp + "d")
    elif ad in ("AdaBoost Regresyon", "Gradient Boosting Regresyon"):
        p["n_estimators"] = s.slider("n_estimators (ağaç sayısı)", 1, 400, 50, key=kp + "n")
        p["learning_rate"] = s.select_slider("learning_rate", LR_SEC, value=0.1 if "Gradient" in ad else 1.0, key=kp + "lr")
        p["max_depth"] = s.slider("max_depth", 1, 8, 3, key=kp + "d")
    elif ad == "SVR":
        p["kernel"] = s.radio("Çekirdek", ["linear", "rbf"], index=1, key=kp + "k",
                              format_func={"linear": "Doğrusal", "rbf": "RBF (Gaussian)"}.get)
        p["C"] = s.select_slider("C", log_secenek(0.01, 1000, 11), value=10.0, key=kp + "C",
                                 help="Büyük C: tüpün dışındaki hatalar ağır cezalandırılır, eğri veriye daha sıkı uyar.")
        p["epsilon"] = s.select_slider("ε epsilon (tüp genişliği, standart birimde)", [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0],
                                       value=0.1, key=kp + "e", help="Tüpün içindeki hatalar hiç ceza almaz.")
        p["gamma"] = s.select_slider("γ gamma", log_secenek(0.01, 100, 9), value=1.0, key=kp + "g", disabled=p["kernel"] == "linear")
    elif ad == "XGBoost Regresyon":
        p["n_estimators"] = s.slider("n_estimators (ağaç sayısı)", 1, 500, 100, key=kp + "n")
        p["learning_rate"] = s.select_slider("learning_rate", LR_SEC, value=0.1, key=kp + "lr")
        p["max_depth"] = s.slider("max_depth", 1, 10, 3, key=kp + "d")
    elif ad == "LightGBM Regresyon":
        p["n_estimators"] = s.slider("n_estimators (ağaç sayısı)", 1, 500, 100, key=kp + "n")
        p["learning_rate"] = s.select_slider("learning_rate", LR_SEC, value=0.1, key=kp + "lr")
        p["num_leaves"] = s.slider("num_leaves", 2, 64, 15, key=kp + "nl")
        p["min_child_samples"] = s.slider("min_child_samples", 1, 40, 10, key=kp + "mc")
    elif ad == "CatBoost Regresyon":
        p["iterations"] = s.slider("iterations (ağaç sayısı)", 1, 500, 100, key=kp + "n")
        p["learning_rate"] = s.select_slider("learning_rate", LR_SEC, value=0.1, key=kp + "lr")
        p["depth"] = s.slider("depth", 1, 10, 4, key=kp + "d")
    return p


R_ACIKLAMA = {
    "Doğrusal Regresyon": "Veriye **en uygun düz çizgiyi** (y = a·x + b) çizer: noktalara olan dikey uzaklıkların karelerinin toplamını en "
                          "küçük yapar. Polinom derecesini artırırsanız çizgi kıvrılır; çok artırırsanız uçlarda savrulur (ezber). "
                          "**Ridge/Lasso** ile bu savrulmayı sakinleştirebilirsiniz.",
    "k-NN Regresyon": "Yeni bir x için **en yakın k örneği** bulur, hedef değerlerinin **ortalamasını** verir. k = 1'de eğri her noktaya "
                      "uğrayan zikzak; k büyüdükçe yumuşar ve düzleşir.",
    "Karar Ağacı Regresyon": "x eksenini **aralıklara** böler ve her aralık için **tek bir sabit değer** (o aralıktaki noktaların ortalaması) "
                             "tahmin eder. Bu yüzden eğri **basamaklıdır**.",
    "Random Forest Regresyon": "Çok sayıda basamaklı ağacın tahminlerinin **ortalamasını** alır; basamaklar yumuşar.",
    "AdaBoost Regresyon": "Her turda **büyük hata yapılan örneklerin ağırlığını artırarak** yeni ağaç ekler; sonuç ağaçların ağırlıklı medyanıdır.",
    "Gradient Boosting Regresyon": "Küçük ağaçları **sırayla** ekler; her ağaç önceki tahminin **artığını** (gerçek − tahmin) öğrenir. "
                                   "Ağaç sayısını 1, 10, 100 yapıp eğrinin veriye nasıl yaklaştığını izleyin.",
    "SVR": "Tahmin eğrisinin etrafında **ε genişliğinde bir tüp** düşünün: tüpün içindeki noktaların hatası **sayılmaz**, yalnızca dışarıda "
           "kalanlar cezalandırılır. Kesikli çizgiler tüpü gösterir.",
    "XGBoost Regresyon": "Düzenlileştirilmiş gradient boosting.", "LightGBM Regresyon": "Yaprak odaklı hızlı boosting.",
    "CatBoost Regresyon": "Simetrik ağaçlarla boosting.",
}
R_MOTTO = {"Doğrusal Regresyon": "Bir çizgi, bir formül.", "k-NN Regresyon": "Komşuların ortalaması.",
           "Karar Ağacı Regresyon": "Basamak basamak.", "Random Forest Regresyon": "Basamakların ortalaması.",
           "AdaBoost Regresyon": "Zor örneklere odaklan.", "Gradient Boosting Regresyon": "Artığı öğren.",
           "SVR": "Tüpün içinde kal.", "XGBoost Regresyon": "Düzenli boosting.", "LightGBM Regresyon": "Hızlı boosting.",
           "CatBoost Regresyon": "Dengeli ağaçlar."}

# ====================================================================== ortak çizim / yorum
def izgara(X, adim=220):
    x_min, x_max = X[:, 0].min() - 0.6, X[:, 0].max() + 0.6
    y_min, y_max = X[:, 1].min() - 0.6, X[:, 1].max() + 0.6
    return np.meshgrid(np.linspace(x_min, x_max, adim), np.linspace(y_min, y_max, adim))


def sinir_ciz(model, Xtr, ytr, Xte, yte, olasilik=False, test_goster=True, yeni=None, komsular=None, destek=None, baslik="",
              figsize=(7.2, 5.4)):
    xx, yy = izgara(np.vstack([Xtr, Xte]))
    G = np.c_[xx.ravel(), yy.ravel()]
    fig, ax = plt.subplots(figsize=figsize)
    if olasilik and hasattr(model, "predict_proba"):
        Z = model.predict_proba(G)[:, 1].reshape(xx.shape)
        cs = ax.contourf(xx, yy, Z, levels=20, cmap=PROB, alpha=0.75, vmin=0, vmax=1)
        ax.contour(xx, yy, Z, levels=[0.5], colors=HI, linewidths=2)
        fig.colorbar(cs, ax=ax, fraction=0.04, pad=0.02).set_label("Sınıf 1 olasılığı")
    else:
        Z = model.predict(G).reshape(xx.shape)
        ax.contourf(xx, yy, Z, cmap=BG, alpha=1.0)
        ax.contour(xx, yy, Z, levels=[0.5], colors=GRAYC, linewidths=1.2)
    ax.scatter(Xtr[:, 0], Xtr[:, 1], c=ytr, cmap=PT, vmin=0, vmax=1, s=22, edgecolor=BGC, linewidth=0.5,
               label="Eğitim noktaları", zorder=3)
    if test_goster:
        ok = model.predict(Xte) == yte
        ax.scatter(Xte[ok, 0], Xte[ok, 1], c=yte[ok], cmap=PT, vmin=0, vmax=1, s=46, marker="s", edgecolor=BGC,
                   linewidth=0.8, label="Test (doğru tahmin)", zorder=4)
        ax.scatter(Xte[~ok, 0], Xte[~ok, 1], marker="X", s=120, color=HI, edgecolor=BGC, linewidth=0.8,
                   label="Test (yanlış tahmin)", zorder=5)
    if destek is not None:
        ax.scatter(destek[:, 0], destek[:, 1], s=160, facecolor="none", edgecolor=HI, linewidth=1.8,
                   label="Destek vektörleri", zorder=4)
    if yeni is not None:
        if komsular is not None:
            for q in komsular:
                ax.plot([yeni[0], q[0]], [yeni[1], q[1]], color=HI, lw=1.4, zorder=4)
        ax.scatter([yeni[0]], [yeni[1]], marker="*", s=420, color=P_YELLOW, edgecolor=TXT, linewidth=1, zorder=6, label="Yeni örnek")
    ax.set_xlabel("x₁ (1. özellik)"); ax.set_ylabel("x₂ (2. özellik)")
    ax.set_xlim(xx.min(), xx.max()); ax.set_ylim(yy.min(), yy.max())
    ax.set_title(baslik)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=8.5, frameon=False)
    return fig


def yorum_sinif(tr_, te):
    fark = tr_ - te
    if tr_ < 0.75 and te < 0.75:
        return "warning", ("**Eksik öğrenme (underfitting):** Model hem eğitim hem test verisinde zayıf. Sınır verinin şeklini "
                           "yakalayamıyor; modeli biraz daha karmaşık yapmayı deneyin.")
    if fark > 0.08:
        return "error", (f"**Ezber (aşırı öğrenme) belirtisi:** Eğitim başarısı testten {tr(fark * 100, 0)} puan yüksek. "
                         "Model gördüğü noktaları ezberlemiş. Sınırda küçük adacıklar ya da ince şeritler var mı? Bakın.")
    return "success", "**Dengeli görünüyor:** Eğitim ve test başarısı birbirine yakın; model yeni verilere de genelleyebiliyor."


def yorum_reg(r2_tr, r2_te):
    if r2_tr < 0.6 and r2_te < 0.6:
        return "warning", ("**Eksik öğrenme:** Model verinin şeklini yakalayamıyor (R² düşük). Modeli biraz daha esnek yapmayı deneyin.")
    if r2_tr - r2_te > 0.1:
        return "error", ("**Ezber belirtisi:** Eğitimde R² çok yüksek ama testte belirgin şekilde düşük. Eğri gürültüyü de takip ediyor.")
    return "success", "**Dengeli görünüyor:** Eğri verinin genel eğilimini izliyor; eğitim ve test hataları birbirine yakın."


def karmasiklik_ciz(TN, FP, FN, TP, pos, neg):
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    hucre = [(0, 1, "TN", TN, "Doğru negatif", HUCRE["ok"], GOOD), (1, 1, "FP", FP, "Yanlış pozitif\n(yanlış alarm)", HUCRE["fp"], AMBER),
             (0, 0, "FN", FN, "Yanlış negatif\n(kaçırılan)", HUCRE["fn"], RED), (1, 0, "TP", TP, "Doğru pozitif", HUCRE["ok"], GOOD)]
    for cx, cy, kisa, sayi, ad, bg, col in hucre:
        ax.add_patch(Rectangle((cx, cy), 1, 1, facecolor=bg, edgecolor=BGC, linewidth=4))
        ax.text(cx + 0.5, cy + 0.78, kisa, ha="center", va="center", fontsize=15, fontweight="bold", color=col)
        ax.text(cx + 0.5, cy + 0.52, str(sayi), ha="center", va="center", fontsize=26, fontweight="bold", color=TXT)
        ax.text(cx + 0.5, cy + 0.22, ad, ha="center", va="center", fontsize=8.5, color=SOFT)
    ax.set_xlim(0, 2); ax.set_ylim(0, 2)
    ax.set_xticks([0.5, 1.5]); ax.set_xticklabels([f'Tahmin: {neg}\n(negatif)', f'Tahmin: {pos}\n(pozitif)'])
    ax.set_yticks([0.5, 1.5]); ax.set_yticklabels([f'Gerçek: {pos}\n(pozitif)', f'Gerçek: {neg}\n(negatif)'])
    ax.tick_params(length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_title("Karmaşıklık matrisi (confusion matrix)")
    return fig


def metrik_yorumlari(TN, FP, FN, TP, sen):
    pos, neg = sen["pos"], sen["neg"]
    n = TN + FP + FN + TP
    acc = (TP + TN) / n if n else 0
    prec = TP / (TP + FP) if (TP + FP) else float("nan")
    rec = TP / (TP + FN) if (TP + FN) else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if (TP and (prec + rec)) else 0.0
    spec = TN / (TN + FP) if (TN + FP) else float("nan")
    st.markdown("#### Dört kutu ne anlatıyor?")
    k1, k2 = st.columns(2)
    k1.markdown(f'<div class="cell" style="background:{HUCRE["ok"]}"><b style="color:{GOOD}">TP = {TP} · Doğru pozitif</b><br>'
                f'Gerçekte <b>{pos}</b> olan {TP} örneğe model de "<b>{pos}</b>" dedi. Doğru alarm.</div>', unsafe_allow_html=True)
    k2.markdown(f'<div class="cell" style="background:{HUCRE["ok"]}"><b style="color:{GOOD}">TN = {TN} · Doğru negatif</b><br>'
                f'Gerçekte <b>{neg}</b> olan {TN} örneğe model de "<b>{neg}</b>" dedi.</div>', unsafe_allow_html=True)
    k1.markdown(f'<div class="cell" style="background:{HUCRE["fp"]}"><b style="color:{AMBER}">FP = {FP} · Yanlış pozitif (yanlış alarm)</b><br>'
                f'Gerçekte <b>{neg}</b> olan {FP} örneğe model yanlışlıkla "<b>{pos}</b>" dedi.<br><i>Sonucu:</i> {html_kalin(sen["fp"])}</div>',
                unsafe_allow_html=True)
    k2.markdown(f'<div class="cell" style="background:{HUCRE["fn"]}"><b style="color:{RED}">FN = {FN} · Yanlış negatif (kaçırılan)</b><br>'
                f'Gerçekte <b>{pos}</b> olan {FN} örneği model kaçırdı, "<b>{neg}</b>" dedi.<br><i>Sonucu:</i> {html_kalin(sen["fn"])}</div>',
                unsafe_allow_html=True)
    st.markdown("#### Metrikler: formül, hesap ve yorum")

    def satir(ad, formul, hesap, deger, yorum, vurgu=False):
        c1, c2, c3 = st.columns([1.1, 1.6, 3])
        c1.metric(ad + (" ⭐" if vurgu else ""), "—" if np.isnan(deger) else yuzde(deger))
        c2.latex(formul); c2.caption(hesap)
        c3.markdown(yorum)
    satir("Accuracy (doğruluk)", r"\frac{TP+TN}{TP+TN+FP+FN}", f"({TP}+{TN}) / {n}", acc,
          f"Tüm tahminlerin **{yuzde(acc, 0)}**'i doğru. Her 100 tahminden yaklaşık **{acc * 100:.0f}** tanesi isabetli. "
          "⚠️ Sınıflar dengesizse yanıltıcı olabilir (Metrik Laboratuvarı → Doğruluk tuzağı).")
    satir("Precision (kesinlik)", r"\frac{TP}{TP+FP}", f"{TP} / ({TP}+{FP})", prec,
          (f'Model "**{pos}**" dediğinde **{yuzde(prec, 0)}** oranında haklı. Her 10 alarmın yaklaşık **{prec * 10:.0f}**\'i gerçek.'
           if not np.isnan(prec) else f'Model hiç "{pos}" demedi; precision hesaplanamaz.'), vurgu=sen["odak"] == "precision")
    satir("Recall (duyarlılık)", r"\frac{TP}{TP+FN}", f"{TP} / ({TP}+{FN})", rec,
          (f'Gerçek **{pos}** örneklerin **{yuzde(rec, 0)}**\'ini yakaladı; **{yuzde(1 - rec, 0)}**\'i gözden kaçtı.'
           if not np.isnan(rec) else "Veride hiç pozitif örnek yok."), vurgu=sen["odak"] == "recall")
    satir("F1 skoru", r"2\cdot\frac{P\cdot R}{P+R}", "precision ve recall'un harmonik ortalaması", f1,
          "Precision ve recall'u **tek sayıda** birleştirir. İkisinden biri düşükse F1 de düşer. Dengesiz verilerde accuracy yerine tercih edilir.")
    satir("Specificity (özgüllük)", r"\frac{TN}{TN+FP}", f"{TN} / ({TN}+{FP})", spec,
          f'Gerçek **{neg}** örneklerin **{yuzde(spec, 0) if not np.isnan(spec) else "—"}**\'ine doğru olarak "{neg}" dedi.')
    st.info(f"⭐ Bu senaryoda en önemli metrik **{sen['odak']}**: " + (sen["fn"] if sen["odak"] == "recall" else sen["fp"]))


def roc_ciz(ax, y, skor, nokta=None, etiket="Model"):
    fpr, tpr, _ = roc_curve(y, skor)
    auc = roc_auc_score(y, skor)
    ax.fill_between(fpr, tpr, color=VURGU, alpha=0.15)
    ax.plot(fpr, tpr, color=VURGU, lw=2.4, label=f"{etiket} (AUC = {tr(auc, 3)})")
    ax.plot([0, 1], [0, 1], "--", color=GRAYC, label="Rastgele tahmin (AUC = 0,5)")
    if nokta is not None:
        ax.scatter([nokta[0]], [nokta[1]], s=140, color=P_YELLOW, edgecolor=TXT, zorder=5, label="Şu anki eşik")
    ax.set_xlabel("Yanlış pozitif oranı (FPR) = FP / (FP+TN)"); ax.set_ylabel("Doğru pozitif oranı (TPR = recall)")
    ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01, 1.01); ax.legend(frameon=False, fontsize=8.5, loc="lower right"); ax.grid(alpha=0.4)
    ax.set_title("ROC eğrisi")
    return auc


def auc_yorum(auc):
    if auc >= 0.9: d = "mükemmele yakın"
    elif auc >= 0.8: d = "iyi"
    elif auc >= 0.7: d = "orta"
    elif auc > 0.55: d = "zayıf"
    else: d = "yazı-turadan farksız"
    return (f"**AUC = {tr(auc, 3)} ({d}).** Rastgele seçilen bir pozitif örnek ile bir negatif örnek alırsak, modelin pozitif "
            f"örneğe daha yüksek skor verme olasılığı **{yuzde(auc, 0)}**. AUC eşikten bağımsızdır: modelin iki sınıfı **sıralama** "
            "becerisini ölçer.")


# ====================================================================== KENAR ÇUBUĞU
st.sidebar.title("🧪 ML Laboratuvarı")
BOLUMLER = ["🎯 Sınıflandırma", "📉 Regresyon", "🧮 Çoklu regresyon ve L1/L2", "🌳 Gini, entropi ve budama",
            "📏 Metrik Laboratuvarı", "🔍 Grid / Random Search", "🔵 Kümeleme", "🧭 PCA", "❓ Rehber"]
bolum = st.sidebar.radio("Bölüm", BOLUMLER)
st.sidebar.caption("🌗 Açık / koyu tema: sağ üstteki **⋮** menüsü → **Settings** → **Theme**.")
st.sidebar.markdown("---")

# ====================================================================== 1) SINIFLANDIRMA
if bolum == "🎯 Sınıflandırma":
    sb = st.sidebar
    sb.header("1) Veri")
    veri_turu = sb.selectbox("Veri şekli", ["İki ay (moons)", "İç içe halkalar (circles)", "İki küme (blobs)",
                                            "Doğrusal ayrılabilir", "Dengesiz veri (%15 pozitif)"])
    n = sb.slider("Örnek sayısı", 50, 1000, 300, 50)
    gurultu = sb.slider("Gürültü (karışıklık)", 0.0, 0.5, 0.25, 0.05, help="Arttıkça sınıflar birbirine karışır.")
    test_orani = sb.slider("Test oranı", 0.1, 0.5, 0.3, 0.05, help="Verinin bu kadarı modelden saklanır, sonra sınav olarak kullanılır.")
    tohum = sb.number_input("Rastgelelik tohumu (seed)", 0, 999, 7)
    sb.header("2) Algoritma")
    algo = sb.selectbox("Algoritma", S_ALGOS)
    sb.header("3) Hiperparametreler")
    params = sinif_panel(algo, sb)
    sb.header("4) Görünüm")
    olasilik = sb.checkbox("Olasılık tonlarını göster", False, help="Renk koyulaştıkça model daha emin.")
    test_goster = sb.checkbox("Test noktalarını göster", True)

    X, y = sinif_veri(veri_turu, n, gurultu, tohum)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_orani, random_state=42, stratify=y)
    model = sinif_model(algo, params).fit(Xtr, ytr)
    tr_acc = accuracy_score(ytr, model.predict(Xtr)); te_acc = accuracy_score(yte, model.predict(Xte))

    baslik_s, alt_s = S_HERO[algo]
    hero(f"Sınıflandırma · {algo}", baslik_s, alt_s)
    t1, t2, t3, t4 = st.tabs(["🎯 Karar sınırı", "🧮 Başarı metrikleri ve ROC", "📈 Hiperparametre etkisi", "⚖️ Karşılaştır"])

    with t1:
        yeni = komsular = destek = None
        sol, sag = st.columns([3, 2])
        with sag:
            st.markdown(S_ACIKLAMA[algo])
            st.caption("Renkler: **turuncu** = Sınıf 0, **mor** = Sınıf 1. Noktalar gerçek sınıfı, arka plan modelin tahminini gösterir.")
            c1, c2, c3 = st.columns(3)
            c1.metric("Eğitim doğruluğu", yuzde(tr_acc)); c2.metric("Test doğruluğu", yuzde(te_acc))
            c3.metric("Fark (puan)", f"{(tr_acc - te_acc) * 100:+.1f}".replace(".", ","))
            tur, mesaj = yorum_sinif(tr_acc, te_acc); getattr(st, tur)(mesaj)
            with st.expander("⭐ Yeni bir örnek ekle ve tahmini gör", expanded=(algo == "k-NN")):
                a1, a2 = st.columns(2)
                nx = a1.number_input("x₁ değeri", value=float(np.round(X[:, 0].mean(), 1)), step=0.1, format="%.1f")
                ny = a2.number_input("x₂ değeri", value=float(np.round(X[:, 1].mean(), 1)), step=0.1, format="%.1f")
                yeni = np.array([nx, ny])
                tahmin = int(model.predict(yeni.reshape(1, -1))[0])
                st.markdown("**Tahmin:** " + ("🟧 Sınıf 0 (turuncu bölge)" if tahmin == 0 else "🟪 Sınıf 1 (mor bölge)"))
                if hasattr(model, "predict_proba"):
                    pr = float(model.predict_proba(yeni.reshape(1, -1))[0, 1])
                    st.progress(pr, text=f"Sınıf 1 olasılığı: %{pr * 100:.0f}")
                if algo == "k-NN":
                    knn = model[-1] if hasattr(model, "steps") else model
                    q = model[0].transform(yeni.reshape(1, -1)) if hasattr(model, "steps") else yeni.reshape(1, -1)
                    _, idx = knn.kneighbors(q, n_neighbors=min(params["k"], 25))
                    komsular = Xtr[idx[0]]; oylar = ytr[idx[0]]
                    st.caption(f"Çizgiler en yakın {len(idx[0])} komşuyu gösteriyor"
                               f"{' (çizim için en fazla 25)' if params['k'] > 25 else ''}: "
                               f"{(oylar == 0).sum()} tanesi Sınıf 0, {(oylar == 1).sum()} tanesi Sınıf 1.")
            if algo == "SVM":
                destek = Xtr[model[-1].support_]
                st.info(f"Destek vektörü sayısı: **{len(destek)}** / {len(Xtr)}. C veya γ büyüdükçe bu sayı nasıl değişiyor?")
            if algo == "Naive Bayes":
                with st.expander("🧮 Bayes teoremi hesap makinesi (spam örneği)"):
                    st.latex(r"P(\text{spam}\mid\text{kelime})=\frac{P(\text{kelime}\mid\text{spam})\,P(\text{spam})}"
                             r"{P(\text{kelime}\mid\text{spam})P(\text{spam})+P(\text{kelime}\mid\text{normal})P(\text{normal})}")
                    b1, b2, b3 = st.columns(3)
                    ps = b1.slider("P(spam): e-postaların spam oranı", 0.01, 0.9, 0.3, 0.01)
                    pks = b2.slider('P("bedava" | spam)', 0.01, 1.0, 0.6, 0.01)
                    pkn = b3.slider('P("bedava" | normal)', 0.001, 1.0, 0.05, 0.001)
                    pay = pks * ps; payda = pay + pkn * (1 - ps); sonuc = pay / payda
                    st.markdown(f"= ({tr(pks, 2)} × {tr(ps, 2)}) / ({tr(pks, 2)} × {tr(ps, 2)} + {tr(pkn, 3)} × {tr(1 - ps, 2)}) "
                                f"= **{yuzde(sonuc)}**")
                    st.success(f'İçinde "bedava" geçen bir e-postanın spam olma olasılığı **{yuzde(sonuc, 0)}**. '
                               "Naive Bayes, birden çok kelime için bu olasılıkları **çarparak** (bağımsızlık varsayımı) hesaplar.")
            if algo == "AdaBoost":
                w = model.estimator_weights_[:min(10, len(model.estimator_weights_))]
                st.caption("İlk zayıf öğrenicilerin oylamadaki ağırlıkları: " + ", ".join(tr(v, 2) for v in w) +
                           ". Daha az hata yapan öğrenicinin sözü daha çok geçer.")
        with sol:
            goster(sinir_ciz(model, Xtr, ytr, Xte, yte, olasilik, test_goster, yeni, komsular, destek,
                             baslik=f"{algo} · eğitim %{tr_acc * 100:.0f} · test %{te_acc * 100:.0f}"))
        if algo == "Karar Ağacı":
            with st.expander("🌳 Ağacın kendisini göster"):
                derin = model.get_depth()
                if derin > 4:
                    st.warning(f"Ağaç {derin} kat derin; okunabilirlik için yalnızca ilk 4 katı çiziliyor.")
                with plt.style.context("default"):
                    fig2, ax2 = plt.subplots(figsize=(min(4 + 2.2 * min(derin, 4) ** 1.4, 22), 3 + 1.4 * min(derin, 4)),
                                             facecolor="white")
                    plot_tree(model, max_depth=4, feature_names=["x₁", "x₂"], class_names=["Sınıf 0", "Sınıf 1"],
                              filled=True, rounded=True, fontsize=8, ax=ax2)
                    goster(fig2)
                st.caption(f"Toplam yaprak sayısı: {model.get_n_leaves()} · Her yaprak, grafikteki bir dikdörtgen bölgedir.")

    with t2:
        st.markdown("Sınıflandırmada **Sınıf 1 = pozitif** (aradığımız şey), **Sınıf 0 = negatif** kabul edilir. Bir senaryo seçin; "
                    "metrikler **test verisi** üzerinden hesaplanır.")
        a, b = st.columns(2)
        sen = SENARYO[a.selectbox("Senaryo: Sınıf 1 neyi temsil etsin?", list(SENARYO), key="c_sen")]
        if hasattr(model, "predict_proba"):
            esik = b.slider("Karar eşiği", 0.05, 0.95, 0.5, 0.05,
                            help=f'Model "Sınıf 1 olasılığı ≥ eşik" ise "{sen["pos"]}" der. Eşiği düşürmek daha çok alarm demektir.')
            skor = model.predict_proba(Xte)[:, 1]; yp = (skor >= esik).astype(int)
        else:
            b.info("Bu model olasılık vermediği için eşik ayarlanamıyor (SVM). ROC için karar fonksiyonu kullanılıyor.")
            skor = model.decision_function(Xte); yp = model.predict(Xte); esik = None
        TN, FP, FN, TP = confusion_matrix(yte, yp, labels=[0, 1]).ravel()
        g1, g2, g3 = st.columns(3)
        with g1:
            goster(karmasiklik_ciz(TN, FP, FN, TP, sen["pos"], sen["neg"]))
        with g2:
            fig, ax = plt.subplots(figsize=(5.6, 4.6))
            tur_ = np.where((yte == 1) & (yp == 1), "TP", np.where((yte == 0) & (yp == 0), "TN", np.where((yte == 0) & (yp == 1), "FP", "FN")))
            stil = {"TP": (C1, "o", "TP"), "TN": (C0, "o", "TN"), "FP": (AMBER, "X", "FP (yanlış alarm)"), "FN": (HI, "X", "FN (kaçırılan)")}
            for k_, (c_, m_, l_) in stil.items():
                mk = tur_ == k_
                ax.scatter(Xte[mk, 0], Xte[mk, 1], c=c_, marker=m_, s=55 if m_ == "o" else 110, edgecolor=BGC, linewidth=0.6,
                           label=f"{l_}: {mk.sum()}")
            ax.set_title("Test noktaları hangi kutuya düştü?"); ax.set_xticks([]); ax.set_yticks([])
            ax.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2)
            goster(fig)
        with g3:
            fig, ax = plt.subplots(figsize=(5.6, 4.6))
            nokta = None
            if esik is not None:
                fp_ = FP / (FP + TN) if FP + TN else 0; tp_ = TP / (TP + FN) if TP + FN else 0; nokta = (fp_, tp_)
            auc = roc_ciz(ax, yte, skor, nokta, algo)
            goster(fig)
        st.markdown(auc_yorum(auc))
        if esik is not None:
            st.caption(f"Eşik = {tr(esik, 2)}. Eşiği düşürün: TP ve FP artar, FN azalır (recall ↑, precision ↓). ROC eğrisindeki "
                       "nokta da sağa-yukarı kayar.")
        metrik_yorumlari(TN, FP, FN, TP, sen)

    with t3:
        TARAMA = {"k-NN": ("k", list(range(1, 76, 2)), "k (komşu sayısı)"),
                  "Naive Bayes": ("var_smoothing", log_secenek(1e-9, 1.0, 10), "var_smoothing"),
                  "Karar Ağacı": ("max_depth", list(range(1, 21)), "max_depth"),
                  "Random Forest": ("n_estimators", [1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200], "n_estimators"),
                  "AdaBoost": ("n_estimators", [1, 2, 3, 5, 10, 20, 50, 100, 200], "n_estimators"),
                  "Gradient Boosting": ("n_estimators", [1, 2, 5, 10, 20, 50, 100, 200, 400], "n_estimators"),
                  "Lojistik Regresyon": ("degree", [1, 2, 3, 4, 5, 6], "Polinom derecesi"),
                  "SVM": ("gamma", log_secenek(0.01, 100, 13), "γ (gamma)"),
                  "XGBoost": ("n_estimators", [1, 2, 5, 10, 20, 50, 100, 200, 400], "n_estimators"),
                  "LightGBM": ("num_leaves", [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64], "num_leaves"),
                  "CatBoost": ("depth", list(range(1, 11)), "depth")}
        anahtar, degerler, etiket = TARAMA[algo]
        metrik_ad = st.radio("Hangi metrikle bakalım?", ["Accuracy", "F1", "Recall", "Precision"], horizontal=True)
        st.subheader(f"{algo}: {etiket} değiştikçe {metrik_ad} nasıl değişiyor?")

        @st.cache_data(show_spinner=False)
        def tarama_s(algo, sabit, anahtar, degerler, metrik_ad, veri_turu, n, gurultu, tohum, test_orani):
            fonk = {"Accuracy": accuracy_score, "F1": f1_score, "Recall": recall_score,
                    "Precision": lambda a, b: precision_score(a, b, zero_division=0)}[metrik_ad]
            X, y = sinif_veri(veri_turu, n, gurultu, tohum)
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_orani, random_state=42, stratify=y)
            a_, b_ = [], []
            for v in degerler:
                if algo == "k-NN" and v > len(Xtr): break
                p = dict(sabit); p[anahtar] = v
                m = sinif_model(algo, p).fit(Xtr, ytr)
                a_.append(fonk(ytr, m.predict(Xtr))); b_.append(fonk(yte, m.predict(Xte)))
            return a_, b_
        with st.spinner("Modeller eğitiliyor…"):
            trs, tes = tarama_s(algo, tuple(sorted(params.items())), anahtar, tuple(degerler), metrik_ad,
                                veri_turu, n, gurultu, tohum, test_orani)
        xs = degerler[:len(trs)]; en = int(np.argmax(tes))
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(range(len(xs)), np.array(trs) * 100, "o-", color=VURGU, label=f"Eğitim {metrik_ad}")
        ax.plot(range(len(xs)), np.array(tes) * 100, "s-", color=TEST_C, label=f"Test {metrik_ad}")
        ax.fill_between(range(len(xs)), np.array(tes) * 100, np.array(trs) * 100, color=VURGU, alpha=0.15, label="Aradaki boşluk = ezber miktarı")
        ax.axvline(en, color=HI, ls="--", lw=1.2)
        ax.annotate(f"En iyi test: {xs[en]}\n%{tes[en] * 100:.1f}", xy=(en, tes[en] * 100), xytext=(10, -40),
                    textcoords="offset points", fontsize=9, arrowprops=dict(arrowstyle="->", color=HI))
        ax.set_xticks(range(len(xs))); ax.set_xticklabels([str(v) for v in xs], rotation=45 if len(xs) > 12 else 0, fontsize=8)
        ax.set_xlabel(etiket); ax.set_ylabel(f"{metrik_ad} (%)"); ax.legend(frameon=False); ax.grid(alpha=0.4)
        goster(fig)
        st.markdown("**Nasıl okunur?** Pembe çizgi modelin gördüğü verideki başarı, öteki çizgi hiç görmediği (test) verideki başarı. "
                    "Aradaki boyalı boşluk büyüdükçe model **ezberliyor**. En iyi değer, **test çizgisinin en yüksek** olduğu yerdir.")

    with t4:
        st.caption("Kenar çubuğundaki veri kullanılır; her algoritma kendi varsayılan ayarlarıyla eğitilir.")
        VARS = {"k-NN": dict(k=15, weights="uniform", metric="euclidean", olcek=True), "Naive Bayes": dict(var_smoothing=1e-9),
                "Karar Ağacı": dict(max_depth=5, min_samples_leaf=1, criterion="gini"),
                "Random Forest": dict(n_estimators=200, max_depth=None, max_features="sqrt"),
                "AdaBoost": dict(n_estimators=100, learning_rate=1.0, max_depth=1),
                "Gradient Boosting": dict(n_estimators=150, learning_rate=0.1, max_depth=3, subsample=1.0),
                "Lojistik Regresyon": dict(C=1.0, degree=1), "SVM": dict(kernel="rbf", C=1.0, gamma=1.0, degree=3),
                "XGBoost": dict(n_estimators=200, learning_rate=0.1, max_depth=3, subsample=1.0),
                "LightGBM": dict(n_estimators=200, learning_rate=0.1, num_leaves=15, min_child_samples=10),
                "CatBoost": dict(iterations=200, learning_rate=0.1, depth=4)}
        if st.button("▶️ Karşılaştırmayı çalıştır", type="primary", key="c_cmp"):
            cols = 4; rows = (len(S_ALGOS) + cols - 1) // cols
            fig, axs = plt.subplots(rows, cols, figsize=(14, 3.4 * rows)); axs = np.array(axs).ravel()
            xx, yy = izgara(X, 150); G = np.c_[xx.ravel(), yy.ravel()]
            sonuc = []; bar = st.progress(0.0)
            for i, ad in enumerate(S_ALGOS):
                m = sinif_model(ad, VARS[ad]).fit(Xtr, ytr); p_ = m.predict(Xte)
                sonuc.append((ad, accuracy_score(ytr, m.predict(Xtr)), accuracy_score(yte, p_),
                              precision_score(yte, p_, zero_division=0), recall_score(yte, p_), f1_score(yte, p_)))
                ax = axs[i]; ax.contourf(xx, yy, m.predict(G).reshape(xx.shape), cmap=BG)
                ax.scatter(Xtr[:, 0], Xtr[:, 1], c=ytr, cmap=PT, s=8, edgecolor=BGC, linewidth=0.3)
                ax.set_title(f"{ad} · test %{sonuc[-1][2] * 100:.0f}", fontsize=11); ax.set_xticks([]); ax.set_yticks([])
                bar.progress((i + 1) / len(S_ALGOS))
            for j in range(len(S_ALGOS), len(axs)): axs[j].axis("off")
            goster(fig)
            st.dataframe(pd.DataFrame(sonuc, columns=["Algoritma", "Eğitim acc", "Test acc", "Precision", "Recall", "F1"])
                         .set_index("Algoritma").mul(100).round(1), width="stretch")
            st.caption("Değerler yüzdedir ve test verisi üzerindendir (eğitim acc hariç).")
        else:
            st.info("Butona basınca tüm algoritmalar aynı veride eğitilir ve karar sınırları yan yana çizilir.")

# ====================================================================== 2) REGRESYON
elif bolum == "📉 Regresyon":
    sb = st.sidebar
    sb.header("1) Veri")
    rveri = sb.selectbox("Senaryo", list(R_VERI)); info = R_VERI[rveri]
    n = sb.slider("Örnek sayısı", 30, 600, 150, 10)
    gurultu = sb.slider("Gürültü", 0.0, 1.0, 0.4, 0.05, help="Arttıkça noktalar eğrinin etrafına daha çok saçılır.")
    test_orani = sb.slider("Test oranı", 0.1, 0.5, 0.3, 0.05)
    tohum = sb.number_input("Rastgelelik tohumu (seed)", 0, 999, 7, key="r_seed")
    sb.header("2) Algoritma")
    ralgo = sb.selectbox("Algoritma", R_ALGOS)
    sb.header("3) Hiperparametreler")
    rp = reg_panel(ralgo, sb)
    sb.header("4) Görünüm")
    artik = sb.checkbox("Test hatalarını (artıkları) çizgiyle göster", True)

    X, y = reg_veri(rveri, n, gurultu, tohum)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_orani, random_state=42)
    rm = reg_model(ralgo, rp).fit(Xtr, ytr)
    ptr, pte = rm.predict(Xtr), rm.predict(Xte)
    M = {k: (f(ytr, ptr), f(yte, pte)) for k, f in [("MAE", mean_absolute_error), ("MSE", mean_squared_error), ("R2", r2_score)]}
    M["RMSE"] = (np.sqrt(M["MSE"][0]), np.sqrt(M["MSE"][1]))
    birim = info["birim"]
    hero(f"Regresyon · {ralgo} · {R_MOTTO[ralgo]}", info["soru"], info["alt"])
    t1, t2, t3, t4 = st.tabs(["📉 Tahmin eğrisi", "📏 Hata metrikleri (MAE, MSE, RMSE, R²)", "📈 Hiperparametre etkisi", "⚖️ Karşılaştır"])

    def reg_ciz(ax, model, baslik, artik_goster=True, kucuk=False, yeni=None, komsu=None):
        xs = np.linspace(X.min() - (X.max() - X.min()) * 0.03, X.max() + (X.max() - X.min()) * 0.03, 500).reshape(-1, 1)
        ys = model.predict(xs)
        ax.scatter(Xtr[:, 0], ytr, s=10 if kucuk else 22, color=GRAYC, alpha=0.8, label="Eğitim noktaları", zorder=2)
        if not kucuk:
            ax.scatter(Xte[:, 0], yte, s=36, marker="s", color=HI, edgecolor=BGC, linewidth=0.6, label="Test noktaları", zorder=3)
            if artik_goster:
                pt = model.predict(Xte)
                for xi, yi, pi in zip(Xte[:, 0], yte, pt):
                    ax.plot([xi, xi], [yi, pi], color=TEST_C, lw=1.2, zorder=2)
                ax.plot([], [], color=TEST_C, lw=1.2, label="Hata (gerçek − tahmin)")
        if ralgo == "SVR" and not kucuk:
            eps = rp["epsilon"] * model.transformer_.scale_[0]
            ax.plot(xs[:, 0], ys + eps, "--", color=VURGU, lw=1, alpha=0.8)
            ax.plot(xs[:, 0], ys - eps, "--", color=VURGU, lw=1, alpha=0.8, label=f"ε tüpü (±{tr(eps, 1)} {birim})")
        ax.plot(xs[:, 0], ys, color=VURGU, lw=2.6, label="Modelin tahmini", zorder=4)
        if yeni is not None:
            if komsu is not None:
                ax.scatter(komsu[0], komsu[1], s=150, facecolor="none", edgecolor=P_YELLOW, linewidth=2.2, zorder=5, label="Komşular")
            ax.scatter([yeni[0]], [yeni[1]], marker="*", s=380, color=P_YELLOW, edgecolor=TXT, zorder=6, label="Yeni örnek")
        ax.set_title(baslik, fontsize=11 if kucuk else 12)
        if kucuk:
            ax.set_xticks([]); ax.set_yticks([])
        else:
            ax.set_xlabel(info["x"]); ax.set_ylabel(info["y"])
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8.5, frameon=False)

    with t1:
        sol, sag = st.columns([3, 2])
        yeni = komsu = None
        with sag:
            st.markdown(R_ACIKLAMA[ralgo])
            c1, c2, c3 = st.columns(3)
            c1.metric("Test MAE", f"{tr(M['MAE'][1])} {birim}"); c2.metric("Test RMSE", f"{tr(M['RMSE'][1])} {birim}")
            c3.metric("Test R²", tr(M["R2"][1], 3))
            tur, mesaj = yorum_reg(M["R2"][0], M["R2"][1]); getattr(st, tur)(mesaj)
            st.markdown(f"**Kısaca:** Model yeni verilerde tahminlerinde ortalama **{tr(M['MAE'][1])} {birim}** yanılıyor.")
            with st.expander("⭐ Yeni bir değer gir, tahmini gör", expanded=True):
                xv = st.number_input(info["x"], value=float(np.round(np.median(X), 1)), step=0.5, format="%.1f")
                yv = float(rm.predict([[xv]])[0])
                st.markdown(f"**Tahmin:** {info['y'].split(' (')[0]} ≈ **{tr(yv)} {birim}**")
                yeni = (xv, yv)
                if ralgo == "k-NN Regresyon":
                    _, idx = rm.kneighbors([[xv]], n_neighbors=rp["k"])
                    komsu = (Xtr[idx[0], 0], ytr[idx[0]])
                    st.caption(f"Halkalı {rp['k']} komşunun ortalaması: "
                               f"{' + '.join(tr(v, 0) for v in ytr[idx[0]][:6])}{' + …' if rp['k'] > 6 else ''} → {tr(yv)} {birim}")
        with sol:
            fig, ax = plt.subplots(figsize=(7.4, 5.2))
            reg_ciz(ax, rm, f"{ralgo} · test RMSE {tr(M['RMSE'][1])} {birim} · R² {tr(M['R2'][1], 2)}", artik, yeni=yeni, komsu=komsu)
            goster(fig)

    with t2:
        st.markdown(f"Regresyonda tahmin bir **sayı** olduğu için \"doğru / yanlış\" yoktur; tahminin gerçekten **ne kadar uzak** olduğuna "
                    f"bakarız. Bu uzaklığa **hata** ya da **artık** denir: **hata = gerçek − tahmin**. Birim: **{birim}**.")
        tablo = pd.DataFrame({info["x"]: Xte[:, 0], "Gerçek": yte, "Tahmin": pte})
        tablo["Hata (gerçek − tahmin)"] = tablo["Gerçek"] - tablo["Tahmin"]
        tablo["|Hata|"] = tablo["Hata (gerçek − tahmin)"].abs(); tablo["Hata²"] = tablo["Hata (gerçek − tahmin)"] ** 2
        g = tablo.head(8).round(2)
        st.markdown("**İlk 8 test örneği üzerinden adım adım:**")
        st.dataframe(g, width="stretch", hide_index=True)
        ab, kare = g["|Hata|"].tolist(), g["Hata²"].tolist()
        c1, c2, c3 = st.columns(3)
        mae8, mse8 = np.mean(ab), np.mean(kare)
        c1.latex(r"MAE=\frac{1}{n}\sum|y-\hat y|"); c1.caption(f"({' + '.join(tr(v, 1) for v in ab)}) / 8 = **{tr(mae8, 2)}**")
        c2.latex(r"MSE=\frac{1}{n}\sum(y-\hat y)^2"); c2.caption(f"({' + '.join(tr(v, 0) for v in kare)}) / 8 = **{tr(mse8, 1)}**")
        c3.latex(r"RMSE=\sqrt{MSE}"); c3.caption(f"√{tr(mse8, 1)} = **{tr(np.sqrt(mse8), 2)}**")
        st.latex(r"R^2 = 1-\frac{\sum (y-\hat y)^2}{\sum (y-\bar y)^2}")
        st.markdown("---")
        st.markdown(f"**Tüm test verisi ({len(yte)} örnek) ve eğitim verisi için:**")
        df = pd.DataFrame({"Metrik": ["MAE", "MSE", "RMSE", "R²"], "Eğitim": [M["MAE"][0], M["MSE"][0], M["RMSE"][0], M["R2"][0]],
                           "Test": [M["MAE"][1], M["MSE"][1], M["RMSE"][1], M["R2"][1]],
                           "Birim": [birim, birim + "²", birim, "birimsiz (0–1)"]})
        st.dataframe(df.round(3), hide_index=True, width="stretch")
        oran = M["RMSE"][1] / M["MAE"][1] if M["MAE"][1] else 1
        st.markdown(f"""
| Metrik | Ne anlatır? | Bu modelde yorum |
|---|---|---|
| **MAE** (ortalama mutlak hata) | Hataların işaretini atıp ortalamasını alır. En kolay yorumlanan metrik; birimi hedefle aynı. | Model ortalama **{tr(M['MAE'][1])} {birim}** yanılıyor. |
| **MSE** (ortalama kare hata) | Hataların karesinin ortalaması. Büyük hataları çok daha ağır cezalandırır; birimi karedir. | {tr(M['MSE'][1])} {birim}². Modeller eğitilirken genellikle bu küçültülür. |
| **RMSE** (kök ortalama kare hata) | MSE'nin karekökü; birimi yeniden hedefle aynı. Büyük hatalara MAE'den daha duyarlıdır. | Tipik hata büyüklüğü **{tr(M['RMSE'][1])} {birim}**. RMSE/MAE = {tr(oran, 2)} → {"birkaç tahminde büyük hatalar var." if oran > 1.35 else "hatalar benzer büyüklükte, aşırı uç hata yok."} |
| **R²** (belirlilik katsayısı) | Verideki değişkenliğin ne kadarını açıkladığımızı gösterir. 1 = mükemmel, 0 = sadece ortalamayı söylemekle aynı, negatif = ortalamadan bile kötü. | Model, değişkenliğin **%{max(M['R2'][1], 0) * 100:.0f}**'ini açıklıyor. |
""")
        st.info("Hangi hatayı seçmeli? Büyük hatalar özellikle kötüyse (60 dakikalık gecikme müşteriyi kaybettirir) **RMSE**, her dakikanın "
                "eşit önemli olduğu durumda **MAE** daha uygundur.")
        fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
        axs[0].scatter(yte, pte, color=TEST_C, s=26)
        lo, hi = min(yte.min(), pte.min()), max(yte.max(), pte.max())
        axs[0].plot([lo, hi], [lo, hi], "--", color=VURGU, label="Mükemmel tahmin (y = ŷ)")
        axs[0].set_xlabel(f"Gerçek ({birim})"); axs[0].set_ylabel(f"Tahmin ({birim})"); axs[0].legend(frameon=False, fontsize=8.5)
        axs[0].set_title("Gerçek – tahmin grafiği")
        axs[1].hist(yte - pte, bins=20, color=LILA, edgecolor=BGC); axs[1].axvline(0, color=VURGU, ls="--")
        axs[1].set_xlabel(f"Hata = gerçek − tahmin ({birim})"); axs[1].set_ylabel("Örnek sayısı"); axs[1].set_title("Hataların dağılımı")
        goster(fig)
        st.caption("Soldaki grafikte noktalar kesikli çizgiye ne kadar yakınsa tahminler o kadar iyi. Sağda hatalar 0 etrafında dar ve "
                   "simetrik toplanmışsa model sistematik olarak fazla/az tahmin etmiyor demektir.")

    with t3:
        TAR_R = {"Doğrusal Regresyon": ("degree", list(range(1, 16)), "Polinom derecesi"),
                 "k-NN Regresyon": ("k", list(range(1, 61, 2)), "k (komşu sayısı)"),
                 "Karar Ağacı Regresyon": ("max_depth", list(range(1, 16)), "max_depth"),
                 "Random Forest Regresyon": ("n_estimators", [1, 2, 3, 5, 8, 12, 20, 30, 50, 100, 200], "n_estimators"),
                 "AdaBoost Regresyon": ("n_estimators", [1, 2, 3, 5, 10, 20, 50, 100, 200], "n_estimators"),
                 "Gradient Boosting Regresyon": ("n_estimators", [1, 2, 5, 10, 20, 50, 100, 200, 400], "n_estimators"),
                 "SVR": ("C", log_secenek(0.01, 1000, 11), "C"),
                 "XGBoost Regresyon": ("n_estimators", [1, 2, 5, 10, 20, 50, 100, 200, 400], "n_estimators"),
                 "LightGBM Regresyon": ("num_leaves", [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64], "num_leaves"),
                 "CatBoost Regresyon": ("depth", list(range(1, 11)), "depth")}
        anahtar, degerler, etiket = TAR_R[ralgo]
        st.subheader(f"{ralgo}: {etiket} değiştikçe hata nasıl değişiyor?")

        @st.cache_data(show_spinner=False)
        def tarama_r(ralgo, sabit, anahtar, degerler, rveri, n, gurultu, tohum, test_orani):
            X, y = reg_veri(rveri, n, gurultu, tohum)
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_orani, random_state=42)
            a_, b_ = [], []
            for v in degerler:
                if ralgo == "k-NN Regresyon" and v > len(Xtr): break
                p = dict(sabit); p[anahtar] = v
                m = reg_model(ralgo, p).fit(Xtr, ytr)
                a_.append(np.sqrt(mean_squared_error(ytr, m.predict(Xtr)))); b_.append(np.sqrt(mean_squared_error(yte, m.predict(Xte))))
            return a_, b_
        with st.spinner("Modeller eğitiliyor…"):
            trs, tes = tarama_r(ralgo, tuple(sorted(rp.items())), anahtar, tuple(degerler), rveri, n, gurultu, tohum, test_orani)
        xs = degerler[:len(trs)]; en = int(np.argmin(tes))
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(range(len(xs)), trs, "o-", color=VURGU, label="Eğitim RMSE")
        ax.plot(range(len(xs)), tes, "s-", color=TEST_C, label="Test RMSE")
        ax.fill_between(range(len(xs)), trs, tes, color=VURGU, alpha=0.15, label="Aradaki boşluk = ezber miktarı")
        ax.axvline(en, color=HI, ls="--", lw=1.2)
        ax.annotate(f"En düşük test hatası: {xs[en]}\n{tr(tes[en])} {birim}", xy=(en, tes[en]), xytext=(10, 30),
                    textcoords="offset points", fontsize=9, arrowprops=dict(arrowstyle="->", color=HI))
        ax.set_xticks(range(len(xs))); ax.set_xticklabels([str(v) for v in xs], rotation=45 if len(xs) > 12 else 0, fontsize=8)
        ax.set_xlabel(etiket); ax.set_ylabel(f"RMSE ({birim})"); ax.legend(frameon=False); ax.grid(alpha=0.4)
        ax.set_ylim(0, max(np.percentile(tes, 90) * 1.5, max(trs) * 1.05))
        goster(fig)
        st.markdown("**Dikkat: Regresyonda hata ne kadar düşükse o kadar iyi.** En iyi değer, test çizgisinin **en alçak** olduğu yer. "
                    "Eğitim hatası sıfıra yaklaşırken test hatası yükseliyorsa model ezberliyor.")

    with t4:
        VARS_R = {"Doğrusal Regresyon": dict(degree=1, reg="Yok", alpha=0.01), "k-NN Regresyon": dict(k=10, weights="uniform"),
                  "Karar Ağacı Regresyon": dict(max_depth=4, min_samples_leaf=1), "Random Forest Regresyon": dict(n_estimators=200, max_depth=None),
                  "AdaBoost Regresyon": dict(n_estimators=50, learning_rate=1.0, max_depth=3),
                  "Gradient Boosting Regresyon": dict(n_estimators=150, learning_rate=0.1, max_depth=3),
                  "SVR": dict(kernel="rbf", C=10.0, epsilon=0.1, gamma=1.0),
                  "XGBoost Regresyon": dict(n_estimators=200, learning_rate=0.1, max_depth=3),
                  "LightGBM Regresyon": dict(n_estimators=200, learning_rate=0.1, num_leaves=15, min_child_samples=10),
                  "CatBoost Regresyon": dict(iterations=200, learning_rate=0.1, depth=4)}
        if st.button("▶️ Karşılaştırmayı çalıştır", type="primary", key="r_cmp"):
            cols = 4; rows = (len(R_ALGOS) + cols - 1) // cols
            fig, axs = plt.subplots(rows, cols, figsize=(14, 3.2 * rows)); axs = np.array(axs).ravel()
            sonuc = []; bar = st.progress(0.0)
            for i, ad in enumerate(R_ALGOS):
                m = reg_model(ad, VARS_R[ad]).fit(Xtr, ytr); p_ = m.predict(Xte)
                sonuc.append((ad, mean_absolute_error(yte, p_), np.sqrt(mean_squared_error(yte, p_)), r2_score(yte, p_)))
                reg_ciz(axs[i], m, f"{ad.replace(' Regresyon', '')} · RMSE {tr(sonuc[-1][2])}", kucuk=True)
                bar.progress((i + 1) / len(R_ALGOS))
            for j in range(len(R_ALGOS), len(axs)): axs[j].axis("off")
            goster(fig)
            st.dataframe(pd.DataFrame(sonuc, columns=["Algoritma", f"MAE ({birim})", f"RMSE ({birim})", "R²"])
                         .set_index("Algoritma").round(3).sort_values(f"RMSE ({birim})"), width="stretch")
            st.markdown("Eğrilerin şekline bakın: **doğrusal regresyon** düz, **ağaçlar** basamaklı, **k-NN** ve **SVR** yumuşak. "
                        "Senaryoyu \"Günlük trafik\" yapıp tekrar çalıştırın: düz çizgi ne yapıyor?")
        else:
            st.info("Butona basınca tüm regresyon algoritmaları aynı veride eğitilir ve tahmin eğrileri yan yana çizilir.")

# ====================================================================== 3) ÇOKLU REGRESYON VE L1/L2
elif bolum == "🧮 Çoklu regresyon ve L1/L2":
    hero("Çoklu regresyon · Ridge · Lasso", "Ev <i>kaç para?</i>",
         "Fiyatı tek bir özelliğe değil, metrekareye, oda sayısına, bina yaşına, merkeze uzaklığa… birlikte bakarak tahmin ediyoruz.")
    sb = st.sidebar
    sb.header("Veri")
    n = sb.slider("Ev sayısı", 40, 1000, 120, 10)
    gurultu = sb.slider("Gürültü", 0.0, 1.0, 0.5, 0.05)
    anlamsiz = sb.slider("Anlamsız özellik sayısı", 0, 10, 4,
                         help="Fiyatla hiçbir ilgisi olmayan rastgele sütunlar (kapı numarası gibi). Lasso bunları sıfırlayabiliyor mu?")
    tohum = sb.number_input("Rastgelelik tohumu (seed)", 0, 999, 3, key="m_seed")

    @st.cache_data
    def ev_veri(n, gurultu, anlamsiz, tohum):
        rng = np.random.default_rng(tohum)
        m2 = rng.uniform(50, 220, n); oda = np.clip(np.round(m2 / 40 + rng.normal(0, 0.7, n)), 1, 7)
        yas = rng.uniform(0, 40, n); uzak = rng.uniform(0.5, 25, n); kat = rng.integers(0, 12, n).astype(float)
        fiyat = 400 + 15 * m2 + 120 * oda - 25 * yas - 60 * uzak + 30 * kat + rng.normal(0, 150 + gurultu * 600, n)
        df = pd.DataFrame({"Metrekare": m2, "Oda sayısı": oda, "Bina yaşı": yas, "Merkeze uzaklık (km)": uzak, "Kat": kat})
        adlar = ["Kapı numarası", "Sahibin doğum ayı", "Şanslı sayı", "Komşunun kedi sayısı", "Plaka son hanesi",
                 "Zil sesi no", "Perde rengi kodu", "Mahalle harf sırası", "Rastgele 9", "Rastgele 10"]
        for i in range(anlamsiz):
            df[adlar[i]] = rng.normal(0, 1, n) * 10 + 50
        return df, fiyat
    df, yev = ev_veri(n, gurultu, anlamsiz, tohum)
    Xtr, Xte, ytr, yte = train_test_split(df, yev, test_size=0.3, random_state=42)
    k1, k2 = st.tabs(["📐 Basit ve çoklu regresyon", "🎚️ L1 / L2 düzenlileştirme (Ridge, Lasso)"])

    with k1:
        st.markdown("Veri setinden ilk satırlar (fiyat **bin TL**):")
        st.dataframe(df.assign(**{"Fiyat (bin TL)": yev}).head(6).round(1), hide_index=True, width="stretch")
        tek = st.selectbox("Basit regresyon için tek bir özellik seçin", list(df.columns), index=0)
        basit = LinearRegression().fit(Xtr[[tek]], ytr)
        coklu = LinearRegression().fit(Xtr, ytr)
        r2b, r2c = r2_score(yte, basit.predict(Xte[[tek]])), r2_score(yte, coklu.predict(Xte))
        rb, rc = np.sqrt(mean_squared_error(yte, basit.predict(Xte[[tek]]))), np.sqrt(mean_squared_error(yte, coklu.predict(Xte)))
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"##### Basit regresyon: yalnızca *{tek}*")
            st.latex(rf"\hat y = {basit.intercept_:.1f} {'+' if basit.coef_[0] >= 0 else '-'} {abs(basit.coef_[0]):.2f}\cdot x")
            q1, q2 = st.columns(2); q1.metric("Test R²", tr(r2b, 3)); q2.metric("Test RMSE", f"{tr(rb, 0)} bin TL")
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            ax.scatter(Xtr[tek], ytr, s=12, color=GRAYC, label="Eğitim"); ax.scatter(Xte[tek], yte, s=18, color=TEST_C, label="Test")
            xs = np.linspace(df[tek].min(), df[tek].max(), 100)
            ax.plot(xs, basit.predict(pd.DataFrame({tek: xs})), color=VURGU, lw=2.5, label="Tahmin")
            ax.set_xlabel(tek); ax.set_ylabel("Fiyat (bin TL)"); ax.legend(frameon=False, fontsize=8)
            goster(fig)
        with c2:
            st.markdown(f"##### Çoklu regresyon: {df.shape[1]} özelliğin hepsi")
            st.latex(r"\hat y = b_0 + b_1 x_1 + b_2 x_2 + \dots + b_p x_p")
            q1, q2 = st.columns(2); q1.metric("Test R²", tr(r2c, 3)); q2.metric("Test RMSE", f"{tr(rc, 0)} bin TL")
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            ax.scatter(yte, coklu.predict(Xte), s=18, color=TEST_C)
            lo, hi = yev.min(), yev.max(); ax.plot([lo, hi], [lo, hi], "--", color=VURGU, label="Mükemmel tahmin")
            ax.set_xlabel("Gerçek fiyat"); ax.set_ylabel("Tahmin"); ax.legend(frameon=False, fontsize=8); ax.set_title("Gerçek – tahmin (test)")
            goster(fig)
        st.success(f"Tek özellikle R² = {tr(r2b, 2)}, tüm özelliklerle R² = {tr(r2c, 2)}. Daha çok bilgi kullanınca fiyattaki değişkenliğin "
                   f"çok daha büyük kısmını açıklayabildik.")
        st.markdown("##### Katsayıları yorumlamak")
        kt = pd.DataFrame({"Özellik": df.columns, "Katsayı (b)": coklu.coef_})
        kt["Yorum"] = [f"Diğer her şey sabitken, {c.lower()} 1 birim artarsa fiyat yaklaşık {tr(abs(b), 1)} bin TL "
                       f"{'artar' if b > 0 else 'azalır'}." for c, b in zip(kt["Özellik"], kt["Katsayı (b)"])]
        st.dataframe(kt.round(2), hide_index=True, width="stretch")
        st.caption("Veriyi biz ürettik; gerçek katsayılar: metrekare +15, oda +120, bina yaşı −25, uzaklık −60, kat +30, anlamsız sütunlar 0. "
                   "Model bunlara ne kadar yaklaştı? Anlamsız sütunların katsayıları tam sıfır değil: model gürültüyü de biraz öğreniyor.")

    with k2:
        st.markdown("Model eğitilirken hataya bir de **katsayıların büyüklüğü için ceza** eklenir. Böylece model gereksiz büyük katsayılar "
                    "kullanamaz; aşırı öğrenme azalır.")
        a1, a2, a3 = st.columns(3)
        a1.latex(r"\text{Ridge (L2)}: \ \sum(y-\hat y)^2 + \alpha\sum b_j^2")
        a2.latex(r"\text{Lasso (L1)}: \ \sum(y-\hat y)^2 + \alpha\sum |b_j|")
        a3.latex(r"\text{ElasticNet}: \ \text{L1} + \text{L2}")
        b1, b2 = st.columns([1, 2])
        tur = b1.radio("Düzenlileştirme türü", ["Ridge (L2)", "Lasso (L1)", "ElasticNet (L1+L2)"])
        alpha = b2.select_slider("α (ceza gücü)", log_secenek(0.001, 1000, 19), value=1.0)
        sc = StandardScaler().fit(Xtr); Xs_tr, Xs_te = sc.transform(Xtr), sc.transform(Xte)
        ols = LinearRegression().fit(Xs_tr, ytr)
        reg = duzenli(tur, alpha).fit(Xs_tr, ytr)
        c1, c2, c3 = st.columns(3)
        c1.metric("Test RMSE (cezasız)", f"{tr(np.sqrt(mean_squared_error(yte, ols.predict(Xs_te))), 0)}")
        c2.metric(f"Test RMSE ({tur.split(' ')[0]})", f"{tr(np.sqrt(mean_squared_error(yte, reg.predict(Xs_te))), 0)}")
        c3.metric("Sıfırlanan katsayı sayısı", int(np.sum(np.abs(reg.coef_) < 1e-6)))
        fig, ax = plt.subplots(figsize=(11, 3.8))
        xi = np.arange(df.shape[1])
        ax.bar(xi - 0.2, ols.coef_, 0.4, color=GRAYC, label="Cezasız (OLS)")
        renk = [VURGU if abs(v) > 1e-6 else RED for v in reg.coef_]
        ax.bar(xi + 0.2, reg.coef_, 0.4, color=renk, label=f"{tur} (α = {alpha:g})")
        for i, v in enumerate(reg.coef_):
            if abs(v) < 1e-6:
                ax.text(i + 0.2, 0, "0", ha="center", va="bottom", fontsize=9, color=RED, fontweight="bold")
        ax.axhline(0, color=GRAYC, lw=0.8)
        ax.set_xticks(xi); ax.set_xticklabels(df.columns, rotation=30, ha="right", fontsize=8.5)
        ax.set_ylabel("Standartlaştırılmış katsayı"); ax.legend(frameon=False); ax.set_title("Katsayılar: ceza öncesi ve sonrası")
        goster(fig)

        @st.cache_data(show_spinner=False)
        def yollar(Xs, y):
            al = np.logspace(-3, 3, 40)
            r = np.array([Ridge(alpha=a).fit(Xs, y).coef_ for a in al])
            l = np.array([Lasso(alpha=a, max_iter=50000).fit(Xs, y).coef_ for a in al])
            return al, r, l
        al, rpath, lpath = yollar(Xs_tr, ytr)
        fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
        for ax, P_, ad in [(axs[0], rpath, "Ridge (L2)"), (axs[1], lpath, "Lasso (L1)")]:
            for j in range(P_.shape[1]):
                anl = j >= 5
                ax.plot(al, P_[:, j], color=GRAYC if anl else KM_COLORS[j % 8], lw=1 if anl else 2,
                        ls="--" if anl else "-", label=None if anl else df.columns[j])
            ax.axvline(alpha, color=HI, ls=":", lw=1.5); ax.set_xscale("log"); ax.set_xlabel("α"); ax.set_title(f"{ad}: katsayı yolları")
            ax.grid(alpha=0.4)
        axs[0].set_ylabel("Katsayı"); axs[0].legend(frameon=False, fontsize=7.5, loc="upper right")
        goster(fig)
        st.markdown("""
- **Ridge (L2):** α arttıkça bütün katsayılar **birlikte küçülür ama sıfır olmaz**. Birbiriyle ilişkili özellikler olduğunda (metrekare ve oda sayısı gibi) katsayıları dengeler.
- **Lasso (L1):** α arttıkça önemsiz katsayılar **tam sıfıra iner**; yani Lasso aynı zamanda **özellik seçimi** yapar. Kesikli gri çizgiler anlamsız sütunlar: Lasso'da çok erken sıfırlanıyorlar.
- **α çok büyükse** önemli katsayılar da sıfırlanır, model **eksik öğrenir** (test RMSE artar). **α çok küçükse** ceza etkisizdir.
- **Neden standartlaştırma?** Ceza katsayıların büyüklüğüne bakar; metrekare (50–220) ile kat (0–11) farklı ölçekteyse ceza adil olmaz.
""")
        st.info("Deney: Anlamsız özellik sayısını 10 yapın ve ev sayısını 40'a düşürün. Cezasız modelin test hatası nasıl? Lasso ile α = 10 civarında ne oluyor?")

# ====================================================================== 4) GINI, ENTROPİ VE BUDAMA
elif bolum == "🌳 Gini, entropi ve budama":
    hero("Karar ağaçları", "Hangi soru <i>önce sorulur?</i>",
         "Ağaç her adımda grupları en çok \"saflaştıran\" soruyu seçer. Safsızlığı Gini indeksi ya da entropiyle ölçeriz.")
    g1, g2, g3 = st.tabs(["🧮 Hesap makinesi", "🎾 Hangi özellik köke? (bilgi kazancı)", "✂️ Budama"])

    def gini(c):
        c = np.array(c, float); s = c.sum()
        return 0.0 if s == 0 else 1 - ((c / s) ** 2).sum()

    def entropi(c):
        c = np.array(c, float); s = c.sum()
        if s == 0: return 0.0
        p = c[c > 0] / s
        return float(-(p * np.log2(p)).sum())

    with g1:
        st.markdown("Bir düğümü iki çocuğa bölüyoruz. Her çocukta kaç **Evet** ve kaç **Hayır** olduğunu ayarlayın.")
        f1, f2 = st.columns(2)
        with f1:
            st.markdown("**Sol çocuk** (soruya \"evet\" diyenler)")
            le = st.slider("Sol: Evet sayısı", 0, 30, 8); lh = st.slider("Sol: Hayır sayısı", 0, 30, 2)
        with f2:
            st.markdown("**Sağ çocuk** (soruya \"hayır\" diyenler)")
            re_ = st.slider("Sağ: Evet sayısı", 0, 30, 2); rh = st.slider("Sağ: Hayır sayısı", 0, 30, 8)
        pe, ph = le + re_, lh + rh; N = pe + ph
        if N == 0 or (le + lh) == 0 or (re_ + rh) == 0:
            st.warning("Her iki çocukta da en az bir örnek olmalı.")
        else:
            nl, nr = le + lh, re_ + rh
            Gp, Gl, Gr = gini([pe, ph]), gini([le, lh]), gini([re_, rh])
            Ep, El, Er = entropi([pe, ph]), entropi([le, lh]), entropi([re_, rh])
            Gw, Ew = nl / N * Gl + nr / N * Gr, nl / N * El + nr / N * Er
            fig, ax = plt.subplots(figsize=(10, 2.8))
            for x0, (e, h, ad) in zip([0, 3.5, 7], [(pe, ph, f"Ebeveyn ({N})"), (le, lh, f"Sol ({nl})"), (re_, rh, f"Sağ ({nr})")]):
                t = e + h
                ax.barh(0, e / t * 3, left=x0, color=C1, height=0.6); ax.barh(0, h / t * 3, left=x0 + e / t * 3, color=C0, height=0.6)
                ax.text(x0 + 1.5, 0.55, ad, ha="center", fontsize=11, fontweight="bold")
                ax.text(x0 + 1.5, -0.6, f"Evet {e} · Hayır {h}", ha="center", fontsize=9, color=SOFT)
            ax.set_xlim(-0.2, 10.2); ax.set_ylim(-1, 1); ax.axis("off")
            ax.annotate("", xy=(3.4, 0), xytext=(3.05, 0), arrowprops=dict(arrowstyle="->", color=GRAYC))
            ax.set_title("Mor = Evet, turuncu = Hayır")
            goster(fig)
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("##### Gini indeksi")
                st.latex(r"Gini = 1 - \sum p_i^2")
                st.markdown(f"- Ebeveyn: 1 − ({pe}/{N})² − ({ph}/{N})² = **{tr(Gp, 3)}**\n"
                            f"- Sol: 1 − ({le}/{nl})² − ({lh}/{nl})² = **{tr(Gl, 3)}**\n"
                            f"- Sağ: 1 − ({re_}/{nr})² − ({rh}/{nr})² = **{tr(Gr, 3)}**\n"
                            f"- Ağırlıklı: {nl}/{N}·{tr(Gl, 3)} + {nr}/{N}·{tr(Gr, 3)} = **{tr(Gw, 3)}**")
                st.metric("Gini azalması", tr(Gp - Gw, 3))
            with c2:
                st.markdown("##### Entropi ve bilgi kazancı")
                st.latex(r"H = -\sum p_i \log_2 p_i")
                st.markdown(f"- Ebeveyn: **{tr(Ep, 3)}** bit\n- Sol: **{tr(El, 3)}** bit\n- Sağ: **{tr(Er, 3)}** bit\n"
                            f"- Ağırlıklı: {nl}/{N}·{tr(El, 3)} + {nr}/{N}·{tr(Er, 3)} = **{tr(Ew, 3)}**")
                st.metric("Bilgi kazancı (IG)", f"{tr(Ep - Ew, 3)} bit")
            st.info("Gini: 0 = tamamen saf (hepsi aynı sınıf), 0,5 = iki sınıf yarı yarıya (en karışık). Entropi: 0 = saf, 1 bit = en karışık. "
                    "Ağaç, **azalması / kazancı en büyük** olan soruyu seçer. Sol çocuğu 10 Evet 0 Hayır yapıp sonucu görün.")

    with g2:
        tenis = pd.DataFrame([
            ["Güneşli", "Sıcak", "Yüksek", "Zayıf", "Hayır"], ["Güneşli", "Sıcak", "Yüksek", "Güçlü", "Hayır"],
            ["Bulutlu", "Sıcak", "Yüksek", "Zayıf", "Evet"], ["Yağmurlu", "Ilık", "Yüksek", "Zayıf", "Evet"],
            ["Yağmurlu", "Serin", "Normal", "Zayıf", "Evet"], ["Yağmurlu", "Serin", "Normal", "Güçlü", "Hayır"],
            ["Bulutlu", "Serin", "Normal", "Güçlü", "Evet"], ["Güneşli", "Ilık", "Yüksek", "Zayıf", "Hayır"],
            ["Güneşli", "Serin", "Normal", "Zayıf", "Evet"], ["Yağmurlu", "Ilık", "Normal", "Zayıf", "Evet"],
            ["Güneşli", "Ilık", "Normal", "Güçlü", "Evet"], ["Bulutlu", "Ilık", "Yüksek", "Güçlü", "Evet"],
            ["Bulutlu", "Sıcak", "Normal", "Zayıf", "Evet"], ["Yağmurlu", "Ilık", "Yüksek", "Güçlü", "Hayır"]],
            columns=["Hava", "Sıcaklık", "Nem", "Rüzgar", "Tenis oynar mı?"])
        st.markdown("Klasik **\"tenis oynar mı?\"** veri seti (14 gün). Ağacın köküne hangi soru konmalı?")
        st.dataframe(tenis, hide_index=True, width="stretch", height=260)
        hedef = tenis["Tenis oynar mı?"]
        Ep = entropi(hedef.value_counts().values); Gp = gini(hedef.value_counts().values)
        sonuc = []
        for oz in ["Hava", "Sıcaklık", "Nem", "Rüzgar"]:
            Ew = Gw = 0
            for v, grp in tenis.groupby(oz):
                c = grp["Tenis oynar mı?"].value_counts().reindex(["Evet", "Hayır"], fill_value=0).values
                Ew += len(grp) / 14 * entropi(c); Gw += len(grp) / 14 * gini(c)
            sonuc.append((oz, Ep - Ew, Gp - Gw))
        s_df = pd.DataFrame(sonuc, columns=["Özellik", "Bilgi kazancı (bit)", "Gini azalması"]).sort_values("Bilgi kazancı (bit)", ascending=False)
        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown(f"Ebeveyn: 9 Evet, 5 Hayır → entropi **{tr(Ep, 3)}** bit, Gini **{tr(Gp, 3)}**")
            st.dataframe(s_df.round(3), hide_index=True, width="stretch")
            st.success(f"Kök düğüm: **{s_df.iloc[0, 0]}**. Bu soru veriyi en saf gruplara ayırıyor.")
        with c2:
            fig, ax = plt.subplots(figsize=(5.5, 3.2))
            ax.barh(s_df["Özellik"][::-1], s_df["Bilgi kazancı (bit)"][::-1], color=[VURGU if i == len(s_df) - 1 else GRAYC for i in range(len(s_df))])
            ax.set_xlabel("Bilgi kazancı (bit)"); ax.set_title("Hangi soru daha çok bilgi veriyor?")
            goster(fig)
        detay = st.selectbox("Bir özelliğin hesabını adım adım gör", ["Hava", "Sıcaklık", "Nem", "Rüzgar"])
        satirlar = []
        for v, grp in tenis.groupby(detay):
            c = grp["Tenis oynar mı?"].value_counts().reindex(["Evet", "Hayır"], fill_value=0).values
            satirlar.append((v, int(c[0]), int(c[1]), len(grp), entropi(c), gini(c)))
        d_df = pd.DataFrame(satirlar, columns=[detay, "Evet", "Hayır", "Toplam", "Entropi", "Gini"])
        st.dataframe(d_df.round(3), hide_index=True, width="stretch")
        agirlik = " + ".join(f"{r[3]}/14·{tr(r[4], 3)}" for r in satirlar)
        st.markdown(f"Ağırlıklı entropi = {agirlik} = **{tr(sum(r[3] / 14 * r[4] for r in satirlar), 3)}** → "
                    f"bilgi kazancı = {tr(Ep, 3)} − {tr(sum(r[3] / 14 * r[4] for r in satirlar), 3)} = "
                    f"**{tr(Ep - sum(r[3] / 14 * r[4] for r in satirlar), 3)}** bit")
        st.caption("Hava = Bulutlu olan 4 günün hepsinde tenis oynanmış: entropisi 0 (tamamen saf). Hava'nın kazancının yüksek olmasının sebebi bu.")

    with g3:
        st.markdown("**Budama**, ağacın gereksiz dallarını keserek ezberi azaltır. Ön budama: `max_depth`, `min_samples_leaf` gibi sınırlarla "
                    "ağacı baştan küçük tutmak. **Son budama (maliyet-karmaşıklık budaması)**: ağacı tam büyütüp, az katkı sağlayan dalları "
                    "**ccp_alpha** cezasıyla kesmek.")
        st.latex(r"R_\alpha(T) = R(T) + \alpha \cdot |\text{yaprak sayısı}|")
        gr = st.slider("Gürültü", 0.0, 0.5, 0.3, 0.05, key="b_noise")
        X, y = make_moons(n_samples=400, noise=gr, random_state=7)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

        @st.cache_data
        def budama_yolu(Xtr, ytr, Xte, yte):
            yol = DecisionTreeClassifier(random_state=0).cost_complexity_pruning_path(Xtr, ytr)
            als = np.unique(np.round(yol.ccp_alphas, 4))
            sonuc = []
            for a in als:
                m = DecisionTreeClassifier(random_state=0, ccp_alpha=a).fit(Xtr, ytr)
                sonuc.append((a, m.get_n_leaves(), accuracy_score(ytr, m.predict(Xtr)), accuracy_score(yte, m.predict(Xte))))
            return pd.DataFrame(sonuc, columns=["alpha", "yaprak", "egitim", "test"])
        yol = budama_yolu(Xtr, ytr, Xte, yte)
        alpha = st.select_slider("ccp_alpha", options=list(yol["alpha"]), value=yol["alpha"].iloc[0], format_func=lambda v: f"{v:.4f}")
        m = DecisionTreeClassifier(random_state=0, ccp_alpha=alpha).fit(Xtr, ytr)
        tra, tea = accuracy_score(ytr, m.predict(Xtr)), accuracy_score(yte, m.predict(Xte))
        q1, q2, q3 = st.columns(3)
        q1.metric("Yaprak sayısı", m.get_n_leaves()); q2.metric("Eğitim doğruluğu", yuzde(tra)); q3.metric("Test doğruluğu", yuzde(tea))
        c1, c2 = st.columns(2)
        with c1:
            goster(sinir_ciz(m, Xtr, ytr, Xte, yte, baslik=f"ccp_alpha = {alpha:.4f} · {m.get_n_leaves()} yaprak", figsize=(6.2, 4.8)))
        with c2:
            fig, ax = plt.subplots(figsize=(6.2, 4.8))
            ax.plot(yol["alpha"], yol["egitim"] * 100, "o-", color=VURGU, ms=4, label="Eğitim")
            ax.plot(yol["alpha"], yol["test"] * 100, "s-", color=TEST_C, ms=4, label="Test")
            ax.axvline(alpha, color=HI, ls="--"); ax.set_xscale("symlog", linthresh=1e-3)
            ax2 = ax.twinx(); ax2.plot(yol["alpha"], yol["yaprak"], color=GRAYC, lw=1, ls=":"); ax2.set_ylabel("Yaprak sayısı", color=GRAYC)
            ax2.tick_params(colors=GRAYC)
            ax.set_xlabel("ccp_alpha"); ax.set_ylabel("Doğruluk (%)"); ax.legend(frameon=False, loc="lower left"); ax.grid(alpha=0.4)
            ax.set_title("Budama arttıkça: yaprak ↓, eğitim ↓, test ?")
            goster(fig)
        en = yol.loc[yol["test"].idxmax()]
        st.success(f"Bu veride en iyi test doğruluğu **ccp_alpha ≈ {en['alpha']:.4f}** ile ({int(en['yaprak'])} yaprak, test {yuzde(en['test'])}). "
                   "α = 0'da ağaç tamamen büyümüş ve ezberliyor; α çok büyükse ağaç tek yaprağa iner ve hiçbir şey öğrenemez.")

# ====================================================================== 5) METRİK LABORATUVARI
elif bolum == "📏 Metrik Laboratuvarı":
    hero("Model değerlendirme", "Model ne kadar <i>iyi?</i>",
         "Bir modeli tek bir sayıyla değerlendirmek yanıltıcı olabilir. Sayıları kendiniz değiştirip metriklerin nasıl tepki verdiğini görün.")
    m1, m2, m3, m4, m5, m6 = st.tabs(["🧮 TP, TN, FP, FN ve eşik", "📈 ROC – AUC", "⚠️ Doğruluk tuzağı", "📏 MAE, MSE, RMSE",
                                      "🔁 Çapraz doğrulama", "⚖️ Yanlılık – varyans"])

    def skorlar(ayirt):
        rng = np.random.default_rng(3)
        z_neg, z_pos = rng.normal(0, 1, 80), rng.normal(0, 1, 20)
        return np.clip(50 - ayirt * 8 + z_neg * 12, 0, 100), np.clip(50 + ayirt * 8 + z_pos * 12, 0, 100)

    with m1:
        a, b, c = st.columns(3)
        sen = SENARYO[a.selectbox("Senaryo", list(SENARYO), key="m_sen")]
        ayirt = b.slider("Modelin ayırt etme gücü", 0.0, 3.0, 1.5, 0.1, help="0 = model iki grubu hiç ayıramıyor (yazı tura).")
        esik = c.slider("Karar eşiği (skor)", 0, 100, 50, 1, help=f'Skoru eşiğin üstünde olanlara model "{sen["pos"]}" der.')
        skor_neg, skor_pos = skorlar(ayirt); n_neg, n_pos = 80, 20
        TP = int((skor_pos >= esik).sum()); FN = n_pos - TP; FP = int((skor_neg >= esik).sum()); TN = n_neg - FP
        st.markdown(f"**100 örnek** var: gerçekte **{n_pos}** tanesi *{sen['pos']}*, **{n_neg}** tanesi *{sen['neg']}*. Model her örneğe "
                    "0–100 arası bir **risk skoru** veriyor; eşiğin üstündekilere pozitif diyor.")
        g1, g2 = st.columns([3, 2])
        with g1:
            fig, ax = plt.subplots(figsize=(7.5, 3.8))
            bins = np.linspace(0, 100, 26)
            ax.hist(skor_neg, bins=bins, color=LILA, alpha=0.75, label=f"Gerçekte {sen['neg']} ({n_neg})")
            ax.hist(skor_pos, bins=bins, color=P_ROSE, alpha=0.8, label=f"Gerçekte {sen['pos']} ({n_pos})")
            ax.axvline(esik, color=P_YELLOW if KOYU else P_ORANGE, lw=3)
            ym = ax.get_ylim()[1]
            ax.text(esik + 1, ym * 0.93, f'eşik = {esik}\n→ sağı "{sen["pos"]}"', fontsize=9)
            ax.text(2, ym * 0.93, f'← solu "{sen["neg"]}"', fontsize=9)
            ax.set_xlabel("Modelin verdiği risk skoru"); ax.set_ylabel("Örnek sayısı"); ax.legend(frameon=False, fontsize=8.5, loc="center right")
            ax.set_title("Skor dağılımı ve eşik")
            goster(fig)
            st.caption("Pembe çubukların eşiğin **sağında** kalanları TP, **solunda** kalanları FN. Mor çubukların **sağında** kalanları FP, "
                       "**solunda** kalanları TN.")
        with g2:
            goster(karmasiklik_ciz(TN, FP, FN, TP, sen["pos"], sen["neg"]))
        fig, ax = plt.subplots(figsize=(10, 1.9))
        kat = ["TP"] * TP + ["FN"] * FN + ["FP"] * FP + ["TN"] * TN
        renk = {"TP": P_ROSE, "FN": "#FF8FA3" if KOYU else "#F4A3B4", "FP": LILA, "TN": GRID}
        for i, k_ in enumerate(kat):
            ax.add_patch(Rectangle((i % 50, 1 - i // 50), 0.86, 0.8, color=renk[k_]))
            if k_ in ("FN", "FP"):
                ax.text(i % 50 + 0.43, 1 - i // 50 + 0.4, "✕", ha="center", va="center", fontsize=7, color=BGC)
        ax.set_xlim(0, 50); ax.set_ylim(0, 2); ax.axis("off")
        ax.set_title(f"100 örneğin her biri bir kare · TP {TP} · FN {FN} · FP {FP} · TN {TN}", fontsize=10)
        goster(fig)
        st.caption("Koyu pembe = TP, açık pembe ✕ = FN (kaçırılan hasta), mor ✕ = FP (yanlış alarm), soluk = TN. ✕ işaretliler hatalı tahminlerdir.")
        metrik_yorumlari(TN, FP, FN, TP, sen)
        st.markdown("#### Eşik değişince precision ve recall nasıl değişiyor?")
        es = np.arange(0, 101, 2); P_, R_ = [], []
        for e_ in es:
            tp = (skor_pos >= e_).sum(); fp = (skor_neg >= e_).sum()
            P_.append(tp / (tp + fp) if tp + fp else np.nan); R_.append(tp / n_pos)
        fig, ax = plt.subplots(figsize=(9, 3.4))
        ax.plot(es, np.array(P_) * 100, color=TEST_C, lw=2.2, label="Precision")
        ax.plot(es, np.array(R_) * 100, color=P_ROSE, lw=2.2, label="Recall")
        ax.axvline(esik, color=HI, lw=1.5, ls="--", label="Şu anki eşik")
        ax.set_xlabel("Eşik"); ax.set_ylabel("%"); ax.legend(frameon=False); ax.grid(alpha=0.4)
        goster(fig)
        st.markdown("Eşiği **düşürmek** daha çok alarm demektir: kaçırılan azalır (**recall ↑**) ama yanlış alarm artar (**precision ↓**). "
                    "Eşik, **hangi hatanın daha pahalı olduğuna** göre seçilir. Ayırt etme gücünü artırınca iki eğri birlikte yükselir.")

    with m2:
        st.markdown("**ROC eğrisi**, eşiği 100'den 0'a indirirken her eşikte **TPR (recall)** ve **FPR (yanlış alarm oranı)** değerlerini çizer. "
                    "**AUC**, eğrinin altındaki alandır.")
        a, b = st.columns(2)
        ayirt = a.slider("Modelin ayırt etme gücü", 0.0, 3.0, 1.5, 0.1, key="roc_ay")
        esik = b.slider("Eşik (skor)", 0, 100, 50, 1, key="roc_es")
        skor_neg, skor_pos = skorlar(ayirt)
        yy = np.r_[np.zeros(80), np.ones(20)]; ss = np.r_[skor_neg, skor_pos]
        tpr = (skor_pos >= esik).mean(); fpr = (skor_neg >= esik).mean()
        c1, c2 = st.columns([3, 2])
        with c1:
            fig, ax = plt.subplots(figsize=(6.5, 5))
            auc = roc_ciz(ax, yy, ss, (fpr, tpr), "Model")
            goster(fig)
        with c2:
            st.metric("AUC", tr(auc, 3))
            st.metric("Bu eşikte TPR (recall)", yuzde(tpr, 0)); st.metric("Bu eşikte FPR", yuzde(fpr, 0))
            st.markdown(auc_yorum(auc))
        st.markdown("""
- **Sol alt köşe (0, 0):** Eşik çok yüksek, model hiç kimseye "pozitif" demiyor: hiç yanlış alarm yok ama hiçbir pozitifi de yakalamıyor.
- **Sağ üst köşe (1, 1):** Eşik çok düşük, herkese "pozitif" diyor: bütün pozitifler yakalanıyor ama bütün negatifler de yanlış alarm.
- **Sol üst köşe (0, 1):** Mükemmel model. Eğri bu köşeye ne kadar yakınsa model o kadar iyi.
- **Kesikli çapraz çizgi:** Yazı tura atan model (AUC = 0,5). Ayırt etme gücünü 0 yapıp deneyin.
""")

    with m3:
        st.markdown("**Senaryo:** 1000 kişiyi nadir görülen bir hastalık için tarıyoruz. Bir öğrenci hiç model kurmadan \"**herkese sağlıklı de**\" "
                    "diyen tembel bir kural yazıyor. Diğeri gerçek bir model eğitiyor (hastaların %80'ini yakalıyor, sağlıklıların %90'ına doğru olarak "
                    "sağlıklı diyor).")
        oran = st.slider("Hastalığın görülme oranı (%)", 1, 50, 5)
        N = 1000; P = round(N * oran / 100); Ng = N - P
        tembel = dict(TP=0, FN=P, FP=0, TN=Ng)
        tp = round(P * 0.8); tn = round(Ng * 0.9)
        gercek = dict(TP=tp, FN=P - tp, FP=Ng - tn, TN=tn)

        def ozet(d):
            acc = (d["TP"] + d["TN"]) / N
            prec = d["TP"] / (d["TP"] + d["FP"]) if d["TP"] + d["FP"] else float("nan")
            rec = d["TP"] / (d["TP"] + d["FN"]) if d["TP"] + d["FN"] else float("nan")
            return acc, prec, rec, (2 * prec * rec / (prec + rec) if d["TP"] else 0.0)
        a1, a2 = st.columns(2)
        for col, ad, d in [(a1, "😴 Tembel kural: herkese \"sağlıklı\"", tembel), (a2, "🧠 Gerçek model", gercek)]:
            with col:
                st.markdown(f"##### {ad}")
                st.markdown(f"TP = **{d['TP']}** · FN = **{d['FN']}** · FP = **{d['FP']}** · TN = **{d['TN']}**")
                acc, prec, rec, f1 = ozet(d)
                q1, q2, q3, q4 = st.columns(4)
                q1.metric("Accuracy", yuzde(acc)); q2.metric("Precision", "—" if np.isnan(prec) else yuzde(prec))
                q3.metric("Recall", yuzde(rec)); q4.metric("F1", yuzde(f1))
        acc_t, acc_g = ozet(tembel)[0], ozet(gercek)[0]
        if acc_t >= acc_g:
            st.error(f"Tembel kuralın doğruluğu **{yuzde(acc_t)}**, gerçek modelinki **{yuzde(acc_g)}**. Accuracy'ye bakan biri tembel kuralı "
                     f"seçerdi! Ama tembel kural **{P} hastanın hiçbirini bulamıyor** (recall = %0). Sınıflar dengesizken accuracy tek başına "
                     "yanıltıcıdır; **recall, precision, F1 ve AUC**'ye bakılmalıdır.")
        else:
            st.success(f"Hastalık oranı %{oran} olunca tembel kuralın doğruluğu ({yuzde(acc_t)}) gerçek modelin ({yuzde(acc_g)}) altına düştü. "
                       "Oranı %5'e indirip tekrar bakın: tuzak orada belirginleşiyor.")

    with m4:
        st.markdown("**Senaryo:** Bir model 6 evin fiyatını (bin TL) tahmin etti. **Tahmin** sütunundaki değerleri değiştirip metriklerin nasıl "
                    "tepki verdiğini izleyin.")
        if "evler" not in st.session_state:
            st.session_state.evler = pd.DataFrame({"Ev": [f"Ev {i}" for i in range(1, 7)], "Gerçek": [2400, 3100, 1850, 4200, 2900, 3600],
                                                   "Tahmin": [2500, 3000, 2000, 4000, 3100, 3500]})
        buyuk = st.checkbox("Son evde çok büyük bir hata yap (aykırı hata)", False)
        df = st.data_editor(st.session_state.evler, disabled=["Ev", "Gerçek"], hide_index=True, width="stretch", key="ev_ed").copy()
        if buyuk:
            df.loc[5, "Tahmin"] = 2000
            st.caption("Ev 6 için tahmin 2000'e çekildi (gerçek 3600): tek bir büyük hata.")
        df["Hata"] = df["Gerçek"] - df["Tahmin"]; df["|Hata|"] = df["Hata"].abs(); df["Hata²"] = df["Hata"] ** 2
        st.dataframe(df, hide_index=True, width="stretch")
        mae = df["|Hata|"].mean(); mse = df["Hata²"].mean(); rmse = np.sqrt(mse); r2 = r2_score(df["Gerçek"], df["Tahmin"])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("MAE", f"{tr(mae, 0)} bin TL"); c1.caption(f"({' + '.join(str(int(v)) for v in df['|Hata|'])}) / 6")
        c2.metric("MSE", f"{tr(mse, 0)}"); c2.caption("(bin TL)² · kareli birim")
        c3.metric("RMSE", f"{tr(rmse, 0)} bin TL"); c3.caption(f"√{tr(mse, 0)}")
        c4.metric("R²", tr(r2, 3))
        fig, ax = plt.subplots(figsize=(9, 3.2))
        xi = np.arange(6)
        ax.bar(xi - 0.2, df["|Hata|"], 0.4, color=LILA, label="|Hata|")
        ax.bar(xi + 0.2, df["Hata²"] / max(df["Hata²"].max(), 1) * max(df["|Hata|"].max(), 1), 0.4, color=TEST_C, label="Hata² (aynı ölçeğe sığdırılmış)")
        ax.axhline(mae, color=LILA, ls="--", lw=1.4, label=f"MAE = {tr(mae, 0)}")
        ax.axhline(rmse, color=P_ROSE, ls="--", lw=1.4, label=f"RMSE = {tr(rmse, 0)}")
        ax.set_xticks(xi); ax.set_xticklabels(df["Ev"]); ax.legend(frameon=False, fontsize=8.5, ncol=2); ax.set_ylabel("bin TL")
        goster(fig)
        st.markdown(f"""
- **MAE = {tr(mae, 0)} bin TL:** Model bir evin fiyatını ortalama {tr(mae, 0)} bin TL yanlış tahmin ediyor. Her hata eşit ağırlıkta.
- **MSE = {tr(mse, 0)}:** Hatalar **kare** alındığı için birim (bin TL)² oldu; tek başına yorumlamak zor ama büyük hataları çok büyütür.
- **RMSE = {tr(rmse, 0)} bin TL:** MSE'nin karekökü; birim yeniden bin TL. RMSE her zaman MAE'ye eşit ya da ondan büyüktür.
- **RMSE − MAE = {tr(rmse - mae, 0)}:** Fark büyükse bazı tahminlerde büyük hatalar var demektir. Kutuyu işaretleyip tek bir büyük hata ekleyin: **RMSE, MAE'den çok daha fazla artar.**
- **R² = {tr(r2, 3)}:** Fiyatlardaki değişkenliğin %{max(r2, 0) * 100:.0f}'ini açıklıyoruz. Herkese ortalama fiyatı söyleseydik R² = 0 olurdu.
""")

    with m5:
        st.markdown("Veriyi bir kez eğitim/test diye bölmek **şansa** bağlıdır: test kısmına kolay örnekler düşerse model olduğundan iyi görünür. "
                    "**k katlı çapraz doğrulamada** veri k parçaya bölünür; her parça sırayla bir kez test olur, sonuçların ortalaması alınır.")
        a, b, c = st.columns(3)
        kfold = a.slider("Kat sayısı (k)", 2, 10, 5)
        cv_model = b.selectbox("Model", ["k-NN (k=15)", "Karar Ağacı (derinlik 5)", "Lojistik Regresyon"])
        cv_n = c.slider("Örnek sayısı", 60, 600, 150, 30)
        X, y = make_moons(n_samples=cv_n, noise=0.3, random_state=1)
        mdl = {"k-NN (k=15)": make_pipeline(StandardScaler(), KNeighborsClassifier(15)),
               "Karar Ağacı (derinlik 5)": DecisionTreeClassifier(max_depth=5, random_state=0),
               "Lojistik Regresyon": LogisticRegression()}[cv_model]
        fig, ax = plt.subplots(figsize=(10, 0.45 * kfold + 0.8))
        for f in range(kfold):
            for j in range(kfold):
                ax.add_patch(Rectangle((j, kfold - 1 - f), 0.95, 0.8, color=VURGU if j == f else GRID))
            ax.text(-0.15, kfold - 1 - f + 0.4, f"{f + 1}. tur", ha="right", va="center", fontsize=9)
        ax.set_xlim(-1.2, kfold); ax.set_ylim(-0.2, kfold); ax.axis("off")
        ax.set_title("Her turda pembe parça test, diğerleri eğitim", fontsize=10)
        goster(fig)
        cvs = cross_val_score(mdl, X, y, cv=StratifiedKFold(kfold, shuffle=True, random_state=0))

        @st.cache_data
        def tek_bolmeler(cv_model, cv_n):
            X, y = make_moons(n_samples=cv_n, noise=0.3, random_state=1)
            out = []
            for sd in range(40):
                Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.3, random_state=sd, stratify=y)
                m_ = {"k-NN (k=15)": make_pipeline(StandardScaler(), KNeighborsClassifier(15)),
                      "Karar Ağacı (derinlik 5)": DecisionTreeClassifier(max_depth=5, random_state=0),
                      "Lojistik Regresyon": LogisticRegression()}[cv_model].fit(Xa, ya)
                out.append(accuracy_score(yb, m_.predict(Xb)))
            return np.array(out)
        tb = tek_bolmeler(cv_model, cv_n)
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            ax.bar(range(1, kfold + 1), cvs * 100, color=VURGU)
            ax.axhline(cvs.mean() * 100, color=HI, ls="--", label=f"Ortalama %{cvs.mean() * 100:.1f}")
            ax.set_xlabel("Tur"); ax.set_ylabel("Doğruluk (%)"); ax.set_ylim(max(0, cvs.min() * 100 - 15), 100); ax.legend(frameon=False)
            ax.set_title(f"{kfold} katlı çapraz doğrulama")
            goster(fig)
            st.metric("CV sonucu", f"%{cvs.mean() * 100:.1f} ± {cvs.std() * 100:.1f}")
        with c2:
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            ax.hist(tb * 100, bins=12, color=LILA, edgecolor=BGC)
            ax.axvline(cvs.mean() * 100, color=HI, ls="--", label="CV ortalaması")
            ax.set_xlabel("Tek bölmede test doğruluğu (%)"); ax.set_ylabel("Kaç kez"); ax.legend(frameon=False)
            ax.set_title("Aynı modeli 40 farklı rastgele bölmeyle test etseydik")
            goster(fig)
            st.metric("Tek bölmenin aralığı", f"%{tb.min() * 100:.0f} – %{tb.max() * 100:.0f}")
        st.info(f"Tek bir rastgele bölme şansa göre %{tb.min() * 100:.0f} ile %{tb.max() * 100:.0f} arasında herhangi bir sonuç verebilirdi. "
                "Çapraz doğrulama bu şansı ortalamayla azaltır ve **± standart sapmayla** sonucun ne kadar güvenilir olduğunu da söyler. "
                "Örnek sayısını azaltın: dağılım daha da genişliyor.")

    with m6:
        st.markdown("Aynı model türünü, gerçek dünyadan **farklı küçük örneklemlerle** tekrar tekrar eğitelim. **Yanlılık (bias):** modelin "
                    "ortalamada gerçekten ne kadar uzak olduğu. **Varyans:** veri değişince tahminin ne kadar oynadığı.")
        derece = st.slider("Polinom derecesi (model karmaşıklığı)", 1, 15, 3)

        @st.cache_data
        def bias_var():
            rng = np.random.default_rng(0)
            f = lambda x: np.sin(1.4 * x) + 0.3 * x
            xg = np.linspace(0, 5, 200); sig = 0.35
            sonuc, egriler = [], {}
            for d in range(1, 16):
                P_ = []
                for b in range(60):
                    x = rng.uniform(0, 5, 25); yv = f(x) + rng.normal(0, sig, 25)
                    m_ = make_pipeline(PolynomialFeatures(d, include_bias=False), StandardScaler(), LinearRegression()).fit(x[:, None], yv)
                    P_.append(m_.predict(xg[:, None]))
                P_ = np.clip(np.array(P_), -6, 8)
                b2 = np.mean((P_.mean(0) - f(xg)) ** 2); var = np.mean(P_.var(0))
                sonuc.append((d, b2, var, b2 + var + sig ** 2)); egriler[d] = P_[:25]
            return xg, f(xg), pd.DataFrame(sonuc, columns=["d", "bias2", "var", "toplam"]), egriler, sig
        xg, fg, bv, egr, sig = bias_var()
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(6, 4.2))
            for e in egr[derece]:
                ax.plot(xg, e, color=VURGU, alpha=0.25, lw=1)
            ax.plot(xg, egr[derece].mean(0), color=TEST_C, lw=2.5, label="Ortalama tahmin")
            ax.plot(xg, fg, "--", color=HI, lw=2, label="Gerçek ilişki")
            ax.set_ylim(-2, 3.5); ax.legend(frameon=False, fontsize=8.5); ax.set_title(f"Derece {derece}: 25 farklı örneklemle eğitilen modeller")
            goster(fig)
        with c2:
            fig, ax = plt.subplots(figsize=(6, 4.2))
            ax.plot(bv["d"], bv["bias2"], "o-", color=TEST_C, label="Yanlılık²")
            ax.plot(bv["d"], bv["var"], "s-", color=VURGU, label="Varyans")
            ax.plot(bv["d"], bv["toplam"], "^-", color=HI, label="Toplam hata")
            ax.axvline(derece, color=GRAYC, ls=":"); ax.set_yscale("log"); ax.set_xlabel("Polinom derecesi"); ax.legend(frameon=False)
            ax.set_title("Yanlılık – varyans dengesi"); ax.grid(alpha=0.4)
            goster(fig)
        r = bv[bv["d"] == derece].iloc[0]
        q1, q2, q3 = st.columns(3)
        q1.metric("Yanlılık²", tr(r["bias2"], 3)); q2.metric("Varyans", tr(r["var"], 3)); q3.metric("Toplam beklenen hata", tr(r["toplam"], 3))
        st.latex(r"\text{Beklenen hata} = \text{Yanlılık}^2 + \text{Varyans} + \text{indirgenemez gürültü}")
        st.markdown("""
- **Derece 1 (basit model):** Eğriler birbirine çok benziyor (**düşük varyans**) ama hepsi gerçek ilişkiden uzak (**yüksek yanlılık**) → **eksik öğrenme**.
- **Derece 12–15 (karmaşık model):** Ortalama tahmin gerçeğe yakın (**düşük yanlılık**) ama her örneklemde eğri bambaşka (**yüksek varyans**) → **aşırı öğrenme**.
- **Orta karmaşıklık:** Toplam hatanın en düşük olduğu yer. Model seçmek bu dengeyi bulmaktır.
""")

# ====================================================================== 6) GRID / RANDOM SEARCH
elif bolum == "🔍 Grid / Random Search":
    hero("Hiperparametre optimizasyonu", "En iyi ayarı <i>nasıl buluruz?</i>",
         "Her hiperparametre kombinasyonunu çapraz doğrulamayla deneyip en iyisini seçeriz: ya hepsini sırayla (Grid Search) ya da rastgele bir kısmını (Random Search).")
    sb = st.sidebar
    sb.header("Ayarlar")
    gmodel = sb.selectbox("Model", ["SVM (RBF)", "Random Forest", "k-NN"])
    cvk = sb.slider("Çapraz doğrulama kat sayısı", 2, 10, 5)
    n_iter = sb.slider("Random Search deneme sayısı", 5, 60, 15)
    g_noise = sb.slider("Veri gürültüsü", 0.1, 0.5, 0.3, 0.05)
    X, y = make_moons(n_samples=300, noise=g_noise, random_state=7)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    if gmodel == "SVM (RBF)":
        p1, p2 = "svc__C", "svc__gamma"; n1, n2 = "C", "γ (gamma)"
        v1 = st.multiselect("C değerleri", [0.01, 0.1, 1, 10, 100, 1000], [0.1, 1, 10, 100])
        v2 = st.multiselect("γ değerleri", [0.01, 0.1, 1, 10, 100], [0.1, 1, 10])
        pipe = make_pipeline(StandardScaler(), SVC())
        dag = {p1: loguniform(1e-2, 1e3), p2: loguniform(1e-2, 1e2)}; logx = logy = True
    elif gmodel == "Random Forest":
        p1, p2 = "randomforestclassifier__max_depth", "randomforestclassifier__n_estimators"; n1, n2 = "max_depth", "n_estimators"
        v1 = st.multiselect("max_depth değerleri", [1, 2, 3, 4, 6, 8, 12, 20], [2, 4, 8, 20])
        v2 = st.multiselect("n_estimators değerleri", [5, 10, 25, 50, 100, 200], [10, 50, 100])
        pipe = make_pipeline(RandomForestClassifier(random_state=0, n_jobs=-1))
        dag = {p1: randint(1, 21), p2: randint(5, 201)}; logx, logy = False, False
    else:
        p1, p2 = "kneighborsclassifier__n_neighbors", "kneighborsclassifier__weights"; n1, n2 = "n_neighbors", "weights"
        v1 = st.multiselect("k değerleri", [1, 3, 5, 9, 15, 25, 41, 61], [1, 5, 15, 41])
        v2 = st.multiselect("weights", ["uniform", "distance"], ["uniform", "distance"])
        pipe = make_pipeline(StandardScaler(), KNeighborsClassifier())
        dag = {p1: randint(1, 80), p2: ["uniform", "distance"]}; logx, logy = False, False
    if not v1 or not v2:
        st.warning("Her iki hiperparametre için en az bir değer seçin.")
        st.stop()
    v1, v2 = sorted(v1, key=lambda v: (str(type(v)), v)), sorted(v2, key=lambda v: (str(type(v)), v))

    @st.cache_data(show_spinner=False)
    def grid_calis(gmodel, v1, v2, cvk, g_noise):
        gs = GridSearchCV(pipe, {p1: list(v1), p2: list(v2)}, cv=StratifiedKFold(cvk, shuffle=True, random_state=0), n_jobs=-1).fit(Xtr, ytr)
        res = pd.DataFrame(gs.cv_results_)
        return res[["param_" + p1, "param_" + p2, "mean_test_score", "std_test_score"]], gs.best_params_, gs.best_score_, \
            accuracy_score(yte, gs.predict(Xte))

    @st.cache_data(show_spinner=False)
    def random_calis(gmodel, n_iter, cvk, g_noise):
        rs = RandomizedSearchCV(pipe, dag, n_iter=n_iter, cv=StratifiedKFold(cvk, shuffle=True, random_state=0), random_state=0,
                                n_jobs=-1).fit(Xtr, ytr)
        res = pd.DataFrame(rs.cv_results_)
        return res[["param_" + p1, "param_" + p2, "mean_test_score"]], rs.best_params_, rs.best_score_, accuracy_score(yte, rs.predict(Xte))
    with st.spinner("Kombinasyonlar deneniyor…"):
        gres, gbest, gscore, gtest = grid_calis(gmodel, tuple(v1), tuple(v2), cvk, g_noise)
        rres, rbest, rscore, rtest = random_calis(gmodel, n_iter, cvk, g_noise)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"##### Grid Search: {len(v1)} × {len(v2)} = **{len(v1) * len(v2)}** kombinasyon × {cvk} kat = **{len(v1) * len(v2) * cvk}** eğitim")
        M_ = np.zeros((len(v2), len(v1)))
        for _, r in gres.iterrows():
            M_[v2.index(r["param_" + p2]), v1.index(r["param_" + p1])] = r["mean_test_score"]
        fig, ax = plt.subplots(figsize=(6, 4.4))
        cmap = LinearSegmentedColormap.from_list("gb", [BGC, P_PURPLE, P_ROSE, P_ORANGE, P_YELLOW])
        im = ax.imshow(M_ * 100, cmap=cmap, aspect="auto", origin="lower")
        for i in range(len(v2)):
            for j in range(len(v1)):
                ax.text(j, i, f"{M_[i, j] * 100:.1f}", ha="center", va="center", fontsize=9,
                        color="#1E1A4D" if M_[i, j] > (M_.min() + M_.max()) / 2 else "#FFFFFF")
        bi, bj = np.unravel_index(M_.argmax(), M_.shape)
        ax.add_patch(Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False, edgecolor=HI, lw=3))
        ax.set_xticks(range(len(v1))); ax.set_xticklabels([str(v) for v in v1]); ax.set_yticks(range(len(v2))); ax.set_yticklabels([str(v) for v in v2])
        ax.set_xlabel(n1); ax.set_ylabel(n2); ax.set_title("Ortalama CV doğruluğu (%)"); fig.colorbar(im, ax=ax, fraction=0.04)
        goster(fig)
        st.metric("En iyi CV skoru", yuzde(gscore)); st.markdown(f"En iyi: **{n1} = {gbest[p1]}**, **{n2} = {gbest[p2]}** · Test: **{yuzde(gtest)}**")
    with c2:
        st.markdown(f"##### Random Search: **{n_iter}** rastgele kombinasyon × {cvk} kat = **{n_iter * cvk}** eğitim")
        fig, ax = plt.subplots(figsize=(6, 4.4))
        xs_ = rres["param_" + p1].astype(float) if gmodel != "k-NN" else rres["param_" + p1].astype(float)
        ys_ = rres["param_" + p2]
        if gmodel == "k-NN":
            ys_ = ys_.map({"uniform": 0, "distance": 1}).astype(float) + np.random.default_rng(0).uniform(-0.15, 0.15, len(ys_))
        else:
            ys_ = ys_.astype(float)
        sc_ = ax.scatter(xs_, ys_, c=rres["mean_test_score"] * 100, cmap=cmap, s=90, edgecolor=TXT, linewidth=0.6)
        bi = rres["mean_test_score"].idxmax()
        ax.scatter([xs_[bi]], [ys_[bi]], s=320, facecolor="none", edgecolor=HI, lw=2.5)
        if logx: ax.set_xscale("log")
        if logy: ax.set_yscale("log")
        if gmodel == "k-NN":
            ax.set_yticks([0, 1]); ax.set_yticklabels(["uniform", "distance"])
        ax.set_xlabel(n1); ax.set_ylabel(n2); ax.set_title("Her nokta bir deneme (renk = CV doğruluğu)"); fig.colorbar(sc_, ax=ax, fraction=0.04)
        goster(fig)
        st.metric("En iyi CV skoru", yuzde(rscore))
        st.markdown(f"En iyi: **{n1} = {rbest[p1] if not isinstance(rbest[p1], float) else tr(rbest[p1], 3)}**, "
                    f"**{n2} = {rbest[p2] if not isinstance(rbest[p2], float) else tr(rbest[p2], 3)}** · Test: **{yuzde(rtest)}**")
    st.markdown("""
- **Grid Search** verdiğiniz bütün kombinasyonları dener: kapsamlıdır ama kombinasyon sayısı hızla patlar (3 parametre × 10 değer = 1000 kombinasyon).
- **Random Search** arama uzayından rastgele noktalar seçer: aynı bütçeyle daha geniş bir alanı tarar ve genellikle iyi bir sonucu çok daha hızlı bulur.
- Her kombinasyonun skoru **çapraz doğrulamayla** hesaplanır; **test verisine** yalnızca en sonda, bir kez bakılır.
""")
    st.markdown("##### Pipeline: ölçeklemeyi neden modelin içine koyuyoruz?")
    st.markdown("Ölçekleme (StandardScaler) tüm veriye baştan uygulanırsa, çapraz doğrulamadaki test katının bilgisi (ortalaması, sapması) eğitime "
                "**sızar**. **Pipeline** içinde ise ölçekleyici her katta yalnızca o katın eğitim kısmından öğrenir.")
    st.code(f'''from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from scipy.stats import loguniform

pipe = make_pipeline(StandardScaler(), SVC())          # adım adı: "svc"
grid = {{"svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.1, 1, 10]}}
cv = StratifiedKFold(n_splits={cvk}, shuffle=True, random_state=0)

gs = GridSearchCV(pipe, grid, cv=cv, scoring="accuracy").fit(X_train, y_train)
print(gs.best_params_, gs.best_score_)

rs = RandomizedSearchCV(pipe, {{"svc__C": loguniform(1e-2, 1e3), "svc__gamma": loguniform(1e-2, 1e2)}},
                        n_iter={n_iter}, cv=cv, random_state=0).fit(X_train, y_train)
print(rs.best_params_, rs.score(X_test, y_test))   # test verisine yalnızca en sonda bakılır''', language="python")

# ====================================================================== 7) KÜMELEME
elif bolum == "🔵 Kümeleme":
    hero("Denetimsiz öğrenme · Kümeleme", "Etiket yok, <i>benzerlik var.</i>",
         "Müşterileri alışveriş alışkanlıklarına göre gruplamak gibi: kimin hangi grupta olduğunu önceden bilmiyoruz.")
    k1, k2, k3 = st.tabs(["🎯 K-Means (k-ortalamalar)", "🌲 Hiyerarşik kümeleme", "🌌 DBSCAN"])

    with k1:
        st.markdown("K-Means bir **sınıflandırma algoritması değildir**: etiketleri hiç görmez, yalnızca konumlara bakarak benzer noktaları gruplar.")
        a1, a2, a3 = st.columns(3)
        gercek = a1.slider("Verideki gerçek grup sayısı", 2, 6, 3)
        kk = a2.slider("K-Means için k (küme sayısı)", 1, 8, 3)
        km_tohum = a3.number_input("Başlangıç tohumu", 0, 999, 1, help="Merkezlerin başlangıç yerini değiştirir.")
        Xk, _ = make_blobs(n_samples=300, centers=gercek, cluster_std=1.0, random_state=7)

        @st.cache_data
        def kmeans_gecmis(Xk, k, seed, maks=15):
            rng = np.random.default_rng(seed)
            C = Xk[rng.choice(len(Xk), k, replace=False)].copy()
            gecmis = [(C.copy(), None, None)]
            for _ in range(maks):
                d = ((Xk[:, None, :] - C[None]) ** 2).sum(-1); lab = d.argmin(1)
                inertia = d[np.arange(len(Xk)), lab].sum()
                gecmis.append((C.copy(), lab.copy(), inertia))
                Cn = np.array([Xk[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
                gecmis.append((Cn.copy(), lab.copy(), inertia))
                if np.allclose(Cn, C): break
                C = Cn
            return gecmis
        gecmis = kmeans_gecmis(Xk, kk, int(km_tohum))
        adim = st.slider("Adım", 0, len(gecmis) - 1, 0, help="0: rastgele merkezler · tek adımlar: ata · çift adımlar: merkezi taşı")
        C, lab, inertia = gecmis[adim]
        if adim == 0:
            st.info("**Adım 0:** k tane merkez (✖) rastgele yerleştirildi. Henüz hiçbir nokta bir kümeye ait değil.")
        elif adim % 2 == 1:
            st.info(f"**Adım {adim} – Atama:** Her nokta kendisine en yakın merkezin rengini aldı.")
        else:
            st.info(f"**Adım {adim} – Güncelleme:** Her merkez, kendi rengindeki noktaların ortalamasına taşındı.")
        if adim == len(gecmis) - 1 and adim > 0:
            if inertia > KMeans(kk, n_init=10, random_state=0).fit(Xk).inertia_ * 1.3:
                st.warning("Merkezler artık yer değiştirmiyor ama sonuç **kötü**: rastgele başlangıç yüzünden iki grup tek kümede birleşmiş olabilir "
                           "(yerel minimum). Başlangıç tohumunu değiştirin. scikit-learn bu yüzden algoritmayı birkaç kez çalıştırır (n_init).")
            else:
                st.success("Merkezler artık yer değiştirmiyor: algoritma **yakınsadı** (bitti).")
        s1, s2 = st.columns([3, 2])
        with s1:
            fig, ax = plt.subplots(figsize=(7, 5))
            if lab is None:
                ax.scatter(Xk[:, 0], Xk[:, 1], color=GRAYC, s=18, edgecolor=BGC, linewidth=0.4)
            else:
                ax.scatter(Xk[:, 0], Xk[:, 1], c=[KM_COLORS[l % 8] for l in lab], s=18, edgecolor=BGC, linewidth=0.4)
            yol = np.array([g[0] for g in gecmis[:adim + 1]])
            for j in range(kk):
                ax.plot(yol[:, j, 0], yol[:, j, 1], "--", color=HI, lw=1, alpha=0.6)
                ax.scatter(C[j, 0], C[j, 1], marker="X", s=300, color=KM_COLORS[j % 8], edgecolor=HI, linewidth=1.5, zorder=5)
            ax.set_title(f"k = {kk} · adım {adim}" + (f" · toplam uzaklık² = {inertia:.0f}" if inertia else ""))
            ax.set_xticks([]); ax.set_yticks([])
            goster(fig)
            st.caption("Kesikli çizgiler merkezlerin izlediği yolu gösterir.")
        with s2:
            ks = list(range(1, 9))
            inertias = [KMeans(k, n_init=5, random_state=0).fit(Xk).inertia_ for k in ks]
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.plot(ks, inertias, "o-", color=TEST_C)
            ax.scatter([kk], [inertias[kk - 1]], s=160, facecolor="none", edgecolor=VURGU, linewidth=2, zorder=5)
            ax.set_xlabel("k (küme sayısı)"); ax.set_ylabel("Küme içi toplam uzaklık²"); ax.set_title("Dirsek (elbow) yöntemi"); ax.grid(alpha=0.4)
            goster(fig)
            st.markdown(f"Eğrinin **kırıldığı (dirsek yaptığı)** yer genellikle iyi bir k'dır. Bu veride gerçek grup sayısı **{gercek}**.")

    with k2:
        st.markdown("Hiyerarşik (birleştirici) kümelemede her nokta önce **kendi başına bir kümedir**. Her adımda **en yakın iki küme birleştirilir**; "
                    "bu birleşmeler bir ağaç olarak (**dendrogram**) çizilir. Ağacı istediğiniz yükseklikten keserek küme sayısını seçersiniz.")
        a1, a2, a3 = st.columns(3)
        hveri = a1.selectbox("Veri", ["Kümeler (blobs)", "İki ay (moons)"])
        yontem = a2.selectbox("Bağlantı (linkage) yöntemi", ["ward", "complete", "average", "single"],
                              format_func={"ward": "Ward (varyans artışı en az)", "complete": "Complete (en uzak noktalar)",
                                           "average": "Average (ortalama uzaklık)", "single": "Single (en yakın noktalar)"}.get)
        hk = a3.slider("Küme sayısı (ağacı kes)", 1, 8, 3)
        if hveri.startswith("Kümeler"):
            Xh, _ = make_blobs(n_samples=60, centers=4, cluster_std=0.9, random_state=3)
        else:
            Xh, _ = make_moons(n_samples=80, noise=0.06, random_state=2)
        Z = linkage(Xh, method=yontem)
        etiket = fcluster(Z, hk, criterion="maxclust")
        kes = (Z[-hk, 2] + Z[-hk + 1, 2]) / 2 if 1 < hk < len(Xh) else Z[-1, 2] * 1.05
        c1, c2 = st.columns([3, 2])
        with c1:
            fig, ax = plt.subplots(figsize=(8, 4.6))
            from scipy.cluster import hierarchy
            hierarchy.set_link_color_palette(KM_COLORS)
            dendrogram(Z, ax=ax, color_threshold=kes, above_threshold_color=GRAYC, no_labels=True)
            ax.axhline(kes, color=HI, ls="--", lw=1.5); ax.text(ax.get_xlim()[1], kes, f"  kesim → {hk} küme", va="center", fontsize=9)
            ax.set_ylabel("Birleşme uzaklığı"); ax.set_title("Dendrogram")
            goster(fig)
        with c2:
            fig, ax = plt.subplots(figsize=(5, 4.6))
            ax.scatter(Xh[:, 0], Xh[:, 1], c=[KM_COLORS[(l - 1) % 8] for l in etiket], s=45, edgecolor=BGC)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"{yontem} · {hk} küme")
            goster(fig)
        st.markdown("""
- **Dendrogramı okumak:** Dikey çizgilerin yüksekliği, iki kümenin hangi uzaklıkta birleştiğini gösterir. **Uzun dikey çizgi** = birbirinden çok farklı iki grup; kesmek için iyi bir yer.
- **Ward / complete** yuvarlak, dengeli kümeler üretir. **Single** zincirleme yapar: "İki ay" verisinde ayları doğru ayırabilen tek yöntem genellikle odur. Deneyin!
- K-Means'ten farkı: küme sayısını **baştan** seçmek zorunda değilsiniz; ağaca bakıp sonradan karar verirsiniz.
""")

    with k3:
        st.markdown("**DBSCAN**, kümeyi \"**yoğun bölge**\" olarak tanımlar. Bir noktanın **ε (eps)** yarıçaplı çemberinde en az **min_samples** "
                    "nokta varsa o nokta **çekirdek** noktadır. Çekirdeklere komşu olanlar aynı kümeye katılır; hiçbir kümeye ulaşamayanlar **gürültü** sayılır.")
        a1, a2, a3 = st.columns(3)
        dveri = a1.selectbox("Veri", ["İki ay (moons)", "İç içe halkalar", "Farklı yoğunlukta kümeler"])
        eps = a2.slider("ε (eps): komşuluk yarıçapı", 0.05, 1.5, 0.18, 0.01)
        ms = a3.slider("min_samples", 2, 30, 5)
        rng = np.random.default_rng(0)
        if dveri.startswith("İki"):
            Xd, _ = make_moons(n_samples=300, noise=0.07, random_state=4)
        elif dveri.startswith("İç"):
            Xd, _ = make_circles(n_samples=300, noise=0.05, factor=0.45, random_state=4)
        else:
            Xd, _ = make_blobs(n_samples=[150, 60, 60], centers=[[0, 0], [3, 3], [3, -2]], cluster_std=[0.3, 0.8, 0.6], random_state=4)
            Xd = Xd / 2.5
        Xd = np.vstack([Xd, rng.uniform(Xd.min(0) - 0.3, Xd.max(0) + 0.3, (15, 2))])
        db = DBSCAN(eps=eps, min_samples=ms).fit(Xd)
        lab = db.labels_; cekirdek = np.zeros(len(Xd), bool); cekirdek[db.core_sample_indices_] = True
        nk = len(set(lab)) - (1 if -1 in lab else 0); ng = int((lab == -1).sum())
        q1, q2, q3 = st.columns(3)
        q1.metric("Bulunan küme", nk); q2.metric("Gürültü noktası", ng); q3.metric("Çekirdek nokta", int(cekirdek.sum()))
        c1, c2, c3 = st.columns(3)
        with c1:
            fig, ax = plt.subplots(figsize=(4.8, 4.2))
            for l in sorted(set(lab)):
                mk = lab == l
                if l == -1:
                    ax.scatter(Xd[mk, 0], Xd[mk, 1], marker="x", color=GRAYC, s=30, label="Gürültü")
                else:
                    col = KM_COLORS[l % 8]
                    ax.scatter(Xd[mk & cekirdek, 0], Xd[mk & cekirdek, 1], color=col, s=34, edgecolor=BGC)
                    ax.scatter(Xd[mk & ~cekirdek, 0], Xd[mk & ~cekirdek, 1], color=col, s=12, alpha=0.7)
            i0 = int(np.where(cekirdek)[0][0]) if cekirdek.any() else 0
            ax.add_patch(plt.Circle(Xd[i0], eps, fill=False, color=HI, ls="--", lw=1.2))
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"DBSCAN · {nk} küme")
            ax.legend(frameon=False, fontsize=8, loc="lower left")
            goster(fig)
            st.caption("Büyük noktalar çekirdek, küçükler sınır noktası, × gürültü. Kesikli çember bir çekirdeğin ε komşuluğu.")
        with c2:
            kmk = KMeans(max(nk, 2), n_init=10, random_state=0).fit(Xd)
            fig, ax = plt.subplots(figsize=(4.8, 4.2))
            ax.scatter(Xd[:, 0], Xd[:, 1], c=[KM_COLORS[l % 8] for l in kmk.labels_], s=20, edgecolor=BGC)
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"Karşılaştırma: K-Means (k = {max(nk, 2)})")
            goster(fig)
            st.caption("K-Means kümeleri yuvarlak varsayar; ay ve halka gibi şekilleri ikiye böler, gürültüyü de bir kümeye zorla katar.")
        with c3:
            nn = NearestNeighbors(n_neighbors=ms).fit(Xd)
            dist = np.sort(nn.kneighbors(Xd)[0][:, -1])
            fig, ax = plt.subplots(figsize=(4.8, 4.2))
            ax.plot(dist, color=TEST_C); ax.axhline(eps, color=VURGU, ls="--", label=f"ε = {eps}")
            ax.set_xlabel("Noktalar (sıralı)"); ax.set_ylabel(f"{ms}. en yakın komşuya uzaklık"); ax.legend(frameon=False)
            ax.set_title("k-uzaklık grafiği (ε seçimi)"); ax.grid(alpha=0.4)
            goster(fig)
            st.caption("Eğrinin aniden yükseldiği \"dirsek\", ε için iyi bir değerdir. ε'u onun hemen altına koyun.")
        st.info("Deneyler: ε çok küçük → neredeyse her şey gürültü. ε çok büyük → her şey tek küme. \"Farklı yoğunlukta kümeler\" verisinde tek bir ε "
                "ile üç kümeyi birden bulmak neden zor?")

# ====================================================================== 8) PCA
elif bolum == "🧭 PCA":
    hero("Boyut indirgeme · Temel Bileşen Analizi", "Az boyutla <i>çok bilgi.</i>",
         "30 ölçümü 2 sayıya indirip yine de hastaları ayırt edebilir miyiz? PCA, verinin en çok değiştiği yönleri bulur.")
    p1, p2 = st.tabs(["💡 Sezgi (2 boyut → 1 boyut)", "📊 Gerçek veri"])

    with p1:
        a1, a2 = st.columns(2)
        kor = a1.slider("Boy ile kilo arasındaki ilişki gücü", 0.0, 0.98, 0.85, 0.01)
        izd = a2.checkbox("Noktaları 1. bileşene indir (yansıt)", False)
        rng = np.random.default_rng(1)
        Z0 = rng.multivariate_normal([0, 0], [[1, kor], [kor, 1]], 200)
        boy = 170 + Z0[:, 0] * 9; kilo = 70 + Z0[:, 1] * 12
        Xp = StandardScaler().fit_transform(np.c_[boy, kilo])
        pca = PCA(2).fit(Xp)
        ev = pca.explained_variance_ratio_
        c1, c2 = st.columns([3, 2])
        with c1:
            fig, ax = plt.subplots(figsize=(6.5, 5.5))
            ax.scatter(Xp[:, 0], Xp[:, 1], s=16, color=GRAYC, alpha=0.8, label="Kişiler (standartlaştırılmış)")
            for i, (v, l) in enumerate(zip(pca.components_, pca.explained_variance_)):
                ax.annotate("", xy=v * np.sqrt(l) * 2, xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=3, color=[VURGU, TEST_C][i]))
                ax.text(*(v * np.sqrt(l) * 2.2), f"PC{i + 1} (%{ev[i] * 100:.0f})", color=[VURGU, TEST_C][i], fontsize=11, fontweight="bold")
            if izd:
                t = Xp @ pca.components_[0]; proj = np.outer(t, pca.components_[0])
                for a_, b_ in zip(Xp[::2], proj[::2]):
                    ax.plot([a_[0], b_[0]], [a_[1], b_[1]], color=GRAYC, lw=0.6, alpha=0.6)
                ax.scatter(proj[:, 0], proj[:, 1], s=14, color=VURGU, label="1 boyuta indirilmiş hâli")
            ax.set_aspect("equal"); ax.set_xlabel("Boy (standart)"); ax.set_ylabel("Kilo (standart)"); ax.legend(frameon=False, fontsize=8.5, loc="upper left")
            ax.set_xlim(-3.5, 3.5); ax.set_ylim(-3.5, 3.5)
            goster(fig)
        with c2:
            st.metric("PC1'in açıkladığı varyans", yuzde(ev[0]))
            st.metric("PC2'nin açıkladığı varyans", yuzde(ev[1]))
            st.markdown(f"""
- **PC1**, verinin **en çok yayıldığı yön**. Burada kabaca "**genel beden büyüklüğü**" (boy ve kilo birlikte artıyor).
- **PC2**, PC1'e **dik** olan ve kalan yayılımı taşıyan yön ("boyuna göre zayıf mı, kilolu mu").
- Noktaları PC1 üzerine yansıtırsak 2 sayı yerine **1 sayı** saklarız ve bilginin **{yuzde(ev[0], 0)}**'ini korumuş oluruz.
- İlişki gücünü 0'a indirin: iki yön de yaklaşık %50 taşır, boyut indirmek bilgi kaybettirir.
""")
            st.caption("Ölçekleme şart: boy (cm) ile kilo (kg) farklı birimde. Standartlaştırmazsak sayısı büyük olan değişken PCA'yı domine eder.")

    with p2:
        a1, a2 = st.columns(2)
        pveri = a1.selectbox("Veri seti", ["İris çiçekleri (4 özellik)", "Şarap (13 özellik)", "Meme kanseri (30 özellik)",
                                           "El yazısı rakamlar (64 piksel)"])
        olc = a2.checkbox("Standartlaştır (StandardScaler)", True)
        if pveri.startswith("İris"):
            d = load_iris(); adlar = ["Çanak yaprak uzunluğu", "Çanak yaprak genişliği", "Taç yaprak uzunluğu", "Taç yaprak genişliği"]
            sinif_ad = ["setosa", "versicolor", "virginica"]
        elif pveri.startswith("Şarap"):
            d = load_wine(); adlar = list(d.feature_names); sinif_ad = ["Üretici 1", "Üretici 2", "Üretici 3"]
        elif pveri.startswith("Meme"):
            d = load_breast_cancer(); adlar = list(d.feature_names); sinif_ad = ["kötü huylu", "iyi huylu"]
        else:
            d = load_digits(); adlar = [f"piksel {i}" for i in range(64)]; sinif_ad = [str(i) for i in range(10)]
        Xr, yr = d.data, d.target
        olcekleyici = StandardScaler().fit(Xr)
        Xs = olcekleyici.transform(Xr) if olc else Xr - Xr.mean(0)
        pfull = PCA().fit(Xs)
        evr = pfull.explained_variance_ratio_; cum = np.cumsum(evr)
        nmax = min(len(evr), 30)
        ncomp = st.slider("Kaç bileşen tutalım?", 1, nmax, min(2, nmax))
        q1, q2, q3 = st.columns(3)
        q1.metric("Orijinal boyut", Xr.shape[1]); q2.metric("Tutulan bileşen", ncomp); q3.metric("Korunan bilgi (varyans)", yuzde(cum[ncomp - 1]))
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(6, 4.2))
            idx = np.arange(1, nmax + 1)
            ax.bar(idx, evr[:nmax] * 100, color=[VURGU if i <= ncomp else GRAYC for i in idx], label="Bileşenin payı")
            ax.plot(idx, cum[:nmax] * 100, "o-", color=TEST_C, ms=3, label="Kümülatif")
            ax.axhline(90, color=HI, ls=":", lw=1); ax.text(nmax, 91, "%90", ha="right", fontsize=8)
            ax.set_xlabel("Bileşen"); ax.set_ylabel("Açıklanan varyans (%)"); ax.legend(frameon=False); ax.set_title("Scree grafiği")
            goster(fig)
        with c2:
            T = pfull.transform(Xs)[:, :2]
            fig, ax = plt.subplots(figsize=(6, 4.2))
            for k_ in np.unique(yr):
                mk = yr == k_
                ax.scatter(T[mk, 0], T[mk, 1], s=14, color=KM_COLORS[k_ % 8], label=sinif_ad[k_], alpha=0.85)
            ax.set_xlabel(f"PC1 (%{evr[0] * 100:.0f})"); ax.set_ylabel(f"PC2 (%{evr[1] * 100:.0f})")
            ax.legend(frameon=False, fontsize=7.5, ncol=2 if len(sinif_ad) > 4 else 1); ax.set_title(f"{Xr.shape[1]} boyuttan 2 boyuta")
            goster(fig)
        st.caption("PCA sınıf etiketlerini **hiç kullanmaz**; renkler sonradan boyandı. Yine de sınıflar 2 boyutta bile büyük ölçüde ayrışıyor.")
        if pveri.startswith("El"):
            pk = PCA(ncomp).fit(Xs)
            geri = pk.inverse_transform(pk.transform(Xs[:8]))
            fig, axs = plt.subplots(2, 8, figsize=(10, 2.8))
            for i in range(8):
                axs[0, i].imshow(Xr[i].reshape(8, 8), cmap="magma"); axs[0, i].axis("off")
                img = olcekleyici.inverse_transform(geri[i:i + 1])[0] if olc else geri[i] + Xr.mean(0)
                axs[1, i].imshow(img.reshape(8, 8), cmap="magma"); axs[1, i].axis("off")
            axs[0, 0].set_title("Orijinal", fontsize=9, loc="left"); axs[1, 0].set_title(f"{ncomp} bileşenden geri çatılmış", fontsize=9, loc="left")
            goster(fig)
            st.caption("64 piksel yerine yalnızca birkaç sayı saklayıp resmi geri çatıyoruz. Bileşen sayısını artırdıkça rakamlar netleşiyor.")
        else:
            st.markdown("##### Bileşenler neyi temsil ediyor? (yükler / loadings)")
            yk = pd.DataFrame(pfull.components_[:2].T, index=adlar, columns=["PC1", "PC2"])
            top = yk.reindex(yk["PC1"].abs().sort_values(ascending=False).index).head(10)
            fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
            for ax, c_ in zip(axs, ["PC1", "PC2"]):
                t_ = yk.reindex(yk[c_].abs().sort_values().index).tail(8)
                ax.barh(t_.index, t_[c_], color=[VURGU if v > 0 else TEST_C for v in t_[c_]])
                ax.axvline(0, color=GRAYC, lw=0.8); ax.set_title(f"{c_}'e en çok katkı yapan özellikler"); ax.tick_params(axis="y", labelsize=8)
            goster(fig)
            st.caption("Çubuğun uzunluğu, o özelliğin bileşene katkısını gösterir. Aynı yöndeki (aynı işaretli) özellikler birlikte artar.")
        st.info("Kullanım alanları: görselleştirme (çok boyutlu veriyi 2B'de görmek), modeli hızlandırmak, gürültüyü azaltmak, birbiriyle çok ilişkili "
                "özellikleri birleştirmek. Dikkat: bileşenler artık doğrudan \"yaş\" ya da \"gelir\" gibi yorumlanamaz.")

# ====================================================================== 9) REHBER
else:
    hero("Rehber", "Grafikler nasıl <i>okunur?</i>", "Laboratuvardaki grafiklerin ve metriklerin kısa açıklaması, haftalara göre içerik ve deneyler.")
    a, b = st.columns(2)
    with a:
        st.subheader("Sınıflandırma: karar sınırı grafiği")
        st.markdown("""
1. **Eksenler:** Her örneğin iki özelliği var (x₁, x₂). Bir öğrenciyi düşünün: x₁ çalışma saati, x₂ uyku saati.
2. **Noktalar:** Her nokta bir örnek; **rengi gerçek sınıfını** gösterir (turuncu = Sınıf 0, mor = Sınıf 1).
3. **Arka plan:** Model, grafikteki **her küçük kare için** "buraya bir örnek düşseydi hangi sınıf olurdu?" diye tahmin yapar ve kareyi boyar.
4. **Sınır çizgisi:** İki rengin buluştuğu yer, yani **karar sınırı**.
5. **✖ işaretli kareler:** Modelin hiç görmediği test noktalarından yanlış tahmin edilenler.
6. **Eğitim / test:** Eğitim çok yüksek ama test düşükse model **ezberlemiştir**.
""")
        st.subheader("Regresyon: tahmin eğrisi")
        st.markdown("""
1. **Yatay eksen:** Bildiğimiz değer (mesafe). **Dikey eksen:** Tahmin etmek istediğimiz sayı (dakika).
2. **Pembe eğri:** Modelin her x için verdiği tahmin. **Kare işaretliler** test noktaları.
3. **Dikey çizgiler:** Gerçek değer ile tahmin arasındaki fark, yani **hata (artık)**. Ne kadar kısaysa o kadar iyi.
""")
        st.subheader("Haftalara göre içerik")
        st.markdown("""
| Hafta | Konu | Lab'da nerede? |
|---|---|---|
| 5 | Basit, çoklu, polinom regresyon; MAE, MSE, RMSE, R² | Regresyon · Çoklu regresyon · Metrik Lab. |
| 6 | Lojistik regresyon, karar sınırı, olasılık, k-NN | Sınıflandırma |
| 7 | Karmaşıklık matrisi, F1, ROC–AUC, çapraz doğrulama, yanlılık–varyans | Sınıflandırma → Başarı metrikleri · Metrik Lab. |
| 8 | Naive Bayes, entropi, bilgi kazancı, Gini, budama | Sınıflandırma (Naive Bayes) · Gini, entropi ve budama |
| 9 | Bagging, Random Forest, AdaBoost, gradient boosting, XGBoost | Sınıflandırma · Regresyon |
| 10 | Marj, doğrusal ve çekirdek SVM | Sınıflandırma (SVM) |
| 11 | L1/L2, Ridge, Lasso, Grid/Random Search, pipeline | Çoklu regresyon ve L1/L2 · Grid / Random Search |
| 12 | K-Means, hiyerarşik kümeleme, DBSCAN, PCA | Kümeleme · PCA |
""")
    with b:
        st.subheader("Metrikler sözlüğü")
        st.markdown("""
| Terim | Anlamı |
|---|---|
| **TP** (doğru pozitif) | Gerçekte pozitif, model de pozitif dedi |
| **TN** (doğru negatif) | Gerçekte negatif, model de negatif dedi |
| **FP** (yanlış pozitif) | Gerçekte negatif, model pozitif dedi → **yanlış alarm** |
| **FN** (yanlış negatif) | Gerçekte pozitif, model negatif dedi → **kaçırılan** |
| **Accuracy** | Tüm tahminlerin yüzde kaçı doğru? (TP+TN)/hepsi |
| **Precision** | Model "pozitif" dediğinde ne kadar haklı? TP/(TP+FP) |
| **Recall** | Gerçek pozitiflerin ne kadarını yakaladı? TP/(TP+FN) |
| **F1** | Precision ve recall'un dengesi |
| **ROC–AUC** | Modelin pozitifleri negatiflerden yukarı sıralama becerisi (0,5 = rastgele, 1 = mükemmel) |
| **MAE** | Hataların mutlak değerlerinin ortalaması (hedefle aynı birim) |
| **MSE** | Hataların karelerinin ortalaması (kareli birim) |
| **RMSE** | MSE'nin karekökü; büyük hatalara duyarlı |
| **R²** | Verideki değişkenliğin ne kadarını açıklıyoruz? (1 = mükemmel) |
| **Gini / Entropi** | Bir düğümün ne kadar karışık olduğu (0 = saf) |
| **Bilgi kazancı** | Bir bölmenin entropiyi ne kadar azalttığı |
| **Yanlılık / Varyans** | Ortalamada ne kadar yanıldığı / veri değişince ne kadar oynadığı |
""")
        st.subheader("Öğrenciler için deneyler")
        st.markdown("""
- **k-NN:** k = 1 yapın. "Adacıklar" nerede? Sonra k'yı 15'e, ardından 75'e çıkarın.
- **Naive Bayes:** "İç içe halkalar" verisinde sınır ne şekil alıyor? Bayes hesap makinesinde P(spam)'i değiştirin.
- **AdaBoost:** n_estimators = 1 yapın: tek bir kütük yalnızca tek bir düz çizgi çizebilir. 10, 50, 200 yapın.
- **Başarı metrikleri:** "Dengesiz veri" seçip eşiği 0,2'ye indirin. Recall ve precision nasıl değişti? ROC'taki nokta nereye kaydı?
- **Lasso:** Anlamsız özellik sayısını 10 yapın. α'yı artırınca hangi katsayılar önce sıfırlanıyor?
- **Gini:** Sol çocuğu tamamen saf yapın (10 Evet, 0 Hayır). Bilgi kazancı nasıl değişti?
- **Budama:** ccp_alpha'yı artırırken test doğruluğu önce artıp sonra düşüyor mu?
- **Grid Search:** C ve γ ızgarasında en iyi kombinasyon nerede? Random Search aynı bölgeyi buldu mu?
- **DBSCAN:** "İki ay" verisinde K-Means'in neden başarısız olduğunu açıklayın.
- **PCA:** Meme kanseri verisinde %90 bilgi için kaç bileşen gerekiyor?
""")

st.sidebar.markdown("---")
st.sidebar.caption("Öğr. Gör. Hatice Tekiş · Kapadokya Üniversitesi")
