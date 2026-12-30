"""Genere visage_v2.ipynb et decoupage.csv."""
import csv
from pathlib import Path

from ecrire_notebook import ecrire_notebook

ICI = Path(__file__).parent
SOURCE = r'''
#%% md
# Visage V2 : est-ce que le modèle généralise ?

On entraîne **deux fois le même réseau** (EfficientNetB0) :

| Modèle | Entraînement |
|---|---|
| **A** | FakeAVCeleb seul |
| **B** | FakeAVCeleb + FaceForensics++ |

Puis on teste les deux sur **Celeb-DF v2**, un dataset que ni A ni B n'a jamais vu.
Celeb-DF ne sert ni à entraîner, ni à choisir le modèle, ni à choisir le seuil.
#%% md
## 1. Bibliothèques et réglages
#%%
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import distributions
from pathlib import Path

# Le detecteur de Haar n'existe plus dans OpenCV 5 : on garde OpenCV 4
opencv = {d.metadata["Name"]: d.version for d in distributions() if str(d.metadata["Name"]).startswith("opencv")}
if any(int(v.split(".")[0]) >= 5 for v in opencv.values()):
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", *opencv], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "opencv-python-headless<5"], check=True)

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score, roc_auc_score
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import (BatchNormalization, Dense, Dropout, GlobalAveragePooling2D, Input,
                                     RandomBrightness, RandomContrast, RandomFlip, RandomRotation)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

SEED = 42
tf.keras.utils.set_random_seed(SEED)
cv2.setNumThreads(1)

TEST_RAPIDE = True      # True : verification | False : vrai entrainement
NB_IMAGES = 8           # images par video
TAILLE = 224            # visage 224 x 224
BATCH_SIZE = 64
EPOCHS_TETE = 1 if TEST_RAPIDE else 3      # derniere couche seulement
EPOCHS_FIN = 1 if TEST_RAPIDE else 15      # tout le reseau, avec arret automatique

ENTREES = Path(os.environ.get("ENTREES_DEEPFAKE", "/kaggle/input"))
SORTIE = Path(os.environ.get("SORTIE_DEEPFAKE", "/kaggle/working"))
print("TensorFlow", tf.__version__, "| GPU :", tf.config.list_physical_devices("GPU"))
if TEST_RAPIDE:
    print("ATTENTION : TEST_RAPIDE, les scores n'ont aucune valeur.")
#%% md
## 2. Trouver les vidéos

Étiquette `y` : 0 = visage réel, 1 = visage faux.
#%%
def trouver(nom):
    # Cherche un fichier ou un dossier dans les Inputs, sans parcourir les dossiers de videos
    for racine, dossiers, fichiers in os.walk(ENTREES):
        if nom in dossiers or nom in fichiers:
            return Path(racine) / nom
        if any(f.endswith(".mp4") for f in fichiers):
            dossiers.clear()
    raise FileNotFoundError(f"{nom} introuvable : verifier les Inputs Kaggle.")

# FakeAVCeleb : meme decoupage pour Manal et Ahmed
fake = pd.read_csv(trouver("decoupage.csv"))
racine_fake = trouver("RealVideo-RealAudio").parent
fake["fichier"] = [str(racine_fake / c) for c in fake["chemin"]]
fake["y"] = fake["categorie"].isin(["C", "D"]).astype(int)
fake["dataset"] = "FakeAVCeleb"

# FaceForensics++ : pour chaque video reelle, une seule video fausse (methodes a tour de role)
METHODES = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "FaceShifter"]
racine_ff = trouver("NeuralTextures").parent
paires = sorted(p.stem for p in (racine_ff / "Deepfakes").glob("*.mp4"))
# 000_003 et 003_000 melangent les deux memes personnes : elles restent dans le meme ensemble
groupes = sorted({min(p.split("_")) for p in paires})
np.random.default_rng(SEED).shuffle(groupes)
val_ff = set(groupes[:len(groupes) // 5])
lignes = []
for i, paire in enumerate(paires):
    ensemble = "val" if min(paire.split("_")) in val_ff else "train"
    methode = METHODES[i % len(METHODES)]
    for dossier, nom, y in [("original", paire.split("_")[0], 0), (methode, paire, 1)]:
        lignes.append({"chemin": f"{dossier}/{nom}.mp4", "categorie": dossier, "ensemble": ensemble, "y": y,
                       "fichier": str(racine_ff / dossier / f"{nom}.mp4"), "dataset": "FaceForensics++"})
ff = pd.DataFrame(lignes)

# Celeb-DF v2 : liste officielle de test (dans ce fichier, 1 = reel et 0 = faux)
liste = trouver("List_of_testing_videos.txt")
celeb = pd.read_csv(liste, sep=r"\s+", header=None, names=["reel", "chemin"])
celeb["y"] = 1 - celeb["reel"]
assert (celeb["chemin"].str.contains("synthesis") == (celeb["y"] == 1)).all(), "Etiquettes Celeb-DF inversees"
celeb["categorie"] = celeb["chemin"].str.split("/").str[0]
celeb["fichier"] = [str(liste.parent / c) for c in celeb["chemin"]]
celeb["ensemble"], celeb["dataset"] = "test", "Celeb-DF v2"

COLONNES = ["dataset", "ensemble", "categorie", "chemin", "fichier", "y"]
videos = pd.concat([fake[COLONNES], ff[COLONNES], celeb[COLONNES]], ignore_index=True)
if TEST_RAPIDE:
    videos = videos.groupby(["dataset", "ensemble", "y"]).head(8).reset_index(drop=True)
existe = videos["fichier"].map(os.path.isfile)
print("Fichiers introuvables :", int((~existe).sum()))
assert existe.mean() > 0.95, videos.loc[~existe, "fichier"].head().tolist()
videos = videos[existe].reset_index(drop=True)
display(videos.groupby(["dataset", "ensemble", "y"]).size().unstack())
#%% md
## 3. Extraire les visages

On prend 8 images dans les 300 premières de chaque vidéo. Le même traitement est appliqué aux trois datasets :
sinon, le modèle pourrait reconnaître le dataset au lieu du deepfake.
#%%
local = threading.local()     # un detecteur par thread : il ne se partage pas

def visage(image, marge=1.3):
    if not hasattr(local, "haar"):
        local.haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    H, W = image.shape[:2]
    r = min(1, 640 / max(H, W))                      # detection sur une petite image : plus rapide
    gris = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None, fx=r, fy=r)
    boites = local.haar.detectMultiScale(gris, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
    if len(boites) == 0:
        return None
    x, y, w, h = max(boites, key=lambda b: b[2] * b[3]) / r
    cx, cy, demi = x + w / 2, y + h / 2, max(w, h) * marge / 2
    coupe = image[int(max(0, cy - demi)):int(min(H, cy + demi)), int(max(0, cx - demi)):int(min(W, cx + demi))]
    return cv2.cvtColor(cv2.resize(coupe, (TAILLE, TAILLE)), cv2.COLOR_BGR2RGB)

def extraire(fichier):
    video = cv2.VideoCapture(fichier)
    total = min(int(video.get(cv2.CAP_PROP_FRAME_COUNT)), 300)
    voulues = set(np.linspace(0, max(total - 1, 0), NB_IMAGES).round().astype(int).tolist())
    visages = []
    for i in range(total):
        if not video.grab():
            break
        if i in voulues:
            ok, image = video.retrieve()
            v = visage(image) if ok else None
            if v is not None:
                visages.append(v)
    video.release()
    return visages

X = np.empty((len(videos) * NB_IMAGES, TAILLE, TAILLE, 3), "uint8")
id_video, n, debut = [], 0, time.time()
with ThreadPoolExecutor(os.cpu_count()) as executeur:
    for bloc in range(0, len(videos), 100):          # par blocs : limite la memoire
        for i, visages in enumerate(executeur.map(extraire, videos["fichier"][bloc:bloc + 100]), start=bloc):
            X[n:n + len(visages)] = np.array(visages, "uint8").reshape(-1, TAILLE, TAILLE, 3)
            id_video += [i] * len(visages)
            n += len(visages)
        print(f"{min(bloc + 100, len(videos))}/{len(videos)} videos | {(time.time() - debut) / 60:.1f} min", flush=True)
X, id_video = X[:n], np.array(id_video)

videos["nb_visages"] = np.bincount(id_video, minlength=len(videos))
print("Videos sans visage, ignorees :")
display(videos.assign(sans_visage=videos["nb_visages"] == 0).groupby(["dataset", "y"])["sans_visage"].agg(["sum", "mean"]))
y_img = videos["y"].values[id_video]
#%%
# Controle visuel : on doit voir des visages, pas des murs ni des mains
plt.figure(figsize=(14, 5))
alea = np.random.default_rng(SEED)
cases = [(d, y) for d in videos["dataset"].unique() for y in (0, 1)]
for c, (d, y) in enumerate(cases):
    choix = np.where((videos["dataset"].values[id_video] == d) & (y_img == y))[0]
    for j, k in enumerate(alea.choice(choix, 2, replace=False)):
        plt.subplot(2, 6, j * 6 + c + 1)
        plt.imshow(X[k]); plt.axis("off"); plt.title(f"{d}\n{'faux' if y else 'reel'}", fontsize=9)
plt.tight_layout(); plt.savefig(SORTIE / "exemples.png", dpi=120); plt.show()
#%% md
## 4. Le réseau

1. On entraîne d'abord la dernière couche, avec EfficientNetB0 gelé.
2. On entraîne ensuite tout le réseau avec un petit taux d'apprentissage. Les BatchNormalization restent gelées.

Augmentations : miroir, rotation, lumière, contraste, compression JPEG, perte de résolution et flou.
Elles imitent ce que WhatsApp ou une mauvaise caméra font à une vidéo.
#%%
class Lots(tf.keras.utils.PyDataset):
    # Donne les images lot par lot
    def __init__(self, indices, augmenter=False, avec_y=True):
        super().__init__()
        self.indices, self.augmenter, self.avec_y = np.array(indices), augmenter, avec_y
        self.alea = np.random.default_rng(SEED)
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.indices) / BATCH_SIZE))

    def degrader(self, image):
        tirage = self.alea.random()
        if tirage < 0.3:
            _, code = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(self.alea.integers(30, 90))])
            return cv2.imdecode(code, cv2.IMREAD_COLOR)
        if tirage < 0.5:
            petit = int(self.alea.integers(80, 180))
            return cv2.resize(cv2.resize(image, (petit, petit)), (TAILLE, TAILLE))
        if tirage < 0.6:
            return cv2.GaussianBlur(image, (5, 5), 0)
        return image

    def __getitem__(self, i):
        k = self.indices[i * BATCH_SIZE:(i + 1) * BATCH_SIZE]
        x = X[k]                                      # copie : les originaux ne changent pas
        if self.augmenter:
            x = np.stack([self.degrader(image) for image in x])
        return (x, y_img[k]) if self.avec_y else x

    def on_epoch_end(self):
        if self.augmenter:
            self.alea.shuffle(self.indices)

def images(datasets, ensemble):
    ok = videos["dataset"].isin(datasets) & (videos["ensemble"] == ensemble)
    return np.where(ok.values[id_video])[0]

def entrainer(nom, datasets):
    tf.keras.utils.set_random_seed(SEED)
    base = EfficientNetB0(input_shape=(TAILLE, TAILLE, 3), include_top=False, weights="imagenet")
    entree = Input((TAILLE, TAILLE, 3))               # pixels 0-255 : la normalisation est dans le reseau
    x = RandomFlip("horizontal")(entree)
    x = RandomRotation(0.05)(x)
    x = RandomBrightness(0.2)(x)
    x = RandomContrast(0.2)(x)
    x = GlobalAveragePooling2D()(base(x, training=False))
    modele = Model(entree, Dense(1, activation="sigmoid")(Dropout(0.4)(x)))
    train, val = Lots(images(datasets, "train"), augmenter=True), Lots(images(datasets, "val"))
    print(f"\n===== {nom} : {len(train.indices)} images train, {len(val.indices)} images val =====")
    historique = []
    for etape, taux, epochs in [("tete", 1e-3, EPOCHS_TETE), ("fine-tuning", 1e-4, EPOCHS_FIN)]:
        for couche in base.layers:
            couche.trainable = etape == "fine-tuning" and not isinstance(couche, BatchNormalization)
        modele.compile(Adam(taux), "binary_crossentropy", metrics=[tf.keras.metrics.AUC(name="auc")])
        arret = EarlyStopping("val_auc", mode="max", patience=4, restore_best_weights=True, verbose=1)
        h = modele.fit(train, validation_data=val, epochs=epochs, callbacks=[arret], verbose=2)
        historique.append(pd.DataFrame(h.history).assign(etape=etape))
    historique = pd.concat(historique, ignore_index=True)
    historique.index += 1
    historique.to_csv(SORTIE / f"courbes_{nom}.csv", index_label="epoque")
    historique[["auc", "val_auc"]].plot(marker="o", grid=True, title=f"Modele {nom}", xlabel="Epoque", ylabel="AUC")
    plt.savefig(SORTIE / f"courbes_{nom}.png", dpi=120); plt.show()
    modele.save(SORTIE / f"modele_visage_{nom}.keras")
    p = modele.predict(Lots(np.arange(len(X)), avec_y=False), verbose=0).ravel()
    videos[f"p_{nom}"] = pd.Series(p).groupby(id_video).mean()   # score video = moyenne des images

ENTRAINEMENT = {"A": ["FakeAVCeleb"], "B": ["FakeAVCeleb", "FaceForensics++"]}
#%% md
## 5. Entraînement du modèle A (FakeAVCeleb seul)
#%%
entrainer("A", ENTRAINEMENT["A"])
#%% md
## 6. Entraînement du modèle B (FakeAVCeleb + FaceForensics++)
#%%
entrainer("B", ENTRAINEMENT["B"])
#%% md
## 7. Résultats

Chaque seuil est choisi sur la **validation**, puis appliqué sans changement aux deux tests.

- **AUC** : 0,5 = hasard, 1 = parfait. Elle ne dépend pas du seuil.
- **Exactitude équilibrée** : moyenne entre les réels bien classés et les faux bien classés.
#%%
utiles = videos[videos["nb_visages"] > 0]
bilan, seuils = [], {}
for nom, datasets in ENTRAINEMENT.items():
    val = utiles[(utiles["ensemble"] == "val") & utiles["dataset"].isin(datasets)]
    grille = np.round(np.arange(0.05, 0.96, 0.05), 2)
    seuils[nom] = max(grille, key=lambda s: (balanced_accuracy_score(val["y"], val[f"p_{nom}"] >= s), -abs(s - 0.5)))
    for dataset, t in utiles[utiles["ensemble"] == "test"].groupby("dataset"):
        pred = (t[f"p_{nom}"] >= seuils[nom]).astype(int)
        bilan.append({"Modele": nom, "Test": dataset, "Videos": len(t), "Seuil": seuils[nom],
                      "AUC": roc_auc_score(t["y"], t[f"p_{nom}"]),
                      "Exactitude": accuracy_score(t["y"], pred),
                      "Exactitude equilibree": balanced_accuracy_score(t["y"], pred),
                      "Reels accuses a tort": pred[t["y"] == 0].mean(),
                      "Faux detectes": pred[t["y"] == 1].mean()})
bilan = pd.DataFrame(bilan).sort_values(["Test", "Modele"]).reset_index(drop=True)
bilan.to_csv(SORTIE / "resultats_visage.csv", index=False)
videos.drop(columns="fichier").to_csv(SORTIE / "predictions_visage.csv", index=False)
display(bilan.round(3))

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
celeb_test = utiles[utiles["dataset"] == "Celeb-DF v2"]
for axe, nom in zip(axes, "AB"):
    ConfusionMatrixDisplay.from_predictions(celeb_test["y"], (celeb_test[f"p_{nom}"] >= seuils[nom]).astype(int), labels=[0, 1],
                                            display_labels=["Reel", "Faux"], cmap="Blues", colorbar=False, ax=axe)
    axe.set_title(f"Celeb-DF v2 - modele {nom}")
plt.tight_layout(); plt.savefig(SORTIE / "confusion_celeb.png", dpi=120); plt.show()
print("NOTEBOOK TERMINE" + (" (TEST_RAPIDE : scores sans valeur)" if TEST_RAPIDE else ""))
'''

ecrire_notebook(SOURCE, ICI / "visage_v2.ipynb")

with open(ICI.parents[1] / "audit_projet/manifest_groupe.csv", encoding="utf-8") as f:
    lignes = [{k: l[k] for k in ("source", "categorie", "ensemble", "chemin")} for l in csv.DictReader(f)]
personnes = {}
for l in lignes:
    assert personnes.setdefault(l["source"], l["ensemble"]) == l["ensemble"], "personne dans deux ensembles"
with open(ICI / "decoupage.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, lignes[0])
    w.writeheader()
    w.writerows(lignes)
print("decoupage.csv", len(lignes), "videos")
