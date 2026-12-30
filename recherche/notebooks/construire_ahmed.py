"""Genere V2/voix_v2.ipynb, voix_v2_colab.ipynb, voix_v2_graines_colab.ipynb et fusion_v2.ipynb."""
from pathlib import Path

from ecrire_notebook import ecrire_notebook

ICI = Path(__file__).parent
TROUVER = r'''
def trouver(nom):
    # Cherche un fichier ou un dossier dans les Inputs, sans parcourir les dossiers de medias
    for racine, dossiers, fichiers in os.walk(ENTREES, followlinks=True):
        if nom in dossiers or nom in fichiers:
            return Path(racine) / nom
        if any(f.endswith((".mp4", ".flac", ".wav")) for f in fichiers):
            dossiers.clear()
    raise FileNotFoundError(f"{nom} introuvable : verifier les Inputs Kaggle.")
'''

VOIX = r'''
#%% md
# Voix V2 : est-ce que le modèle généralise ?

On entraîne **trois fois le même petit CNN** (celui de la V1) :

| Modèle | Données | Sons abîmés pendant l'entraînement |
|---|---|---|
| **A0** | FakeAVCeleb | non |
| **A** | FakeAVCeleb | oui |
| **B** | FakeAVCeleb + ASVspoof 2019 | oui |

- A0 → A montre l'effet des sons abîmés sur la **résistance au bruit**.
- A → B montre l'effet du deuxième dataset sur la **généralisation**.

Le test externe est **In-the-Wild** : il ne sert ni à entraîner, ni à choisir un modèle, ni à choisir un seuil.
#%% md
## 1. Bibliothèques et réglages
#%%
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score, roc_auc_score
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (Activation, BatchNormalization, Conv2D, Dense, Dropout, GaussianNoise,
                                     GlobalAveragePooling2D, Input, MaxPooling2D, RandomTranslation)
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

SEED = 42

TEST_RAPIDE = True      # True : verification | False : vrai entrainement
SR = 16000              # 16 000 valeurs de son par seconde
DUREE = 4               # secondes utilisees
TAILLE = 128            # spectrogramme 128 x 128
FMAX = 7000             # frequence maximale (Hz)
BATCH_SIZE = 64
EPOCHS = 2 if TEST_RAPIDE else 40          # avec arret automatique
NB_ASV_TRAIN, NB_ASV_VAL, NB_WILD = 1000, 250, 1000     # nombre de sons PAR CLASSE

ENTREES = Path(os.environ.get("ENTREES_DEEPFAKE", "/kaggle/input"))
SORTIE = Path(os.environ.get("SORTIE_DEEPFAKE", "/kaggle/working"))
print("TensorFlow", tf.__version__, "| GPU :", tf.config.list_physical_devices("GPU"))
if TEST_RAPIDE:
    print("ATTENTION : TEST_RAPIDE, les scores n'ont aucune valeur.")
#%% md
## 2. Trouver les sons

Étiquette `y` : 0 = voix réelle, 1 = voix fausse.
#%%
''' + TROUVER.strip() + r'''

# FakeAVCeleb : meme decoupage que Manal
fake = pd.read_csv(trouver("decoupage.csv"))
racine_fake = trouver("RealVideo-RealAudio").parent
fake["fichier"] = [str(racine_fake / c) for c in fake["chemin"]]
fake["y"] = fake["categorie"].isin(["B", "D"]).astype(int)
fake["dataset"] = "FakeAVCeleb"

# ASVspoof 2019 LA : les locuteurs de "train" et de "dev" sont differents (separation officielle)
protocoles = trouver("ASVspoof2019_LA_cm_protocols")
parties = []
for ensemble, partie, fin, nb in [("train", "train", "trn", NB_ASV_TRAIN), ("val", "dev", "trl", NB_ASV_VAL)]:
    t = pd.read_csv(protocoles / f"ASVspoof2019.LA.cm.{partie}.{fin}.txt", sep=r"\s+", header=None,
                    names=["locuteur", "nom", "_", "categorie", "cle"])
    assert set(t["cle"]) == {"bonafide", "spoof"}, "Protocole ASVspoof inattendu"
    t["y"] = (t["cle"] == "spoof").astype(int)
    t = pd.concat([g.sample(min(nb, len(g)), random_state=SEED) for _, g in t.groupby("y")])
    t["chemin"] = f"ASVspoof2019_LA_{partie}/flac/" + t["nom"] + ".flac"
    t["fichier"] = [str(protocoles.parent / c) for c in t["chemin"]]
    parties.append(t.assign(ensemble=ensemble, dataset="ASVspoof 2019"))
asv = pd.concat(parties)

# In-the-Wild : le dossier "real" ou "fake" donne l'etiquette
racine_wild = trouver("release_in_the_wild")
wild = pd.DataFrame({"fichier": sorted(str(p) for p in racine_wild.rglob("*.wav"))})
wild["chemin"] = [str(Path(f).relative_to(racine_wild)) for f in wild["fichier"]]
wild["categorie"] = [Path(f).parent.name for f in wild["fichier"]]
assert set(wild["categorie"]) == {"real", "fake"}, f"Dossiers inattendus : {set(wild['categorie'])}"
wild["y"] = (wild["categorie"] == "fake").astype(int)
wild = pd.concat([g.sample(min(NB_WILD, len(g)), random_state=SEED) for _, g in wild.groupby("y")])
wild["ensemble"], wild["dataset"] = "test", "In-the-Wild"

COLONNES = ["dataset", "ensemble", "categorie", "chemin", "fichier", "y"]
sons = pd.concat([fake[COLONNES], asv[COLONNES], wild[COLONNES]], ignore_index=True)
if TEST_RAPIDE:
    sons = sons.groupby(["dataset", "ensemble", "y"]).head(16).reset_index(drop=True)
existe = sons["fichier"].map(os.path.isfile)
print("Fichiers introuvables :", int((~existe).sum()))
assert existe.mean() > 0.95, sons.loc[~existe, "fichier"].head().tolist()
sons = sons[existe].reset_index(drop=True)
display(sons.groupby(["dataset", "ensemble", "y"]).size().unstack())
#%% md
## 3. Transformer les sons en images

Chaque son devient un spectrogramme log-Mel, comme dans la V1. On prépare aussi des versions abîmées :

- **train et validation** : bruit au hasard, et une fois sur deux une qualité « téléphone » ;
- **test** : deux conditions fixes, *bruit 15 dB* et *téléphone 8 kHz*.
#%%
def lire_son(fichier):
    # -t 60 : jamais plus de 60 s de son en memoire, meme si un fichier est anormal
    commande = ["ffmpeg", "-v", "error", "-nostdin", "-threads", "1", "-i", fichier, "-vn", "-t", "60",
                "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"]
    brut = subprocess.run(commande, capture_output=True, timeout=60).stdout
    son = np.frombuffer(brut[:len(brut) // 4 * 4], dtype=np.float32)
    if len(son) < SR // 2 or np.abs(son).max() < 1e-4:       # absent, trop court ou muet
        return None
    son, _ = librosa.effects.trim(son, top_db=40)            # le silence ne doit pas servir d'indice
    n = SR * DUREE
    son = np.tile(son, int(np.ceil(n / len(son))))           # trop court : on repete
    debut = (len(son) - n) // 2
    return son[debut:debut + n]                              # 4 secondes au milieu

def ajouter_bruit(son, snr, alea):
    # snr en decibels : plus il est petit, plus le bruit est fort
    puissance = np.mean(son ** 2) / 10 ** (snr / 10)
    return son + alea.normal(0, np.sqrt(puissance), len(son)).astype("float32")

def telephone(son):
    # 8 000 valeurs par seconde : les aigus au-dessus de 4 kHz disparaissent
    return librosa.resample(librosa.resample(son, orig_sr=SR, target_sr=8000), orig_sr=8000, target_sr=SR)

def spectrogramme(son):
    mel = librosa.feature.melspectrogram(y=son, sr=SR, n_fft=1024, hop_length=SR * DUREE // TAILLE, n_mels=TAILLE, fmax=FMAX)
    return ((librosa.power_to_db(mel, ref=np.max, top_db=80)[:, :TAILLE] + 80) / 80).astype("float32")[..., None]

def preparer(i):
    son = lire_son(sons.at[i, "fichier"])
    if son is None:
        return None
    alea = np.random.default_rng([SEED, i])
    if sons.at[i, "ensemble"] == "test":
        versions = [son, ajouter_bruit(son, 15, alea), telephone(son)]
    else:
        base = telephone(son) if alea.random() < 0.5 else son
        versions = [son, ajouter_bruit(base, alea.uniform(5, 30), alea)]
    return [spectrogramme(v) for v in versions]

# X[0] : son propre | X[1] : abime (train, val) ou bruit 15 dB (test) | X[2] : telephone (test seulement)
X = np.zeros((3, len(sons), TAILLE, TAILLE, 1), "float32")
utile, debut = np.zeros(len(sons), bool), time.time()
print("Processeurs :", os.cpu_count(), "| memoire totale :", round(psutil.virtual_memory().total / 1e9), "Go", flush=True)
# Chaque bloc de 100 sons est enregistre : apres une coupure, on reprend au lieu de recommencer
CACHE = SORTIE / ("cache_test" if TEST_RAPIDE else "cache_complet")
CACHE.mkdir(parents=True, exist_ok=True)
with ThreadPoolExecutor(min(4, os.cpu_count())) as executeur:
    for bloc in range(0, len(sons), 100):
        fin = min(bloc + 100, len(sons))
        chemins, fichier = sons["chemin"][bloc:fin].to_numpy(str), CACHE / f"bloc_{bloc:05}.npz"
        repris = False
        if fichier.exists():
            with np.load(fichier) as d:
                repris = np.array_equal(d["chemins"], chemins)       # memes sons, dans le meme ordre
                if repris:
                    X[:, bloc:fin], utile[bloc:fin] = d["X"], d["utile"]
        if not repris:
            for i, versions in enumerate(executeur.map(preparer, range(bloc, fin)), start=bloc):
                if versions is not None:
                    X[:len(versions), i] = versions
                    utile[i] = True
            temporaire = CACHE / "en_cours.npz"                      # une coupure ici ne laisse pas de bloc abime
            np.savez_compressed(temporaire, X=X[:, bloc:fin].astype("float16"), utile=utile[bloc:fin], chemins=chemins)
            temporaire.replace(fichier)
            X[:, bloc:fin] = X[:, bloc:fin].astype("float16")        # meme precision avec ou sans reprise
        print(f"{fin}/{len(sons)} sons | {(time.time() - debut) / 60:.1f} min | "
              f"memoire utilisee : {psutil.virtual_memory().used / 1e9:.1f} Go{' | repris' if repris else ''}", flush=True)
print("Sons ignores (absents, muets ou trop courts) :", int((~utile).sum()))
X, sons = X[:, utile], sons[utile].reset_index(drop=True)
y = sons["y"].values
#%%
# Controle visuel
plt.figure(figsize=(14, 5))
cases = [(d, c) for d in sons["dataset"].unique() for c in (0, 1)]
for j, (d, c) in enumerate(cases):
    k = np.where((sons["dataset"] == d) & (y == c))[0][0]
    for v, nom in enumerate(["propre", "abime"]):
        plt.subplot(2, 6, v * 6 + j + 1)
        plt.imshow(X[v, k, :, :, 0], origin="lower", aspect="auto", cmap="magma"); plt.axis("off")
        plt.title(f"{d}\n{'fausse' if c else 'reelle'}, {nom}", fontsize=8)
plt.tight_layout(); plt.savefig(SORTIE / "exemples_voix.png", dpi=120); plt.show()
#%% md
## 4. Le réseau

C'est le CNN régularisé de la V1 : trois blocs convolution, Batch Normalization, pooling, puis Dropout.
Le même réseau et les mêmes réglages servent aux trois modèles.
#%%
def creer_cnn():
    couches = [Input((TAILLE, TAILLE, 1)),
               RandomTranslation(height_factor=0.0, width_factor=0.1, fill_mode="wrap"),   # decalage dans le temps
               GaussianNoise(0.03)]
    for filtres in (32, 64, 128):
        couches += [Conv2D(filtres, 3, padding="same", use_bias=False), BatchNormalization(momentum=0.9),
                    Activation("relu"), MaxPooling2D()]
    return Sequential(couches + [GlobalAveragePooling2D(), Dense(128, activation="relu"), Dropout(0.4),
                                 Dense(1, activation="sigmoid")])

def donnees(datasets, ensemble, versions):
    k = np.where(sons["dataset"].isin(datasets) & (sons["ensemble"] == ensemble))[0]
    return np.concatenate([X[v, k] for v in versions]), np.tile(y[k], len(versions))

def predire(modele, x):
    return modele.predict(x, batch_size=128, verbose=0).ravel()

MODELES = {"A0": (["FakeAVCeleb"], [0]),
           "A": (["FakeAVCeleb"], [0, 1]),
           "B": (["FakeAVCeleb", "ASVspoof 2019"], [0, 1])}
CONDITIONS = ["Propre", "Bruit 15 dB", "Telephone 8 kHz"]
seuils, p_test = {}, {}

for nom, (datasets, versions) in MODELES.items():
    tf.keras.utils.set_random_seed(SEED)
    (x_tr, y_tr), (x_va, y_va) = donnees(datasets, "train", versions), donnees(datasets, "val", versions)
    print(f"\n===== {nom} : {len(x_tr)} spectrogrammes train, {len(x_va)} val =====")
    modele = creer_cnn()
    modele.compile(Adam(5e-4), "binary_crossentropy", metrics=[tf.keras.metrics.AUC(name="auc")])
    h = modele.fit(x_tr, y_tr, validation_data=(x_va, y_va), epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=2, callbacks=[
        EarlyStopping("val_auc", mode="max", patience=8, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau("val_loss", factor=0.5, patience=3, min_lr=1e-6)])
    historique = pd.DataFrame(h.history)
    historique.index += 1
    historique.to_csv(SORTIE / f"courbes_voix_{nom}.csv", index_label="epoque")
    historique[["auc", "val_auc"]].plot(marker="o", grid=True, title=f"Voix - modele {nom}", xlabel="Epoque", ylabel="AUC")
    plt.savefig(SORTIE / f"courbes_voix_{nom}.png", dpi=120); plt.show()
    modele.save(SORTIE / f"modele_voix_{nom}.keras")

    # Seuil choisi sur la validation seulement
    p_val = predire(modele, x_va)
    grille = np.round(np.arange(0.05, 0.96, 0.05), 2)
    seuils[nom] = max(grille, key=lambda s: (balanced_accuracy_score(y_va, p_val >= s), -abs(s - 0.5)))
    p_test[nom] = [predire(modele, X[v]) for v in range(3)]
    sons[f"p_{nom}"] = p_test[nom][0]                        # son propre : sert a la fusion
#%% md
## 5. Résultats

Le seuil de chaque modèle vient de la validation. Il reste **le même** pour toutes les lignes.

- **AUC** : 0,5 = hasard, 1 = parfait. Elle ne dépend pas du seuil.
- Si l'AUC reste haute mais que l'exactitude chute avec du bruit, le seuil n'est plus adapté : c'était le défaut de la version PyTorch.
#%%
bilan = []
for nom in MODELES:
    for dataset in ["FakeAVCeleb", "In-the-Wild"]:
        k = np.where((sons["dataset"] == dataset) & (sons["ensemble"] == "test"))[0]
        for condition, p in zip(CONDITIONS, p_test[nom]):
            pred = (p[k] >= seuils[nom]).astype(int)
            bilan.append({"Modele": nom, "Test": dataset, "Condition": condition, "Sons": len(k), "Seuil": seuils[nom],
                          "AUC": roc_auc_score(y[k], p[k]), "Exactitude": accuracy_score(y[k], pred),
                          "Exactitude equilibree": balanced_accuracy_score(y[k], pred),
                          "Reelles accusees a tort": pred[y[k] == 0].mean(), "Fausses detectees": pred[y[k] == 1].mean()})
bilan = pd.DataFrame(bilan)
bilan.to_csv(SORTIE / "resultats_voix.csv", index=False)
sons.drop(columns="fichier").to_csv(SORTIE / "predictions_voix.csv", index=False)
display(bilan.round(3))

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
k = np.where(sons["dataset"] == "In-the-Wild")[0]
for axe, nom in zip(axes, MODELES):
    ConfusionMatrixDisplay.from_predictions(y[k], (p_test[nom][0][k] >= seuils[nom]).astype(int), labels=[0, 1],
                                            display_labels=["Reelle", "Fausse"], cmap="Blues", colorbar=False, ax=axe)
    axe.set_title(f"In-the-Wild - modele {nom}")
plt.tight_layout(); plt.savefig(SORTIE / "confusion_in_the_wild.png", dpi=120); plt.show()
print("NOTEBOOK TERMINE" + (" (TEST_RAPIDE : scores sans valeur)" if TEST_RAPIDE else ""))
'''

FUSION = r'''
#%% md
# Fusion V2 : visage + voix

> Une vidéo est **fausse** si son visage est faux **ou** si sa voix est fausse.

Ce notebook lit les deux fichiers de prédictions. Il n'entraîne rien et n'a pas besoin de GPU.

- **Fusion A** : les deux modèles entraînés sur FakeAVCeleb seul.
- **Fusion B** : les deux modèles entraînés avec un dataset de plus. C'est la version finale, choisie d'avance.
#%%
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score

SEED = 42
ENTREES = Path(os.environ.get("ENTREES_DEEPFAKE", "/kaggle/input"))
SORTIE = Path(os.environ.get("SORTIE_DEEPFAKE", "/kaggle/working"))

''' + TROUVER.strip() + r'''

def lire(nom, suffixe):
    t = pd.read_csv(trouver(nom))
    t = t.loc[t["dataset"] == "FakeAVCeleb", ["chemin", "ensemble", "categorie", "p_A", "p_B"]]
    return t.rename(columns={"p_A": f"{suffixe}_A", "p_B": f"{suffixe}_B"})

visage, voix = lire("predictions_visage.csv", "visage"), lire("predictions_voix.csv", "voix")
videos = visage.merge(voix, on=["chemin", "ensemble", "categorie"], validate="one_to_one")
print("Videos visage :", len(visage), "| voix :", len(voix), "| communes :", len(videos))
assert len(videos) >= 0.95 * max(len(visage), len(voix)), \
    "Peu de videos communes : meme decoupage.csv et TEST_RAPIDE = False dans les deux notebooks ?"
incompletes = videos.filter(like="_").isna().any(axis=1)
print("Videos sans visage detecte, ignorees :", int(incompletes.sum()))
videos = videos[~incompletes].reset_index(drop=True)
videos["y"] = (videos["categorie"] != "A").astype(int)
videos["personne"] = videos["chemin"].str.split("/").str[-2]
display(videos.groupby(["ensemble", "categorie"]).size().unstack())
#%% md
## Seuils et résultats

Les deux seuils sont choisis sur la validation (meilleur F1 macro sur A, B, C, D), puis appliqués une seule fois au test.
#%%
def categories(p_visage, p_voix, s_visage, s_voix):
    v, a = p_visage >= s_visage, p_voix >= s_voix
    return np.select([~v & ~a, ~v & a, v & ~a], ["A", "B", "C"], "D")

val, test = videos[videos["ensemble"] == "val"], videos[videos["ensemble"] == "test"].copy()
grille = np.round(np.arange(0.05, 0.96, 0.05), 2)
alea = np.random.default_rng(SEED)
bilan = []
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for axe, m in zip(axes, "AB"):
    def score(s):
        return f1_score(val["categorie"], categories(val[f"visage_{m}"], val[f"voix_{m}"], *s), average="macro", zero_division=0)
    s_visage, s_voix = max(((a, b) for a in grille for b in grille), key=lambda s: (score(s), -abs(s[0] - .5) - abs(s[1] - .5)))
    test[f"predite_{m}"] = categories(test[f"visage_{m}"], test[f"voix_{m}"], s_visage, s_voix)
    test[f"fausse_{m}"] = (test[f"predite_{m}"] != "A").astype(int)

    # Marge d'incertitude : on retire au sort les PERSONNES du test 1000 fois
    groupes = [g for _, g in test.groupby("personne")]
    tirages = [pd.concat([groupes[i] for i in alea.integers(0, len(groupes), len(groupes))]) for _ in range(1000)]
    f1 = [f1_score(t["y"], t[f"fausse_{m}"], average="macro", zero_division=0) for t in tirages]
    ligne = {"Fusion": m, "Videos": len(test), "Seuil visage": s_visage, "Seuil voix": s_voix,
             "Exactitude": accuracy_score(test["y"], test[f"fausse_{m}"]),
             "F1 macro": f1_score(test["y"], test[f"fausse_{m}"], average="macro"),
             "F1 min 95 %": np.percentile(f1, 2.5), "F1 max 95 %": np.percentile(f1, 97.5),
             "Exactitude ABCD": accuracy_score(test["categorie"], test[f"predite_{m}"])}
    for c in "ABCD":        # part des videos de cette categorie bien classees reel / faux
        ligne[f"Reussite {c}"] = (test[f"fausse_{m}"] == test["y"])[test["categorie"] == c].mean()
    bilan.append(ligne)
    ConfusionMatrixDisplay.from_predictions(test["categorie"], test[f"predite_{m}"], labels=list("ABCD"),
                                            display_labels=["A reel", "B voix", "C visage", "D les deux"],
                                            cmap="Blues", colorbar=False, ax=axe)
    axe.set_title(f"Fusion {m} - test FakeAVCeleb")
plt.tight_layout(); plt.savefig(SORTIE / "confusion_fusion.png", dpi=120); plt.show()

bilan = pd.DataFrame(bilan)
bilan.to_csv(SORTIE / "resultats_fusion.csv", index=False)
test.to_csv(SORTIE / "predictions_fusion.csv", index=False)
display(bilan.round(3).T)
print("Toujours repondre faux donnerait :", round(test["y"].mean(), 3), "d'exactitude")
print("NOTEBOOK TERMINE")
#%% md
**Limite :** ce test vient de FakeAVCeleb. La généralisation est mesurée séparément pour le visage (Celeb-DF v2) et pour la voix
(In-the-Wild), pas pour la fusion complète.
'''

COLAB = r'''
#%% md
# Préparation Colab

Cette cellule connecte votre Google Drive, puis télécharge les datasets **sur la machine de Colab**, pas sur votre ordinateur.
La première fois, elle demande le fichier `decoupage.csv`.

Les résultats vont dans **Mon Drive / deepfake_v2**. Si Colab se coupe, refaites simplement *Exécution → Tout exécuter*.
#%%
import os
from pathlib import Path

import kagglehub
from google.colab import drive, files

drive.mount("/content/drive")
SORTIE_DRIVE = Path("/content/drive/MyDrive/deepfake_v2")
SORTIE_DRIVE.mkdir(exist_ok=True)
if not (SORTIE_DRIVE / "decoupage.csv").exists():
    print("Choisissez le fichier decoupage.csv")
    (SORTIE_DRIVE / "decoupage.csv").write_bytes(next(iter(files.upload().values())))

entrees = Path("/content/entrees")
entrees.mkdir(exist_ok=True)
liens = {"decoupage": SORTIE_DRIVE / "decoupage.csv"}
for nom in ["wahbmohamed/deepfakevidsdataset", "anishsarkar22/asvpoof-2019-dataset-la", "bhaveshkumars/release-in-the-wild"]:
    print("Dataset :", nom, flush=True)
    liens[nom.split("/")[1]] = kagglehub.dataset_download(nom)
for nom, cible in liens.items():
    lien = entrees / ("decoupage.csv" if nom == "decoupage" else nom)
    lien.unlink(missing_ok=True)
    lien.symlink_to(cible)
os.environ["ENTREES_DEEPFAKE"], os.environ["SORTIE_DEEPFAKE"] = str(entrees), str(SORTIE_DRIVE)
print("Pret. Resultats dans :", SORTIE_DRIVE)
'''

# Meme reseau, memes donnees et memes modeles que voix_v2 : on recopie ce passage au lieu de le reecrire
RESEAU = VOIX[VOIX.index("def creer_cnn"):VOIX.index("seuils, p_test = {}, {}")]

GRAINES = r'''
#%% md
# Voix V2 : les écarts sont-ils stables ?

Un réseau commence avec des poids tirés au hasard. La **graine** fixe ce hasard. On refait donc les trois entraînements
(A0, A, B) avec **5 autres graines**, sans changer aucun réglage. Si un modèle gagne avec les 5 graines, l'écart est stable.

Ce notebook lit les sons déjà préparés dans **Mon Drive / deepfake_v2**. Il ne télécharge aucun dataset.
Si Colab se coupe, refaites *Exécution → Tout exécuter* : les entraînements terminés sont gardés.
#%%
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (Activation, BatchNormalization, Conv2D, Dense, Dropout, GaussianNoise,
                                     GlobalAveragePooling2D, Input, MaxPooling2D, RandomTranslation)
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

GRAINES = [1, 2, 3, 4, 5]
TAILLE, BATCH_SIZE, EPOCHS = 128, 64, 40          # comme voix_v2

if "SORTIE_DEEPFAKE" not in os.environ:
    from google.colab import drive
    drive.mount("/content/drive")
SORTIE = Path(os.environ.get("SORTIE_DEEPFAKE", "/content/drive/MyDrive/deepfake_v2"))
print("TensorFlow", tf.__version__, "| GPU :", tf.config.list_physical_devices("GPU"))
#%% md
## 1. Relire les sons préparés
#%%
sons = pd.read_csv(SORTIE / "predictions_voix.csv")[["dataset", "ensemble", "categorie", "chemin", "y"]]
morceaux, chemins = [], []
for fichier in sorted((SORTIE / "cache_complet").glob("bloc_*.npz")):
    with np.load(fichier) as d:
        morceaux.append(d["X"][:, d["utile"]].astype("float32"))
        chemins.append(d["chemins"][d["utile"]])
assert morceaux, f"Aucun son prepare dans {SORTIE / 'cache_complet'}"
X = np.concatenate(morceaux, axis=1)
del morceaux
# Les etiquettes viennent du CSV : l'ordre doit etre exactement le meme que dans le cache
assert np.array_equal(np.concatenate(chemins), sons["chemin"].to_numpy(str)), "Cache et predictions_voix.csv differents"
y = sons["y"].values
print(len(sons), "sons relus")
display(sons.groupby(["dataset", "ensemble", "y"]).size().unstack())
#%% md
## 2. Entraîner A0, A et B avec chaque graine

Comme avant, chaque seuil est choisi sur la validation seulement.
#%%
''' + RESEAU.rstrip() + r'''
JOURNAL = SORTIE / "resultats_graines.csv"
lignes = pd.read_csv(JOURNAL).to_dict("records") if JOURNAL.exists() else []
faits = {(l["Graine"], l["Modele"]) for l in lignes}

for graine in GRAINES:
    for nom, (datasets, versions) in MODELES.items():
        if (graine, nom) in faits:
            print(f"Graine {graine}, modele {nom} : deja fait")
            continue
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(graine)
        (x_tr, y_tr), (x_va, y_va) = donnees(datasets, "train", versions), donnees(datasets, "val", versions)
        modele = creer_cnn()
        modele.compile(Adam(5e-4), "binary_crossentropy", metrics=[tf.keras.metrics.AUC(name="auc")])
        h = modele.fit(x_tr, y_tr, validation_data=(x_va, y_va), epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0, callbacks=[
            EarlyStopping("val_auc", mode="max", patience=8, restore_best_weights=True),
            ReduceLROnPlateau("val_loss", factor=0.5, patience=3, min_lr=1e-6)])
        p_val = predire(modele, x_va)
        grille = np.round(np.arange(0.05, 0.96, 0.05), 2)
        seuil = max(grille, key=lambda s: (balanced_accuracy_score(y_va, p_val >= s), -abs(s - 0.5)))
        for dataset in ["FakeAVCeleb", "In-the-Wild"]:
            k = np.where((sons["dataset"] == dataset) & (sons["ensemble"] == "test"))[0]
            for v, condition in enumerate(CONDITIONS):
                p = predire(modele, X[v, k])
                lignes.append({"Graine": graine, "Modele": nom, "Test": dataset, "Condition": condition, "Seuil": seuil,
                               "AUC": roc_auc_score(y[k], p),
                               "Exactitude equilibree": balanced_accuracy_score(y[k], p >= seuil)})
        # Une coupure pendant l'ecriture ne doit pas abimer le journal
        temporaire = JOURNAL.with_suffix(".tmp")
        pd.DataFrame(lignes).to_csv(temporaire, index=False)
        temporaire.replace(JOURNAL)
        print(f"Graine {graine}, modele {nom} : {len(h.history['loss'])} epoques, "
              f"AUC In-the-Wild propre = {lignes[-3]['AUC']:.3f}", flush=True)
#%% md
## 3. Résultats

- Premier tableau : AUC moyenne sur les 5 graines, avec le minimum et le maximum.
- Deuxième tableau : écart entre deux modèles **de la même graine**. `Graines positives` = 5 ou 0 : l'écart va toujours dans le même sens.
#%%
r = pd.DataFrame(lignes)
r = r[r["Graine"].isin(GRAINES)]
resume = r.groupby(["Test", "Condition", "Modele"])[["AUC", "Exactitude equilibree"]].agg(["mean", "min", "max"])
resume.columns = [f"{mesure} {stat}" for mesure, stat in resume.columns]
resume.to_csv(SORTIE / "resume_graines.csv")
display(resume.round(3))

auc = r.pivot(index=["Test", "Condition", "Graine"], columns="Modele", values="AUC")
ecarts = pd.concat({f"{a} - {b}": auc[a] - auc[b] for a, b in [("A", "A0"), ("B", "A"), ("B", "A0")]}, names=["Ecart"])
ecarts = ecarts.groupby(["Test", "Condition", "Ecart"]).agg(
    **{"Moyenne": "mean", "Min": "min", "Max": "max", "Graines positives": lambda e: int((e > 0).sum())})
ecarts.to_csv(SORTIE / "ecarts_graines.csv")
display(ecarts.round(3))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for axe, dataset in zip(axes, ["FakeAVCeleb", "In-the-Wild"]):
    for j, nom in enumerate(MODELES):
        for c, condition in enumerate(CONDITIONS):
            p = r[(r["Test"] == dataset) & (r["Condition"] == condition) & (r["Modele"] == nom)]["AUC"]
            position = c + (j - 1) * 0.22
            axe.scatter([position] * len(p), p, color=f"C{j}", alpha=0.6, label=nom if c == 0 else None)
            axe.hlines(p.mean(), position - 0.08, position + 0.08, color=f"C{j}", linewidth=3)
    axe.axhline(0.5, color="gray", linestyle="--", linewidth=1)
    axe.set_xticks(range(3), CONDITIONS); axe.set_title(f"Test {dataset}"); axe.grid(axis="y", alpha=0.3)
axes[0].set_ylabel("AUC (0,5 = hasard)"); axes[0].legend(title="Modele", loc="lower left")
plt.tight_layout(); plt.savefig(SORTIE / "graines.png", dpi=120); plt.show()
print("NOTEBOOK TERMINE :", r["Graine"].nunique(), "graines")
'''

ecrire_notebook(VOIX, ICI / "voix_v2.ipynb")
ecrire_notebook(COLAB + VOIX, ICI / "voix_v2_colab.ipynb")
ecrire_notebook(FUSION, ICI / "fusion_v2.ipynb")
ecrire_notebook(GRAINES, ICI / "voix_v2_graines_colab.ipynb")
