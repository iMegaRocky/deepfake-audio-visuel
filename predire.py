"""Analyse une video avec les deux modeles V2 (visage B + voix B).

    python predire.py video.mp4                      analyse une video
    python predire.py --tester dossier_FakeAVCeleb   compare avec videos_test.csv

La preparation est la meme que dans visage_v2.ipynb et voix_v2.ipynb : ne pas la modifier.
"""
import csv
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import librosa
import numpy as np

ICI = Path(__file__).resolve().parent
SEUIL_VISAGE, SEUIL_VOIX = 0.30, 0.75        # ligne B de resultats_fusion.csv, choisis sur la validation
NB_IMAGES, TAILLE_VISAGE = 8, 224
SR, DUREE, TAILLE, FMAX = 16000, 4, 128, 7000


@lru_cache(maxsize=1)
def modeles():
    import keras                             # charge une seule fois : c'est lent
    return [keras.models.load_model(ICI / "modeles" / f"modele_{nom}_B.keras") for nom in ("visage", "voix")]


# ---------- Visage (visage_v2.ipynb) ----------
def visage(image, haar, marge=1.3):
    H, W = image.shape[:2]
    r = min(1, 640 / max(H, W))
    gris = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None, fx=r, fy=r)
    boites = haar.detectMultiScale(gris, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
    if len(boites) == 0:
        return None
    x, y, w, h = max(boites, key=lambda b: b[2] * b[3]) / r
    cx, cy, demi = x + w / 2, y + h / 2, max(w, h) * marge / 2
    coupe = image[int(max(0, cy - demi)):int(min(H, cy + demi)), int(max(0, cx - demi)):int(min(W, cx + demi))]
    return cv2.cvtColor(cv2.resize(coupe, (TAILLE_VISAGE, TAILLE_VISAGE)), cv2.COLOR_BGR2RGB)


def extraire_visages(fichier):
    haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    video = cv2.VideoCapture(str(fichier))
    total = min(int(video.get(cv2.CAP_PROP_FRAME_COUNT)), 300)
    voulues = set(np.linspace(0, max(total - 1, 0), NB_IMAGES).round().astype(int).tolist())
    visages = []
    for i in range(total):
        if not video.grab():
            break
        if i in voulues:
            ok, image = video.retrieve()
            v = visage(image, haar) if ok else None
            if v is not None:
                visages.append(v)
    video.release()
    return visages


# ---------- Voix (voix_v2.ipynb) ----------
def lire_son(fichier):
    commande = ["ffmpeg", "-v", "error", "-nostdin", "-threads", "1", "-i", str(fichier), "-vn", "-t", "60",
                "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"]
    brut = subprocess.run(commande, capture_output=True, timeout=60).stdout
    son = np.frombuffer(brut[:len(brut) // 4 * 4], dtype=np.float32)
    if len(son) < SR // 2 or np.abs(son).max() < 1e-4:       # absent, trop court ou muet
        return None
    son, _ = librosa.effects.trim(son, top_db=40)
    n = SR * DUREE
    son = np.tile(son, int(np.ceil(n / len(son))))
    debut = (len(son) - n) // 2
    return son[debut:debut + n]


def spectrogramme(son):
    mel = librosa.feature.melspectrogram(y=son, sr=SR, n_fft=1024, hop_length=SR * DUREE // TAILLE, n_mels=TAILLE, fmax=FMAX)
    return ((librosa.power_to_db(mel, ref=np.max, top_db=80)[:, :TAILLE] + 80) / 80).astype("float32")[..., None]


# ---------- Decision (fusion_v2.ipynb) ----------
def decider(p_visage, p_voix):
    """Une video est fausse si le visage OU la voix est faux. Sans visage ou sans son, on ne dit jamais "REELLE"."""
    visage_faux = p_visage is not None and p_visage >= SEUIL_VISAGE
    voix_fausse = p_voix is not None and p_voix >= SEUIL_VOIX
    complet = p_visage is not None and p_voix is not None
    verdict = "FAUSSE" if visage_faux or voix_fausse else "REELLE" if complet else "INCOMPLETE"
    return verdict, "ABCD"[2 * visage_faux + voix_fausse] if complet else None


def analyser(fichier):
    m_visage, m_voix = modeles()
    visages, son = extraire_visages(fichier), lire_son(fichier)
    p_visage = float(m_visage.predict(np.stack(visages), verbose=0).mean()) if visages else None
    p_voix = float(m_voix.predict(spectrogramme(son)[None], verbose=0)[0, 0]) if son is not None else None
    verdict, categorie = decider(p_visage, p_voix)
    return {"verdict": verdict, "categorie": categorie, "score_visage": p_visage, "score_voix": p_voix,
            "seuil_visage": SEUIL_VISAGE, "seuil_voix": SEUIL_VOIX, "visages_detectes": len(visages)}


def tester(dossier):
    with open(ICI / "videos_test.csv", encoding="utf-8") as f:
        lignes = list(csv.DictReader(f))
    bons = 0
    for ligne in lignes:
        fichier = Path(dossier) / ligne["chemin"]
        if not fichier.is_file():
            print("ABSENTE ", ligne["chemin"])
            continue
        r = analyser(fichier)
        ecart = max((abs(r[f"score_{b}"] - float(ligne[f"score_{b}"])) for b in ("visage", "voix")
                     if r[f"score_{b}"] is not None and ligne[f"score_{b}"]), default=0)
        ok = r["verdict"] == ligne["verdict_attendu"]
        bons += ok
        print("OK      " if ok else "DIFFERENT", f"{r['verdict']:<10} attendu {ligne['verdict_attendu']:<10} "
              f"ecart de score {ecart:.3f} | {ligne['chemin']}")
    print(f"{bons}/{len(lignes)} verdicts identiques")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--tester":
        tester(sys.argv[2])
    elif len(sys.argv) == 2 and Path(sys.argv[1]).is_file():
        print(analyser(sys.argv[1]))
    else:
        sys.exit(__doc__)
