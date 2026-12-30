"""Petit serveur appele par React. Lancer : uvicorn serveur:app --port 8000"""
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

import predire

TAILLE_MAX = 100 * 1024 * 1024               # 100 Mo
EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
verrou = Lock()                              # une analyse a la fois


@asynccontextmanager
async def demarrage(_):
    predire.modeles()                        # sinon la premiere video serait tres lente
    yield


app = FastAPI(title="Detection de deepfake V2", lifespan=demarrage)
# shortcut: accepte seulement React sur cette machine, ajouter l'adresse du site si l'application est mise en ligne
app.add_middleware(CORSMiddleware, allow_origin_regex=r"http://(localhost|127\.0\.0\.1):\d+", allow_methods=["POST"])


@app.post("/analyser")
def analyser(video: UploadFile = File(...)):
    extension = Path(video.filename or "").suffix.lower()
    if extension not in EXTENSIONS:
        raise HTTPException(415, "Format non accepté : utilisez mp4, mov, avi, mkv ou webm.")
    contenu = video.file.read(TAILLE_MAX + 1)
    if len(contenu) > TAILLE_MAX:
        raise HTTPException(413, "Vidéo trop lourde : 100 Mo maximum.")
    with tempfile.TemporaryDirectory() as dossier:       # la video est effacee apres l'analyse
        fichier = Path(dossier) / f"video{extension}"
        fichier.write_bytes(contenu)
        with verrou:
            resultat = predire.analyser(fichier)
    if resultat["score_visage"] is None and resultat["score_voix"] is None:
        raise HTTPException(422, "Aucun visage ni aucun son lisible dans cette vidéo.")
    return resultat
