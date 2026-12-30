# Détection de deepfakes audio-visuels

Un réseau regarde le visage, un autre écoute la voix. Si l'un des deux trouve quelque chose de suspect, la vidéo est déclarée fausse.

## Méthode

| Partie | Entrée | Modèle | Seuil |
|---|---|---|---|
| Visage | jusqu'à 8 images | EfficientNetB0 (transfer learning) | 0,30 |
| Voix | 4 secondes de son, en spectrogramme log-Mel | petit CNN | 0,75 |

Le score du visage est la moyenne des scores des images. La vidéo est déclarée fausse si `visage >= 0,30` **ou** `voix >= 0,75`. Les deux seuils sont choisis sur la validation.

## Résultats

| Test | Résultat |
|---|---|
| FakeAVCeleb, visage + voix | 96,5 % (279 vidéos sur 289), F1 macro 0,953 |
| Celeb-DF v2, visage, jamais vu | AUC 0,718 |
| In-the-Wild, voix, jamais vu | AUC 0,558 (son propre) et 0,701 (avec bruit), moyenne de 5 entraînements |

AUC : 0,5 = hasard, 1 = parfait.

## Limites

Le système est bon sur FakeAVCeleb, mais fragile sur des vidéos inconnues : il accuse souvent de vraies vidéos à tort. Une alerte n'est pas une preuve.

## Lancer le projet

Il faut Python 3.12, Node.js et ffmpeg (Mac : `brew install ffmpeg`, Windows : `winget install Gyan.FFmpeg`).

Le serveur :

```bash
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn serveur:app --port 8000
```

Sous Windows : `py -3.12 -m venv venv`, puis `venv\Scripts\activate`.

L'interface, dans un deuxième terminal :

```bash
cd interface-react
npm install
npm run dev
```

## Contenu

| Dossier ou fichier | Rôle |
|---|---|
| `interface-react/` | Interface web |
| `serveur.py`, `predire.py` | Serveur et calcul du verdict |
| `modeles/` | Modèle du visage et modèle de la voix |
| `resultats/` | Résultats principaux et figures |
| `recherche/` | Notebooks d'entraînement et résultats détaillés |
| `LISEZ_MOI.md` | Guide technique du serveur et des tests |

Les vidéos et les sons des datasets ne sont pas dans ce dépôt.

## Auteurs

- Manal Nafea : visage, entraînements, application
- Ahmed Yassine Metkoul : voix, fusion, audit des données

Encadrés par Pr. Oussama Hmidani et Pr. Ismaili Alaoui El Mehdi.
Faculté des Sciences de Meknès, Université Moulay Ismaïl, 2026-2027.
