# Interface React — Démo soutenance V2

Interface professionnelle (React + Vite) qui appelle le serveur FastAPI à la racine du dépôt.

## Lancer la démo (2 terminaux)

### 1) API d'inférence (Python 3.12 + ffmpeg)

Depuis la racine du dépôt :

```bash
python3.12 -m venv venv
# Windows: venv\Scripts\activate
# macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
uvicorn serveur:app --port 8000
```

L'API expose `POST http://localhost:8000/analyser`.

### 2) Interface React

Depuis `interface-react/` :

```bash
npm install
npm run dev
```

Puis ouvrir l'URL affichée (http://localhost:5173).

> L'URL de l'API est configurable : créer un fichier `.env` avec `VITE_API_URL=http://localhost:8000`.

## Build de production

```bash
npm run build
npm run preview
```

## Vérification recommandée avant soutenance

1. Lancer `python predire.py --tester "chemin/vers/FakeAVCeleb"` → `11/11 verdicts identiques`.
2. Dans l'interface, tester 1 vidéo par catégorie (A/B/C/D) du fichier `videos_test.csv`.
3. Tester un cas incomplet (sans son / sans visage) et un mauvais format.
4. Garder le discours prudent : résultat indicatif, généralisation limitée hors domaine.
