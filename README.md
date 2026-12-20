# Détection d'EPI (Sujet 17) — YOLOv8-nano

Pipeline : prétraitement (416×416) → features convolutionnelles (YOLOv8n) → fine-tuning → inférence + règle d'alerte.

## 1. Installation
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Dataset
Télécharger *Hard Hat Workers Dataset* (Kaggle : `andrewmvd/hard-hat-detection`) puis dézipper dans `data/raw/`
pour obtenir `data/raw/images/` et `data/raw/annotations/`.
```bash
python prepare_dataset.py --src data/raw --out data/yolo
```
Classes de ce dataset : `helmet`, `head` (tête nue), `person`. Il n'y a pas de classe gilet : pour détecter aussi
les gilets, fusionner un second dataset (ex. Roboflow « PPE ») et relancer `prepare_dataset.py` ;
`ppe_logic.py` gère déjà les classes `no_vest` / `no-hardhat`.

## 3. Entraînement
```bash
python train.py --epochs 50 --device cpu        # GPU : --device 0
```
Astuce : sur CPU, essaie d'abord `--epochs 3` pour valider la chaîne, puis lance sur Colab (GPU gratuit).

## 4. Évaluation
```bash
python evaluate.py
```
Résultats (mAP, P/R par classe, matrice de confusion, courbes PR) dans `runs/eval/`.

## 5. Démo
```bash
python infer.py --source photo.jpg
python infer.py --source 0 --show               # webcam
```

## 6. API
```bash
uvicorn api:app --port 8000
curl -F "file=@photo.jpg" http://localhost:8000/detect
```
`/detect` renvoie le JSON (détections + alerte), `/detect/image` renvoie l'image annotée.

## Règle d'alerte
Alerte dès qu'une classe « tête nue » (`head`) est détectée avec une confiance ≥ seuil.
