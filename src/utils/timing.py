"""
Temps d'inférence : enregistrés par `predict` (un temps par document, ou par dossier pour un
jeu à plat), relus par `score` pour être reportés avec les métriques.

`predict` et `score` sont deux commandes séparées : le lien passe par le fichier
TIMINGS_FILE, écrit à la racine du dossier de prédiction.

Ce qui est mesuré : l'appel à `_process_batch` d'un document (lecture des images, crops,
génération, écriture des ALTO), hors chargement du modèle. La génération est synchrone (les
sorties sont décodées sur CPU), donc le temps mesuré inclut bien le calcul GPU.
"""
import csv
import os
import time
from pathlib import Path

TIMINGS_FILE = "inference_times.csv"
_FIELDS = ["document", "pages", "seconds", "device"]


def device_name():
    """Nom du GPU utilisé, ou 'cpu' : les temps ne se comparent que sur le même matériel."""
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return "cpu"


def read_timings(pred_dir):
    """{document: {'pages': int, 'seconds': float, 'device': str}} ; {} si aucun fichier."""
    path = Path(pred_dir) / TIMINGS_FILE
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {row["document"]: {"pages": int(row["pages"]), "seconds": float(row["seconds"]),
                                  "device": row.get("device", "")}
                for row in csv.DictReader(f)}


def record_timing(pred_dir, document, pages, seconds, device=None):
    """
    Ajoute ou remplace la ligne d'un document dans TIMINGS_FILE.
    Une reprise de run (fichiers déjà prédits sautés) remplace la ligne du document par le
    temps des seules pages traitées cette fois-ci, avec leur nombre : le temps par page reste
    juste.
    """
    timings = read_timings(pred_dir)
    timings[document] = {"pages": pages, "seconds": seconds, "device": device or device_name()}
    path = Path(pred_dir) / TIMINGS_FILE
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_FIELDS)
        writer.writeheader()
        for doc in sorted(timings):
            writer.writerow({"document": doc, **timings[doc]})
    os.replace(tmp, path)


class Timer:
    """with Timer() as t: ... ; t.seconds"""

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self._start
        return False


def timing_metrics(pred_dir, page_scores):
    """
    Métriques de temps pour results.csv, à partir de TIMINGS_FILE et des scores par page.

    time/seconds_per_page : sur toutes les pages chronométrées.
    time/seconds_per_line : sur les documents dont toutes les pages scorées ont été
        chronométrées dans le même run (sinon le nombre de lignes ne correspond pas au temps).
    Les scores par page doivent porter 'line_count' (et 'document' pour un jeu hiérarchique).

    Returns:
        dict (vide s'il n'y a pas de temps enregistrés).
    """
    timings = read_timings(pred_dir)
    if not timings:
        return {}

    pages_scored, lines_scored = {}, {}
    for s in page_scores or []:
        doc = s.get("document", "")
        pages_scored[doc] = pages_scored.get(doc, 0) + 1
        lines_scored[doc] = lines_scored.get(doc, 0) + s.get("line_count", 0)

    total_s = sum(t["seconds"] for t in timings.values())
    total_pages = sum(t["pages"] for t in timings.values())
    complete = [d for d, t in timings.items() if pages_scored.get(d) == t["pages"]]
    complete_lines = sum(lines_scored[d] for d in complete)
    devices = sorted({t["device"] for t in timings.values() if t["device"]})

    metrics = {
        "time/total_seconds": total_s,
        "time/pages_timed": total_pages,
        "time/seconds_per_page": total_s / total_pages if total_pages else None,
        "time/seconds_per_line": (sum(timings[d]["seconds"] for d in complete) / complete_lines
                                  if complete_lines else None),
        "time/lines_timed": complete_lines,
        "time/device": " | ".join(devices),
    }
    return metrics
