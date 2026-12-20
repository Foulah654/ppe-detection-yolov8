"""Règles métier : décide s'il y a une non-conformité EPI à partir des détections."""

HELMET = {"helmet", "hardhat", "hard_hat", "hard-hat"}
# Classes qui signalent directement une non-conformité (tête nue, absence de casque / gilet)
VIOLATION = {"head", "no_helmet", "no-helmet", "no-hardhat", "no_hardhat", "no_vest", "no-vest"}


def analyse(dets):
    """dets : liste de dicts {label, conf, box:[x1,y1,x2,y2]} -> résumé de conformité."""
    violations = [d for d in dets if d["label"] in VIOLATION]
    helmets = [d for d in dets if d["label"] in HELMET]
    persons = [d for d in dets if d["label"] == "person"]
    return {
        "n_persons": len(persons),
        "n_helmets": len(helmets),
        "n_violations": len(violations),
        "alert": len(violations) > 0,
        "message": "ALERTE : tête nue détectée (casque manquant)" if violations else "Conforme",
        "violations": violations,
    }
