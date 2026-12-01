"""
Regroupement des lignes d'une page en blocs de k lignes pour la HTR multiligne
(VLMMultiLineHTRTask), à l'inférence comme à l'entraînement.

Principe : un bloc est recadré par le rectangle englobant de ses lignes, et le modèle
transcrit ce qu'il voit de haut en bas. Un bloc n'est donc correct que si
  (1) ses lignes sont empilées verticalement dans une même colonne, dans l'ordre
      visuel, et
  (2) aucune autre ligne n'apparaît entre elles dans le crop.
Sinon, le texte produit est réattribué aux mauvais identifiants de ligne (cf.
work_docs/06_resultats_multiligne_k4_test.md §4.2).

L'ordre de lecture de la page (ordre ALTO) n'est pas utilisé et n'est pas modifié :
les textes reviennent sur leurs lignes par identifiant. Un layout fautif (colonnes
entrelacées dans un même TextBlock, glose mal rattachée) ne produit donc pas de décalage ;
au pire il produit des blocs de moins de k lignes.

Les seuils verticaux sont exprimés en interlignes, estimés sur la page : ils ne
dépendent ni de la résolution de l'image ni de la hauteur des polygones, qui varie
beaucoup d'un corpus à l'autre (de 0,7 à 2 interlignes selon l'annotation).
"""

# Valeurs par défaut, justifiées dans group_lines_into_blocks
DEFAULTS = {
    'respect_zones': True,
    'min_x_overlap': 0.5,
    'min_center_step': 0.5,
    'max_center_gap': 1.6,
    'min_x_cover': 0.25,
}


def line_box(line):
    """Rectangle (x0, y0, x1, y1) du polygone d'une ligne (dict ou liste de points), None si absent ou d'aire nulle."""
    boundary = line.get('boundary') if isinstance(line, dict) else line
    if not boundary or len(boundary) < 3:
        return None
    xs = [p[0] for p in boundary]
    ys = [p[1] for p in boundary]
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    if x1 - x0 <= 0 or y1 - y0 <= 0:
        return None
    return x0, y0, x1, y1


def _center(box):
    return (box[1] + box[3]) / 2


def _x_overlap_ratio(a, b):
    """Recouvrement horizontal de deux rectangles, rapporté à la largeur du plus étroit."""
    inter = min(a[2], b[2]) - max(a[0], b[0])
    return max(0.0, inter) / max(1e-9, min(a[2] - a[0], b[2] - b[0]))


def _lower_median(values):
    values = sorted(values)
    return values[(len(values) - 1) // 2]


def estimate_line_spacing(boxes, min_x_overlap):
    """
    Interligne de la page : médiane (basse) des distances entre le centre de chaque ligne
    et celui de la plus proche ligne située plus bas dans la même colonne (recouvrement
    horizontal >= min_x_overlap). Les paires côte à côte (distance quasi nulle) ou séparées
    par un blanc sont minoritaires et ne déplacent pas la médiane.

    Plancher à une demi-hauteur médiane de polygone : un polygone couvre au moins le corps
    des lettres, donc l'interligne ne descend pas sous ce plancher sur une page normale.
    Il ne joue que sur une page de quelques lignes où la plupart des paires mesurées sont
    côte à côte (sinon l'interligne estimé serait quasi nul). Page sans aucune paire :
    hauteur médiane des polygones.
    """
    half_height = _lower_median([b[3] - b[1] for b in boxes]) / 2
    steps = []
    for a in boxes:
        below = [_center(b) - _center(a) for b in boxes
                 if _center(b) > _center(a) and _x_overlap_ratio(a, b) >= min_x_overlap]
        if below:
            steps.append(min(below))
    if not steps:
        return 2 * half_height
    return max(_lower_median(steps), half_height)


def vertical_chains(idx, boxes, min_x_overlap, min_step):
    """
    Découpe les lignes `idx` en chaînes verticales (une colonne de texte = une chaîne).
    i -> j si j est, parmi les lignes qui recouvrent i horizontalement (>= min_x_overlap) et
    dont le centre est au moins min_step plus bas, la plus haute, ET si réciproquement i est
    la plus basse de celles au-dessus de j. Chaque chaîne est rendue de haut en bas.

    Pourquoi pas des colonnes par composantes connexes (DBSCAN sur x, comme sort_dbscan dans
    src/utils/sorting.py) : la connexité est transitive, et une seule ligne large (titre,
    ligne à cheval sur la gouttière) soude alors deux colonnes ; leurs lignes, triées par
    hauteur, s'entrelacent (cas observé sur cgm_34). La réciprocité limite une ligne large à
    un seul voisin au-dessus et un seul en dessous.
    """
    def above_below(i, sign):
        return [j for j in idx
                if sign * (_center(boxes[j]) - _center(boxes[i])) >= min_step
                and _x_overlap_ratio(boxes[i], boxes[j]) >= min_x_overlap]

    nxt, prv = {}, {}
    for i in idx:
        below, above = above_below(i, +1), above_below(i, -1)
        if below:
            nxt[i] = min(below, key=lambda j: _center(boxes[j]))
        if above:
            prv[i] = max(above, key=lambda j: _center(boxes[j]))
    link = {i: j for i, j in nxt.items() if prv.get(j) == i}

    has_parent = set(link.values())
    chains = []
    for i in sorted(idx, key=lambda i: _center(boxes[i])):
        if i not in has_parent:
            chain = [i]
            while chain[-1] in link:
                chain.append(link[chain[-1]])
            chains.append(chain)
    return chains


def intrudes(band, other, min_x_cover):
    """
    Vrai si la ligne `other` s'intercale dans un bloc : son centre est dans `band` et elle
    occupe au moins min_x_cover de sa largeur dans la largeur du crop.
    `band` = (x0, y_haut, x1, y_bas) : largeur du crop, et hauteur allant du centre de la
    première ligne du bloc au centre de la dernière.
    """
    cy = _center(other)
    if not band[1] < cy < band[3]:
        return False
    cover = min(band[2], other[2]) - max(band[0], other[0])
    return cover > 0 and cover >= min_x_cover * (other[2] - other[0])


def group_lines_into_blocks(lines, k, obstacles=(), respect_zones=True, min_x_overlap=0.5,
                            min_center_step=0.5, max_center_gap=1.6, min_x_cover=0.25):
    """
    Groupe les lignes en blocs d'au plus k lignes spatialement cohérents, chaque bloc dans
    l'ordre visuel (de haut en bas).

    Étapes :
      1. Interligne de la page (estimate_line_spacing), unité des seuils verticaux.
      2. Par zone (TextBlock) si respect_zones, chaînes verticales (vertical_chains).
      3. Découpe de chaque chaîne de haut en bas : la ligne suivante rejoint le bloc courant
         si le bloc a moins de k lignes, si elle est à au plus max_center_gap interlignes de la
         précédente, et si aucune autre ligne ne s'intercale (intrudes) ; sinon elle ouvre un
         nouveau bloc.

    Paramètres et choix des valeurs par défaut :
      respect_zones (True) : comportement de la version précédente (aucun bloc à cheval sur
          deux TextBlocks). False permet de regrouper des lignes contiguës mal réparties entre
          zones ; le test d'intrusion reste la garantie dans les deux cas.
      min_x_overlap (0,5) : deux lignes sont dans la même colonne si elles se recouvrent
          horizontalement sur au moins la moitié de la plus étroite. Une ligne courte (fin de
          paragraphe, ligne indentée) est contenue dans sa colonne (recouvrement 1) ; deux
          colonnes voisines ne se recouvrent pas (≈ 0). Tout seuil entre les deux convient.
      min_center_step (0,5 interligne) : en dessous, deux lignes sont considérées côte à côte
          (même hauteur) et non l'une sous l'autre ; on ne les met pas dans le même bloc, car
          l'ordre dans lequel le modèle les lirait (gauche-droite ou haut-bas) est ambigu.
          Une ligne suivante normale est à ≈ 1 interligne ; deux morceaux d'une même ligne
          coupée en deux polygones sont à ≈ 0.
      max_center_gap (1,6 interligne) : au-delà, le bloc est coupé. Une ligne absente du
          layout (non annotée, non détectée) ou un blanc laisse un trou d'environ 2
          interlignes ; ce qui s'y trouve serait dans le crop sans être dans la cible.
          1,6 sépare ce cas des variations normales d'interligne.
      min_x_cover (0,25) : une ligne qui s'intercale n'est comptée que si au moins un quart de
          sa largeur est dans le crop ; tolère le bord d'une ligne de la colonne voisine qui
          mord sur le crop de quelques lettres.

    Le test d'intrusion ne regarde que la bande entre les centres de la première et de la
    dernière ligne du bloc, pas tout le rectangle : le rectangle d'un bloc contient presque
    toujours un bout de la ligne juste au-dessus et de la ligne juste en dessous, parce que
    les polygones débordent sur leurs voisines (hampes, jambages, annotation généreuse). Ce
    débord existe déjà en ligne-à-ligne et dans les données d'entraînement actuelles ; le
    compter interdirait presque tout bloc sur les pages à polygones hauts (AM_242 : 72 % de
    lignes isolées). Ce qui fausse la cible, c'est une ligne vue *entre* deux lignes du bloc.

    Args:
        lines: lignes (dicts avec 'boundary', 'block_id', ...).
        k: nombre maximal de lignes par bloc (k=1 : ligne-à-ligne).
        obstacles: polygones visibles mais exclus des blocs (à l'entraînement : lignes sans
            texte GT) ; ils ne doivent pas s'intercaler dans un bloc.

    Returns:
        Liste de blocs (listes de lignes, de haut en bas), dans l'ordre de leur première
        ligne dans `lines`. Une ligne sans polygone exploitable forme un bloc à elle seule.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")

    boxes = [line_box(line) for line in lines]
    valid = [i for i, b in enumerate(boxes) if b is not None]
    blocks = [[i] for i, b in enumerate(boxes) if b is None]

    if valid:
        unit = estimate_line_spacing([boxes[i] for i in valid], min_x_overlap)
        obstacle_boxes = [b for b in map(line_box, obstacles) if b is not None]

        zones = {}
        for i in valid:
            zones.setdefault(lines[i].get('block_id') if respect_zones else None, []).append(i)

        for zone in zones.values():
            for chain in vertical_chains(zone, boxes, min_x_overlap, min_center_step * unit):
                current, crop = [chain[0]], boxes[chain[0]]
                for i in chain[1:]:
                    b = boxes[i]
                    grown = (min(crop[0], b[0]), min(crop[1], b[1]), max(crop[2], b[2]), max(crop[3], b[3]))
                    band = (grown[0], _center(boxes[current[0]]), grown[2], _center(b))
                    others = [boxes[j] for j in valid if j not in current and j != i] + obstacle_boxes
                    if (len(current) < k
                            and _center(b) - _center(boxes[current[-1]]) <= max_center_gap * unit
                            and not any(intrudes(band, o, min_x_cover) for o in others)):
                        current.append(i)
                        crop = grown
                    else:
                        blocks.append(current)
                        current, crop = [i], b
                blocks.append(current)

    blocks.sort(key=min)
    return [[lines[i] for i in block] for block in blocks]
