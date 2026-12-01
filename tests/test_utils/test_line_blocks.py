"""Tests du regroupement spatial des lignes en blocs (src/utils/line_blocks.py)."""
import pytest

from src.utils.line_blocks import estimate_line_spacing, group_lines_into_blocks, line_box


def _line(line_id, x0, y0, x1, y1, block_id="b1", text="t"):
    return {"id": line_id, "block_id": block_id, "text": text,
            "boundary": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]}


def _ids(blocks):
    return [[line["id"] for line in block] for block in blocks]


def test_line_box():
    assert line_box(_line("a", 10, 20, 50, 40)) == (10, 20, 50, 40)
    assert line_box({"boundary": None}) is None
    assert line_box({"boundary": [[0, 0], [0, 0], [0, 0], [0, 0]]}) is None


def test_estimate_line_spacing():
    """Interligne = pas entre centres, indépendant de la hauteur des polygones ; repli sur la hauteur."""
    tall = [line_box(_line(f"l{i}", 10, 40 * i, 290, 40 * i + 80)) for i in range(6)]
    assert estimate_line_spacing(tall, 0.5) == 40

    sparse = [line_box(_line("a", 10, 0, 290, 25)), line_box(_line("b", 10, 60, 290, 85))]
    assert estimate_line_spacing(sparse, 0.5) == 60  # polygones bas, interligne grand

    side = [line_box(_line("a", 10, 50, 200, 80)), line_box(_line("b", 100, 52, 290, 82))]
    assert estimate_line_spacing(side, 0.5) == 15  # paire côte à côte : plancher h/2

    alone = [line_box(_line("a", 10, 0, 290, 30))]
    assert estimate_line_spacing(alone, 0.5) == 30


def test_k_validation():
    assert group_lines_into_blocks([], k=4) == []
    with pytest.raises(ValueError):
        group_lines_into_blocks([], k=0)


def test_group_two_interleaved_columns_in_one_zone():
    """Deux colonnes dans un même TextBlock, ordre ALTO entrelacé G/D : un bloc par colonne, ordre visuel."""
    lines = []
    for i in range(4):
        y = 50 + 40 * i
        lines.append(_line(f"L{i}", 10, y, 290, y + 30))
        lines.append(_line(f"R{i}", 330, y, 610, y + 30))

    assert _ids(group_lines_into_blocks(lines, k=4)) == [["L0", "L1", "L2", "L3"], ["R0", "R1", "R2", "R3"]]


def test_group_visual_order_inside_block():
    """Ordre ALTO différent de l'ordre vertical : le bloc suit l'ordre visuel (celui que lit le modèle)."""
    lines = [_line("l1", 10, 90, 290, 120), _line("l0", 10, 50, 290, 80), _line("l2", 10, 130, 290, 160)]

    assert _ids(group_lines_into_blocks(lines, k=4)) == [["l0", "l1", "l2"]]


def test_group_wide_line_does_not_merge_columns():
    """Une ligne large au-dessus de deux colonnes (titre) ne les soude pas (cas cgm_34)."""
    lines = [_line("title", 10, 10, 610, 40)]
    for i in range(4):
        y = 50 + 40 * i
        lines.append(_line(f"L{i}", 10, y, 290, y + 30))
        lines.append(_line(f"R{i}", 330, y, 610, y + 30))

    blocks = _ids(group_lines_into_blocks(lines, k=4))

    assert ["R0", "R1", "R2", "R3"] in blocks
    for b in blocks:
        assert len({line_id[0] for line_id in b if line_id != "title"}) <= 1


def test_group_foreign_line_inside_crop_splits_block():
    """Une glose d'une autre zone entre deux lignes serait visible dans le crop : le bloc est coupé."""
    lines = [_line("l0", 10, 50, 290, 80), _line("l1", 10, 90, 290, 120),
             _line("gloss", 100, 78, 160, 92, block_id="glosses")]

    assert sorted(map(tuple, _ids(group_lines_into_blocks(lines, k=4)))) == [("gloss",), ("l0",), ("l1",)]


def test_group_initial_between_lines_splits_block():
    """Une initiale (ligne GT à part) entre deux lignes du bloc, dans la largeur du crop : coupure."""
    # l0 non indentée : le crop du bloc couvre la colonne de l'initiale
    lines = [_line("l0", 10, 50, 290, 80), _line("l1", 60, 90, 290, 120), _line("l2", 60, 130, 290, 160),
             _line("Q", 10, 85, 50, 125)]

    blocks = _ids(group_lines_into_blocks(lines, k=4))

    assert ["l0", "l1", "l2"] not in blocks
    assert ["Q"] in blocks


def test_group_obstacle_inside_crop_splits_block():
    """Un obstacle (ligne visible hors cible) entre deux lignes coupe le bloc ; ailleurs, il est sans effet."""
    lines = [_line("l0", 10, 50, 290, 80), _line("l1", 10, 90, 290, 120)]
    between = [[100, 78], [160, 78], [160, 92], [100, 92]]
    elsewhere = [[400, 300], [500, 300], [500, 330], [400, 330]]

    assert _ids(group_lines_into_blocks(lines, k=4, obstacles=[between])) == [["l0"], ["l1"]]
    assert _ids(group_lines_into_blocks(lines, k=4, obstacles=[elsewhere])) == [["l0", "l1"]]


def test_group_edge_overflow_tolerated():
    """Polygones de 2 interlignes de haut (cas AM_242) : le débord sur les voisines ne coupe pas les blocs."""
    lines = [_line(f"l{i}", 10, 40 * i, 290, 40 * i + 80) for i in range(8)]

    assert _ids(group_lines_into_blocks(lines, k=4)) == [[f"l{i}" for i in range(4)],
                                                         [f"l{i}" for i in range(4, 8)]]


def test_group_side_by_side_lines():
    """Deux lignes à la même hauteur qui se recouvrent (ligne coupée en deux polygones) : pas dans un bloc."""
    lines = [_line("a", 10, 50, 200, 80), _line("b", 100, 52, 290, 82)]

    assert _ids(group_lines_into_blocks(lines, k=4)) == [["a"], ["b"]]


def test_group_missing_line_splits_block():
    """Un trou de 2 interlignes (ligne absente du layout) coupe le bloc ; 1 interligne non."""
    lines = [_line(f"l{i}", 10, 50 + 40 * i, 290, 80 + 40 * i) for i in (0, 1, 2, 4, 5)]

    assert _ids(group_lines_into_blocks(lines, k=4)) == [["l0", "l1", "l2"], ["l4", "l5"]]


def test_group_k_limit():
    lines = [_line(f"l{i}", 10, 50 + 40 * i, 290, 80 + 40 * i) for i in range(6)]

    assert [len(b) for b in group_lines_into_blocks(lines, k=4)] == [4, 2]
    assert [len(b) for b in group_lines_into_blocks(lines, k=1)] == [1] * 6


def test_group_scale_invariant():
    """Mêmes blocs quelle que soit la résolution de la page (pas de seuil en pixels)."""
    def page(s):
        return [_line(f"{c}{i}", x * s, (50 + 40 * i) * s, (x + 280) * s, (80 + 40 * i) * s)
                for i in range(3) for c, x in [("L", 10), ("R", 330)]]

    assert _ids(group_lines_into_blocks(page(0.1), k=4)) == _ids(group_lines_into_blocks(page(10), k=4))


def test_group_respect_zones_option():
    """respect_zones=False : deux lignes contiguës de zones différentes (zone mal attribuée) se groupent."""
    lines = [_line("a", 10, 50, 290, 80, block_id="z1"), _line("b", 10, 90, 290, 120, block_id="z2")]

    assert _ids(group_lines_into_blocks(lines, k=4)) == [["a"], ["b"]]
    assert _ids(group_lines_into_blocks(lines, k=4, respect_zones=False)) == [["a", "b"]]


def test_group_lines_without_polygon_are_singletons():
    lines = [_line("a", 10, 50, 290, 80), {"id": "x", "block_id": "b1", "boundary": None},
             _line("b", 10, 90, 290, 120)]

    assert _ids(group_lines_into_blocks(lines, k=4)) == [["a", "b"], ["x"]]
