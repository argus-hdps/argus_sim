"""Zodiacal light at 500 nm from Leinert et al. (1998, A&AS 127, 1), Table 16, in S10 units.

Rows are helioecliptic longitude lambda - lambda_sun (deg, folded to 0-180), columns are |ecliptic latitude|
(deg). Table 16 is the S10 version of Table 17 (which gives the same map in 1e-8 W m^-2 sr^-1 um^-1, a factor
1.28 larger). The beta = 90 column is the ecliptic-pole value of the table caption and Sect. 8.3.1,
60 +- 3 S10, the same at every longitude. The table is an update of Levasseur-Regourd & Dumont (1980).

``ZODIACAL_S10`` holds the table as printed, NaN where it has no entry: within 15 deg of the Sun at low
latitude (lambda - lambda_sun <= 10 deg and beta <= 10 deg), which is never above the horizon in a night with
the Sun below -18 deg. ``ZODIACAL_S10_FILLED`` sets those blanks to the row's first tabulated value so that the
grid can be interpolated everywhere.
"""

import numpy as np

HELIO_LON_DEG = np.array([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 60, 75, 90, 105, 120, 135, 150, 165, 180])

ABS_BETA_DEG = np.array([0, 5, 10, 15, 20, 25, 30, 45, 60, 75, 90])

POLE_S10 = 60.0

_ = np.nan

# fmt: off
# Shape: (len(HELIO_LON_DEG), len(ABS_BETA_DEG)); the last column is the pole value.
ZODIACAL_S10 = np.array([
    [   _,    _,    _, 2450, 1260,  770,  500,  215,  117,   78, 60],  # lambda - lambda_sun = 0
    [   _,    _,    _, 2300, 1200,  740,  490,  212,  117,   78, 60],  # 5
    [   _,    _, 3700, 1930, 1070,  675,  460,  206,  116,   78, 60],  # 10
    [9000, 5300, 2690, 1450,  870,  590,  410,  196,  114,   78, 60],  # 15
    [5000, 3500, 1880, 1100,  710,  495,  355,  185,  110,   77, 60],  # 20
    [3000, 2210, 1350,  860,  585,  425,  320,  174,  106,   76, 60],  # 25
    [1940, 1460,  955,  660,  480,  365,  285,  162,  102,   74, 60],  # 30
    [1290,  990,  710,  530,  400,  310,  250,  151,   98,   73, 60],  # 35
    [ 925,  735,  545,  415,  325,  264,  220,  140,   94,   72, 60],  # 40
    [ 710,  570,  435,  345,  278,  228,  195,  130,   91,   70, 60],  # 45
    [ 395,  345,  275,  228,  190,  163,  143,  105,   81,   67, 60],  # 60
    [ 264,  248,  210,  177,  153,  134,  118,   91,   73,   64, 60],  # 75
    [ 202,  196,  176,  151,  130,  115,  103,   81,   67,   62, 60],  # 90
    [ 166,  164,  154,  133,  117,  104,   93,   75,   64,   60, 60],  # 105
    [ 147,  145,  138,  120,  108,   98,   88,   70,   60,   58, 60],  # 120
    [ 140,  139,  130,  115,  105,   95,   86,   70,   60,   57, 60],  # 135
    [ 140,  139,  129,  116,  107,   99,   91,   75,   62,   56, 60],  # 150
    [ 153,  150,  140,  129,  118,  110,  102,   81,   64,   56, 60],  # 165
    [ 180,  166,  152,  139,  127,  116,  105,   82,   65,   56, 60],  # 180
], dtype=np.float64)
# fmt: on

del _


def _fill_near_sun(table: np.ndarray) -> np.ndarray:
    filled = table.copy()
    for row in filled:
        row[np.isnan(row)] = row[np.isfinite(row)][0]
    return filled


ZODIACAL_S10_FILLED = _fill_near_sun(ZODIACAL_S10)
