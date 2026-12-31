"""A made-up feed in the shape of the self-employment step's eleven Chronicle packages.

The names, dimensions, units and areas are those of PolicyEngine/chronicle's packages
``eurostat/lfs*_2025``, ``inasti/*`` and
``fps_social_security/actuarial_study_self_employed_2019``. They are written by hand
here, so that the tests don't take them from the generator.

The figures are the published ones, because the generator refuses any other. They are
typed here a second time, from the sources. Only the keys and labels are made up.
"""

from __future__ import annotations

from test_support.microcosm_build.be_jobs_on import _fact

BELGIUM = {"level": "country", "id": "BE", "vintage": "current", "name": "Belgium"}
AREAS = {
    "BE": BELGIUM,
    **{
        area: {"level": "nuts1", "id": area, "vintage": "NUTS_2024", "name": area}
        for area in ("BE1", "BE2", "BE3")
    },
}
CODES = {"both_sexes": "T", "male": "M", "female": "F"}
AGES = (
    "Y15-24",
    "Y25-29",
    "Y30-34",
    "Y35-39",
    "Y40-44",
    "Y45-49",
    "Y50-54",
    "Y55-59",
    "Y60-64",
    "Y_GE65",
)
#: Published: self-employed people, and everybody, of 15 to 64.
WORKING = {
    "male": {"BE": 452_800, "BE1": 49_400, "BE2": 294_400, "BE3": 108_900},
    "female": {"BE": 242_300, "BE1": 20_400, "BE2": 159_400, "BE3": 62_500},
}
RESIDENTS = {
    "male": {"BE": 3_750_300, "BE1": 428_900, "BE2": 2_149_500, "BE3": 1_171_900},
    "female": {"BE": 3_730_100, "BE1": 433_900, "BE2": 2_126_400, "BE3": 1_169_900},
}
#: Published: AGES in their order, then everybody from 15.
BY_AGE = {
    ("self_employed", "both_sexes"): (
        *(19_800, 48_400, 81_700, 93_800, 99_000, 98_700, 88_300, 92_300, 73_200),
        *(45_700, 740_800),
    ),
    ("self_employed", "male"): (
        *(12_800, 27_700, 50_900, 59_100, 64_900, 66_600, 57_900, 64_000, 48_900),
        *(32_500, 485_200),
    ),
    ("self_employed", "female"): (
        *(7_000, 20_700, 30_800, 34_700, 34_100, 32_000, 30_400, 28_300, 24_300),
        *(13_200, 255_600),
    ),
    ("residents", "both_sexes"): (
        *(1_388_000, 726_200, 770_200, 775_200, 765_300, 752_400, 759_300, 772_200),
        *(771_700, 2_324_000, 9_804_400),
    ),
    ("residents", "male"): (
        *(708_300, 363_200, 384_000, 384_800, 380_100, 376_000, 381_800, 388_600),
        *(383_500, 1_062_800, 4_813_100),
    ),
    ("residents", "female"): (
        *(679_700, 363_000, 386_200, 390_400, 385_200, 376_300, 377_500, 383_600),
        *(388_200, 1_261_200, 4_991_300),
    ),
}
#: Published: people of 25 to 49 by household, those in work, and the percentage of the
#: latter who are self-employed. The package leaves three percentages out.
HOMES = {
    "male": {
        "TOTAL": (1_888_100, 1_607_200, 16.8),
        "A1_CH": (25_200, 21_600, None),
        "A_CPL_CH": (727_500, 673_300, 18.9),
        "A_OTH_CH": (145_200, 120_500, None),
        "A_CH": (897_900, 815_300, 19.1),
        "A_NCH": (990_200, 791_900, 14.5),
    },
    "female": {
        "TOTAL": (1_901_500, 1_485_600, 10),
        "A1_CH": (152_800, 102_300, 8.2),
        "A_CPL_CH": (781_400, 636_800, 12),
        "A_OTH_CH": (225_800, 152_300, None),
        "A_CH": (1_160_000, 891_400, 11.2),
        "A_NCH": (741_500, 594_200, 8.2),
    },
}
#: Published: women of 25 to 49 by the age of their youngest child, and those in work.
YOUNGEST = {
    "TOTAL": (1_901_500, 1_485_600),
    "Y_LT6": (520_100, 378_500),
    "Y6-11": (367_900, 290_400),
    "Y_GE12": (272_000, 222_400),
    "NAP": (741_500, 594_200),
}
#: Published: INASTI's classes, and the people whose income it doesn't know.
CLASSES = {
    "main": {
        "zero_or_less": 37_104,
        "positive_below_main_minimum": 168_623,
        "main_minimum_to_intermediate": 439_342,
        "intermediate_to_maximum": 33_225,
        "above_maximum": 22_884,
        "all": 701_178,
    },
    "side": {
        "zero_or_less": 73_229,
        "positive_below_side_threshold": 63_215,
        "side_threshold_to_main_minimum": 70_463,
        "main_minimum_to_intermediate": 17_181,
        "intermediate_to_maximum": 545,
        "above_maximum": 329,
        "all": 224_962,
    },
}
UNKNOWN = {"main": 94_103, "side": 98_532}
#: The edges that INASTI names for each class.
EDGES = {
    "zero_or_less": {"upper_edge": "zero", "upper_edge_included": "yes"},
    "positive_below_main_minimum": {
        "lower_edge": "one_cent",
        "lower_edge_included": "yes",
        "upper_edge": "main_minimum",
        "upper_edge_included": "no",
    },
    "positive_below_side_threshold": {
        "lower_edge": "zero",
        "lower_edge_included": "no",
        "upper_edge": "side_threshold",
        "upper_edge_included": "no",
    },
    "side_threshold_to_main_minimum": {
        "lower_edge": "side_threshold",
        "lower_edge_included": "yes",
        "upper_edge": "main_minimum",
        "upper_edge_included": "no",
    },
    "main_minimum_to_intermediate": {
        "lower_edge": "main_minimum",
        "lower_edge_included": "yes",
        "upper_edge": "intermediate_threshold",
        "upper_edge_included": "yes",
    },
    "intermediate_to_maximum": {
        "lower_edge": "intermediate_threshold",
        "lower_edge_included": "no",
        "upper_edge": "main_maximum",
        "upper_edge_included": "yes",
    },
    "above_maximum": {"lower_edge": "main_maximum", "lower_edge_included": "no"},
    "all": {},
}


def by_age(what, sex):
    """The ten published ages, and everybody from 15."""

    return dict(zip((*AGES, "Y_GE15"), BY_AGE[what, sex], strict=True))


def _one(source, period, record_set, dimensions, value, unit="count", method="sum"):
    dimensions = dict(sorted(dimensions.items()))
    fact = _fact(
        source,
        {"type": "calendar_year", "value": period},
        # A copy, because a test may change one fact's area.
        dict(AREAS[dimensions.get("geo", "BE")]),
        record_set,
        f"{record_set}.v1".replace(f".cy{period}", ""),
        dimensions,
        value,
    )
    # Some members are numbers, and labels are keyed by text.
    fact["dimension_value_labels"] = {
        name: {str(member): str(member)} for name, member in dimensions.items()
    }
    fact["observed_measure"]["unit"] = unit
    fact["aggregation"] = {"method": method}
    return fact


def _survey(table, name, measure, code, dimensions, cells, **kind):
    """One of Eurostat's record sets. ``cells``: the varying dimension and its figures."""

    varying, figures = cells
    shared = {"freq": "A", "geo": "BE", "time": 2025, "unit": "THS_PER", **dimensions}
    return [
        _one(
            ("eurostat", measure, f"eurostat.{table}.{code}"),
            2025,
            f"eurostat.{table}.cy2025.{name}",
            {**shared, varying: member},
            figure,
            **kind,
        )
        for member, figure in figures.items()
    ]


def eurostat_facts():
    """The six packages of the labour force survey that come together: 101 facts."""

    facts = []
    for what, table, measure, code, more in (
        (
            "self_employed",
            "lfsa_egaps",
            "self_employed_people",
            "SELF",
            {"wstatus": "SELF"},
        ),
        (
            "residents",
            "lfsa_pganws",
            "people",
            "POP",
            {"wstatus": "POP", "citizen": "TOTAL"},
        ),
    ):
        for sex in CODES:
            facts += _survey(
                table,
                f"{sex}.{what}.by_age",
                measure,
                code,
                {"sex": CODES[sex], **more},
                ("age", by_age(what, sex)),
            )
    for sex in ("male", "female"):
        shared = {"sex": CODES[sex], "age": "Y15-64"}
        facts += _survey(
            "lfst_r_lfe2estat",
            f"{sex}.self_employed.by_region",
            "self_employed_people",
            "SELF",
            {**shared, "wstatus": "SELF"},
            ("geo", WORKING[sex]),
        )
        facts += _survey(
            "lfst_r_lfsd2pop",
            f"{sex}.residents.by_region",
            "people",
            "THS_PER",
            {**shared, "isced11": "TOTAL"},
            ("geo", RESIDENTS[sex]),
        )
        shares = {
            home: share for home, (*_, share) in HOMES[sex].items() if share is not None
        }
        facts += _survey(
            "lfst_hhsety",
            f"{sex}.self_employed_share.by_household_composition",
            "self_employed_share",
            "PC",
            {"sex": CODES[sex], "age": "Y25-49", "unit": "PC"},
            ("phhcomp", shares),
            unit="percent",
            method="rate",
        )
    for column, (name, measure, code) in enumerate(
        (("residents", "people", "POP"), ("employed", "people_in_work", "EMP"))
    ):
        facts += _survey(
            "lfst_hhacwnc",
            f"female.{name}.by_age_of_youngest_child",
            measure,
            code,
            {"sex": "F", "age": "Y25-49", "n_child": "TOTAL", "wstatus": code},
            ("agechild", {age: count[column] for age, count in YOUNGEST.items()}),
        )
    return facts


def household_facts():
    """``lfst_hhindws``: 24 facts. This package is in Chronicle before the others."""

    facts = []
    for sex in ("male", "female"):
        for column, (name, measure, code) in enumerate(
            (("residents", "people", "POP"), ("employed", "people_in_work", "EMP"))
        ):
            facts += _survey(
                "lfst_hhindws",
                f"{sex}.{name}.by_household_composition",
                measure,
                code,
                {"sex": CODES[sex], "age": "Y25-49", "wstatus": code},
                ("phhcomp", {home: row[column] for home, row in HOMES[sex].items()}),
            )
    return facts


def income_facts():
    """The four packages on what self-employed people earn: 32 facts."""

    euros = {"unit": "eur", "method": "mean"}
    inasti, facts = "inasti_self_employed", []
    people = (inasti, "people", "inasti.statistics_service.assujettis")
    for activity, classes in CLASSES.items():
        record_set = f"inasti.self_employed_income_classes.cy2022.{activity}_activity"
        shared = {"inasti.activity": activity, "inasti.income_status": "known"}
        facts += [
            _one(
                people,
                2022,
                f"{record_set}.income_known",
                {
                    **shared,
                    "inasti.income_class": income,
                    **{f"inasti.{edge}": name for edge, name in EDGES[income].items()},
                },
                figure,
            )
            for income, figure in classes.items()
        ]
        unknown = {**shared, "inasti.income_status": "unknown"}
        record_set += ".income_unknown"
        facts.append(_one(people, 2022, record_set, unknown, UNKNOWN[activity]))
    facts += [
        _one(
            (inasti, "income_threshold", "inasti.bijdragen_2022.beroepsinkomsten"),
            2022,
            "inasti.self_employed_contribution_schedule.cy2022.income_thresholds",
            {"inasti.schedule_item": item},
            figure,
            **euros,
        )
        for item, figure in {
            "side_activity_threshold": 1621.72,
            "main_activity_minimum": 14658.44,
            "intermediate_ceiling": 63297.86,
            "maximum_ceiling": 93281.02,
        }.items()
    ]
    facts.append(
        _one(
            (inasti, "revaluation_coefficient", "inasti.herwaarderingscoefficient"),
            2025,
            "inasti.income_revaluation_coefficient.cy2025.reference_year_2022",
            {"inasti.income_reference_year": 2022},
            1.09233053,
            unit="ratio",
            method="ratio",
        )
    )

    def study(name, measure, concept, cells, **kind):
        years = {"income_year": 2019, "index_year": 2021}
        return [
            _one(
                (
                    "fps_social_security_self_employed",
                    measure,
                    f"fps_social_security.actuarial_study_2022.{concept}",
                ),
                2019,
                f"fps_social_security.actuarial_study_2022.cy2019.{name}",
                {
                    f"fps_social_security.{key}": member
                    for key, member in {**years, **own}.items()
                },
                figure,
                **kind,
            )
            for own, figure in cells
        ]

    facts += study(
        "class_edges",
        "income_class_edge",
        "categorie_de_revenus",
        [({"class_edge": f"edge_{edge}"}, edge) for edge in (1553, 14042, 60638)],
        **euros,
    )
    for activity, cells in {
        "main": {"from_14042_to_60638": 31106},
        "side": {"from_1553_to_14042": 5805, "from_14042_to_60638": 25155},
    }.items():
        shared = {"activity": activity, "sex": "men_and_women"}
        facts += study(
            f"{activity}_activity.mean_income_by_class",
            "mean_income",
            "revenu_moyen",
            [
                ({**shared, "income_class": income}, figure)
                for income, figure in cells.items()
            ],
            **euros,
        )
    mean = "mean_income", "revenu_moyen"
    counted = "people", "nombre_independants"
    for name, (measure, concept), income, (men, women), kind in (
        ("mean_income_by_sex", mean, "all", (31_051, 24_220), euros),
        ("people_below_14042_by_sex", counted, "below_14042", (141_919, 98_401), {}),
        ("people_by_sex", counted, "all", (469_605, 228_068), {}),
    ):
        shared = {"activity": "main", "income_class": income}
        facts += study(
            f"main_activity.{name}",
            measure,
            concept,
            [
                ({**shared, "sex": sex}, figure)
                for sex, figure in (("men", men), ("women", women))
            ],
            **kind,
        )
    return facts


def child_facts():
    """The nine additional observations in the split rule, in people."""
    shared = {"age": "Y25-49", "sex": "F", "agechild": "Y_LT6"}
    facts = _survey(
        "lfst_hhaceday",
        "female.residents.by_number_of_children",
        "people",
        "THS_PER",
        {**shared, "phhcomp": "A1_CH"},
        ("n_child", {1: 20_300, 2: 19_500, "GE3": 13_500}),
    )
    for name, measure, code, counts in (
        ("residents", "people", "POP", {1: 203_400, 2: 203_900, "GE3": 112_800}),
        (
            "employed",
            "people_in_work",
            "EMP",
            {1: 155_200, 2: 161_300, "GE3": 62_000},
        ),
    ):
        facts += _survey(
            "lfst_hhacwnc",
            f"female.{name}.by_number_of_children",
            measure,
            code,
            {**shared, "wstatus": code},
            ("n_child", counts),
        )
    return facts


def self_facts(*, split=False):
    """The 157 figures of the pooled rule, plus nine for the split."""
    facts = [*eurostat_facts(), *household_facts(), *income_facts()]
    if split:
        facts += child_facts()
    return facts


#: The weights worked out by hand from the published figures, to six places. By region:
#: Brussels, Flanders, Wallonia.
REGION_FACTORS = {
    "men": {"be1": 0.953961, "be2": 1.134384, "be3": 0.769656},
    "women": {"be1": 0.723782, "be2": 1.154012, "be3": 0.822429},
}
JOB_FACTORS = {"lone_mothers": 0.874071, "women_without_children": 1.046203}
SPLIT_JOB_FACTORS = {
    "lone_under_6": 0.792276,
    "lone_6_plus": 0.917887,
    "other_under_6_one_two": 0.992657,
    "other_under_6_three_plus": 0.672967,
    "other_6_plus": 1.037296,
    "women_without_children": 1.046203,
}
MAIN_WORK_FACTORS = {
    "lone_mothers": 0.702685,
    "women_without_children": 0.841065,
    "other_mothers": 1.162113,
}
SHARES = {
    "main__band_3": 0.767577,
    "main__band_4": 0.232423,
    "side__band_3": 0.819081,
    "side__band_4": 0.180919,
    "side__band_5": 0.856340,
    "side__band_6": 0.143660,
}


def reviewed_weight(name):
    """What a row of the step weighs, and its weight by hand, or None without one."""

    contract, _, ending = name.partition("__")
    if contract == "rsz_employees_by_residence_region_women_group_age":
        return "employed_workers", (JOB_FACTORS | SPLIT_JOB_FACTORS)[
            ending.split("__")[1]
        ]
    if contract == "eurostat_self_employed_main_work_by_region_group_age":
        region, group, _ = ending.split("__")
        if group in REGION_FACTORS:
            return "self_employed_people", REGION_FACTORS[group][region]
        weight = REGION_FACTORS["women"][region] * MAIN_WORK_FACTORS[group]
        return "self_employed_people", weight
    if contract == "inasti_self_employed_by_income_class" and ending in SHARES:
        return "people", SHARES[ending]
    return None
