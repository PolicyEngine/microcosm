"""A made-up feed in the shape of the self-employment step's eleven Chronicle packages.

The names, dimensions, units and areas are those of PolicyEngine/chronicle's packages
``eurostat/lfs*_2025``, ``inasti/*`` and
``fps_social_security/actuarial_study_self_employed_2019``. They are written by hand
here, so that the tests don't take them from the generator.

The figures behind the weights are the published ones, because the generator refuses any
other: 15 to 64 by region, women of 25 to 49 by household, the study's edges and means,
INASTI's thresholds and its coefficient. Every other figure is made up. The made-up ages
add up to the published totals, as the generator checks.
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
#: The three published kinds of household of women, and made-up others.
WOMEN = {"TOTAL": 1_901_500, "A1_CH": 152_800, "A_NCH": 741_500}
WOMEN_IN_WORK = {"TOTAL": 1_485_600, "A1_CH": 102_300, "A_NCH": 594_200}
WOMEN_SHARE = {"TOTAL": 10, "A1_CH": 8.2, "A_NCH": 8.2}
#: Made up: self-employed people and everybody from 65, and the step between two ages.
OLD = {"self_employed": 30_000, "residents": 1_000_000}
STEPS = {
    ("self_employed", "male"): 5_000,
    ("self_employed", "female"): 3_000,
    ("residents", "male"): 2_000,
    ("residents", "female"): 3_000,
}
#: Made up: INASTI's classes, and the people whose income it doesn't know.
CLASSES = {
    "main": {
        "zero_or_less": 40_000,
        "positive_below_main_minimum": 170_000,
        "main_minimum_to_intermediate": 440_000,
        "intermediate_to_maximum": 30_000,
        "above_maximum": 20_000,
        "all": 700_000,
    },
    "side": {
        "zero_or_less": 70_000,
        "positive_below_side_threshold": 60_000,
        "side_threshold_to_main_minimum": 70_000,
        "main_minimum_to_intermediate": 20_000,
        "intermediate_to_maximum": 3_000,
        "above_maximum": 2_000,
        "all": 225_000,
    },
}
UNKNOWN = {"main": 90_000, "side": 100_000}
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
    """Ten made-up ages. The first nine add up to the published total of 15 to 64."""

    total = {"self_employed": WORKING, "residents": RESIDENTS}[what][sex]["BE"]
    middle, step = total // 900 * 100, STEPS[what, sex]
    first = [middle + (place - 4) * step for place in range(9)]
    first[-1] += total - sum(first)
    return dict(zip(AGES, [*first, OLD[what]], strict=True))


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
        ages = {sex: by_age(what, sex) for sex in ("male", "female")}
        ages["both_sexes"] = {
            age: ages["male"][age] + ages["female"][age] for age in AGES
        }
        for sex, figures in ages.items():
            facts += _survey(
                table,
                f"{sex}.{what}.by_age",
                measure,
                code,
                {"sex": CODES[sex], **more},
                ("age", {**figures, "Y_GE15": sum(figures.values())}),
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
        shares = {"TOTAL": 15, "A_CPL_CH": 17.5, "A_CH": 18.5, "A_NCH": 13.5}
        if sex == "female":
            shares = {**WOMEN_SHARE, "A_CPL_CH": 11.5, "A_CH": 12.5}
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
    for name, measure, code, size in (
        ("residents", "people", "POP", 5_000),
        ("employed", "people_in_work", "EMP", 4_000),
    ):
        youngest = ("TOTAL", "Y_LT6", "Y6-11", "Y_GE12", "NAP")
        facts += _survey(
            "lfst_hhacwnc",
            f"female.{name}.by_age_of_youngest_child",
            measure,
            code,
            {"sex": "F", "age": "Y25-49", "n_child": "TOTAL", "wstatus": code},
            ("agechild", {age: size * (5 - n) for n, age in enumerate(youngest)}),
        )
    return facts


def household_facts():
    """``lfst_hhindws``: 24 facts. This package is in Chronicle before the others."""

    facts = []
    for sex in ("male", "female"):
        for name, measure, code, published, size in (
            ("residents", "people", "POP", WOMEN, 9_000),
            ("employed", "people_in_work", "EMP", WOMEN_IN_WORK, 7_000),
        ):
            homes = ("TOTAL", "A1_CH", "A_CPL_CH", "A_OTH_CH", "A_CH", "A_NCH")
            figures = {home: size * (n + 1) for n, home in enumerate(homes)}
            if sex == "female":
                figures |= published
            facts += _survey(
                "lfst_hhindws",
                f"{sex}.{name}.by_household_composition",
                measure,
                code,
                {"sex": CODES[sex], "age": "Y25-49", "wstatus": code},
                ("phhcomp", figures),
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
    for name, measure, concept, income, (men, women), kind in (
        ("mean_income_by_sex", "mean_income", "revenu_moyen", "all", (30, 25), euros),
        (
            "people_below_14042_by_sex",
            "people",
            "nombre_independants",
            "below_14042",
            (140, 100),
            {},
        ),
        ("people_by_sex", "people", "nombre_independants", "all", (470, 230), {}),
    ):
        shared = {"activity": "main", "income_class": income}
        facts += study(
            f"main_activity.{name}",
            measure,
            concept,
            [
                ({**shared, "sex": sex}, 1_000 * figure)
                for sex, figure in (("men", men), ("women", women))
            ],
            **kind,
        )
    return facts


def self_facts():
    """Every fact of the eleven packages: 157."""

    return [*eurostat_facts(), *household_facts(), *income_facts()]


#: The weights worked out by hand from the published figures, to six places. By region:
#: Brussels, Flanders, Wallonia.
REGION_FACTORS = {
    "men": {"be1": 0.953961, "be2": 1.134384, "be3": 0.769656},
    "women": {"be1": 0.723782, "be2": 1.154012, "be3": 0.822429},
}
JOB_FACTORS = {"lone_mothers": 0.874071, "women_without_children": 1.046203}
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
        return "employed_workers", JOB_FACTORS[ending.split("__")[1]]
    if contract == "eurostat_self_employed_main_work_by_region_group_age":
        region, group, _ = ending.split("__")
        if group in REGION_FACTORS:
            return "self_employed_people", REGION_FACTORS[group][region]
        weight = REGION_FACTORS["women"][region] * MAIN_WORK_FACTORS[group]
        return "self_employed_people", weight
    if contract == "inasti_self_employed_by_income_class" and ending in SHARES:
        return "people", SHARES[ending]
    return None
