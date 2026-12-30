"""Exercise the H3 source generator before the graph reads its saved inputs."""

from tools import graph_us_post_transfer_fixture as fixture


def test_synthetic_pool_transfers_the_tail_and_matches_saved_sources() -> None:
    pool = fixture._synthetic_stacked_pool()
    person = pool.table("person")
    tail = person.loc[person["person_support_clone_index"].eq(2)]
    assert tail["short_term_capital_gains"].tolist() == [1.0]
    assert tail["long_term_capital_gains_before_response"].tolist() == [500.0]
    assert "tax_unit_role_input" not in person

    saved = fixture._reload_root_source(fixture._DEFAULT_OUTPUT / "sources")
    fixture._assert_root_round_trip(pool, saved)
