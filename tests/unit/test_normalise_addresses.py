from registry_resolve.normalise.addresses import (
    combine_cro_address,
    eircode_routing_key,
    extract_county,
    normalise_address,
    normalise_eircode,
)


class TestNormaliseAddress:
    def test_upper_and_punctuation(self):
        assert normalise_address("1 Example Rd., Dublin 4") == "1 EXAMPLE RD DUBLIN 4"


class TestExtractCounty:
    def test_county_at_end_with_co_prefix(self):
        assert extract_county("1 Test Road, Dublin, Co. Dublin") == "DUBLIN"

    def test_county_bare_form(self):
        assert extract_county("Main Street, Ennis, Clare") == "CLARE"

    def test_no_county_present(self):
        assert extract_county("Main Street, Somewhere") is None

    def test_none_input(self):
        assert extract_county(None) is None
        assert extract_county("") is None

    def test_last_mention_wins_when_multiple(self):
        # "Cork" the city name shouldn't shadow the real trailing county token
        assert extract_county("Cork Street, Dublin, Co. Dublin") == "DUBLIN"


class TestEircode:
    def test_normalise_strips_internal_space_and_uppercases(self):
        assert normalise_eircode("d01 ab12") == "D01AB12"

    def test_normalise_none_and_empty(self):
        assert normalise_eircode(None) is None
        assert normalise_eircode("") is None

    def test_routing_key(self):
        assert eircode_routing_key("D01AB12") == "D01"

    def test_routing_key_too_short(self):
        assert eircode_routing_key("D0") is None

    def test_routing_key_none(self):
        assert eircode_routing_key(None) is None


class TestCombineCroAddress:
    def test_joins_non_empty_parts(self):
        out = combine_cro_address("1 Example Street", "Example Town", "Co. Example", "")
        assert out == "1 Example Street, Example Town, Co. Example"

    def test_all_empty(self):
        assert combine_cro_address("", None, "", None) == ""

    def test_only_first_line(self):
        assert combine_cro_address("1 Example Street") == "1 Example Street"
