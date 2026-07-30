from registry_resolve.normalise.names import (
    basic_clean,
    build_name_features,
    extract_legal_form,
    fold_diacritics,
    repair_mojibake,
    split_trading_as,
)


class TestFoldDiacritics:
    def test_fada_folding(self):
        assert fold_diacritics("Cáirdeas") == "Cairdeas"

    def test_multiple_accents(self):
        assert fold_diacritics("Léargas Óige") == "Leargas Oige"

    def test_no_accents_unchanged(self):
        assert fold_diacritics("Example Ltd") == "Example Ltd"

    def test_none_passthrough(self):
        assert fold_diacritics(None) is None


class TestRepairMojibake:
    def test_replacement_char_dropped(self):
        assert "�" not in repair_mojibake("Sum of Awarded Value (�)")

    def test_common_double_encoding_fixed(self):
        assert repair_mojibake("CafÃ© Ltd") == "Café Ltd"

    def test_clean_text_unchanged(self):
        assert repair_mojibake("Example Services Limited") == "Example Services Limited"


class TestBasicClean:
    def test_uppercases(self):
        assert basic_clean("Example Services Limited") == "EXAMPLE SERVICES LIMITED"

    def test_strips_punctuation(self):
        assert basic_clean("O'Brien & Sons, Ltd.") == "O BRIEN SONS LTD"

    def test_collapses_whitespace(self):
        assert basic_clean("Example   Services\tLimited") == "EXAMPLE SERVICES LIMITED"

    def test_empty_and_none(self):
        assert basic_clean("") == ""
        assert basic_clean(None) == ""


class TestExtractLegalForm:
    def test_limited_to_ltd(self):
        core, form = extract_legal_form("EXAMPLE SERVICES LIMITED")
        assert core == "EXAMPLE SERVICES"
        assert form == "LTD"

    def test_clg_full_phrase(self):
        core, form = extract_legal_form("TEST CHARITY COMPANY LIMITED BY GUARANTEE")
        assert core == "TEST CHARITY"
        assert form == "CLG"

    def test_clg_abbreviation(self):
        core, form = extract_legal_form("TEST CHARITY CLG")
        assert core == "TEST CHARITY"
        assert form == "CLG"

    def test_dac(self):
        core, form = extract_legal_form("EXAMPLE BANK DESIGNATED ACTIVITY COMPANY")
        assert core == "EXAMPLE BANK"
        assert form == "DAC"

    def test_teoranta_irish_ltd(self):
        core, form = extract_legal_form("SAMPLA TEORANTA")
        assert core == "SAMPLA"
        assert form == "TEO"

    def test_unlimited_company(self):
        core, form = extract_legal_form("EXAMPLE HOLDINGS UNLIMITED COMPANY")
        assert core == "EXAMPLE HOLDINGS"
        assert form == "UC"

    def test_icav(self):
        core, form = extract_legal_form("EXAMPLE FUND ICAV")
        assert core == "EXAMPLE FUND"
        assert form == "ICAV"

    def test_cooperative_society_after_basic_clean(self):
        cleaned = basic_clean("Example Co-operative Society")
        core, form = extract_legal_form(cleaned)
        assert core == "EXAMPLE"
        assert form == "COOP"

    def test_no_legal_form_present(self):
        core, form = extract_legal_form("EXAMPLE CHARITABLE TRUST")
        assert core == "EXAMPLE CHARITABLE TRUST"
        assert form == ""

    def test_empty_string(self):
        assert extract_legal_form("") == ("", "")


class TestSplitTradingAs:
    def test_trading_as_split(self):
        legal, trading = split_trading_as(" emagine Expertise Ltd trading as emagine")
        assert legal == "emagine Expertise Ltd"
        assert trading == "emagine"

    def test_t_a_abbreviation_split(self):
        legal, trading = split_trading_as("Example Services Ltd t/a Example")
        assert legal == "Example Services Ltd"
        assert trading == "Example"

    def test_no_trading_as_marker(self):
        legal, trading = split_trading_as(" SAR Group")
        assert legal == "SAR Group"
        assert trading is None

    def test_case_insensitive_marker(self):
        legal, trading = split_trading_as("Example Ltd Trading As Foo")
        assert legal == "Example Ltd"
        assert trading == "Foo"

    def test_empty_string(self):
        assert split_trading_as("") == ("", None)


class TestBuildNameFeatures:
    def test_full_pipeline_on_fada_and_legal_form(self):
        feats = build_name_features("Cáirdeas Teoranta")
        assert feats["name_raw"] == "Cáirdeas Teoranta"
        assert feats["name_ascii"] == "Cairdeas Teoranta"
        assert feats["name_norm"] == "CAIRDEAS TEORANTA"
        assert feats["name_core"] == "CAIRDEAS"
        assert feats["legal_form"] == "TEO"

    def test_no_legal_form(self):
        feats = build_name_features("Independent Trust")
        assert feats["legal_form"] == ""
        assert feats["name_core"] == "INDEPENDENT TRUST"

    def test_empty_input(self):
        feats = build_name_features("")
        assert feats["name_raw"] == ""
        assert feats["name_norm"] == ""
        assert feats["legal_form"] == ""
