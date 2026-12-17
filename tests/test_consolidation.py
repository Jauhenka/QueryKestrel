import unittest


class RenderingTests(unittest.TestCase):
    def test_scalar_without_units_only_when_explicit(self):
        from querykestrel.representation import derive_contract, represent

        a = represent("4.75 kg", derive_contract("Return only the number, without units."))
        self.assertEqual(a["semantic_value"], "4.75")
        self.assertEqual(a["source_unit"], "kg")
        self.assertEqual(a["rendered_answer"], "4.75")

    def test_explicit_requested_units_preserved(self):
        from querykestrel.representation import derive_contract, represent

        a = represent("4.75 kg", derive_contract("Give the quantity including units."))
        self.assertEqual(a["rendered_answer"], "4.75 kg")

    def test_ambiguous_scope_preserved(self):
        from querykestrel.representation import derive_contract, represent

        self.assertEqual(
            represent("Paris, France", derive_contract("Which city?"))["rendered_answer"],
            "Paris, France",
        )

    def test_explicit_scale_conversion(self):
        from querykestrel.representation import derive_contract, represent

        self.assertEqual(
            represent("2.5 million", derive_contract("Give only the number in thousands."))[
                "rendered_answer"
            ],
            "2500",
        )

    def test_explicit_decimal_precision(self):
        from querykestrel.representation import derive_contract, represent

        self.assertEqual(
            represent("2.345", derive_contract("Return only the number rounded to two decimal places."))[
                "rendered_answer"
            ],
            "2.35",
        )

    def test_ordered_list_unchanged(self):
        from querykestrel.representation import derive_contract, represent

        self.assertEqual(
            represent("B, A", derive_contract("List the two items in order."))["rendered_answer"], "B, A"
        )

    def test_no_destructive_explanation_rewrite(self):
        from querykestrel.representation import derive_contract, represent

        self.assertEqual(
            represent(
                "4 kg because the crate is heavy.",
                derive_contract("Explain your reasoning and include units."),
            )["rendered_answer"],
            "4 kg because the crate is heavy.",
        )

    def test_semantic_equivalence_numeric_format(self):
        from querykestrel.selection import equivalent

        self.assertTrue(equivalent("1,000", "1000"))
        self.assertFalse(equivalent("Paris", "Paris, France"))

    def test_candidate_evidence_must_be_known_and_successful(self):
        from querykestrel.selection import eligible_support

        self.assertFalse(eligible_support(["E2"], [{"id": "E1", "ok": True}]))
        self.assertFalse(eligible_support(["E1"], [{"id": "E1", "ok": False}]))
        self.assertTrue(eligible_support(["E1"], [{"id": "E1", "ok": True}]))

    def test_verifier_truncation_alone_does_not_trigger_second_pass(self):
        from querykestrel.selection import second_pass_reason

        r = {
            "final_answer": "42",
            "error": None,
            "verification_diagnostics": {"category": "TRUNCATED_RESPONSE"},
            "termination_reason": "verification_unavailable",
        }
        self.assertIsNone(second_pass_reason(r))

    def test_missing_candidate_triggers_second_pass(self):
        from querykestrel.selection import second_pass_reason

        self.assertEqual(
            second_pass_reason({"final_answer": "", "error": "empty_answer"}), "no_complete_candidate"
        )

    def test_disagreement_does_not_automatically_prefer_latest(self):
        from querykestrel.selection import conservative_choice

        a = {"answer": "Oak", "status": "unverified"}
        b = {"answer": "Pine", "status": "unverified"}
        self.assertEqual(conservative_choice(a, b), "uncertain")

    def test_registry_groups_format_variants_but_keeps_both(self):
        from querykestrel.adaptive import CandidateRegistry

        r = CandidateRegistry("Return only the number.")
        r.add("1,000", ["E1"])
        r.add("1000", ["E2"])
        self.assertEqual(len(r.items), 2)
        self.assertEqual(r.items[0]["semantic_group"], r.items[1]["semantic_group"])

    def test_registry_preserves_prior_candidate_without_evidence_of_improvement(self):
        from querykestrel.adaptive import CandidateRegistry

        r = CandidateRegistry("Which tree?")
        r.add("Oak", ["E1"])
        r.add("Pine", ["E2"])
        self.assertEqual(r.select()["answer"], "Oak")

    def test_does_not_strip_incompatible_units(self):
        from querykestrel.representation import derive_contract, represent

        self.assertEqual(
            represent("4 m", derive_contract("Give only the number in km."))["rendered_answer"], "4 m"
        )

    def test_no_implicit_unit_conversion(self):
        from querykestrel.representation import derive_contract, represent

        self.assertEqual(
            represent("4.75 kg", derive_contract("How much is it?"))["rendered_answer"], "4.75 kg"
        )

    def test_simple_fast_path_is_narrow_and_requires_no_attachment(self):
        from querykestrel.selection import simple_fast_path

        self.assertTrue(simple_fast_path("What is 7 + 8?", ""))
        self.assertFalse(
            simple_fast_path("What is 7 + 8 according to the attached chart?", "sheet.xlsx")
        )
        self.assertFalse(simple_fast_path("What is the population of Paris?", ""))

    def test_explicit_comma_delimiter_preserves_order(self):
        from querykestrel.representation import derive_contract, represent

        x = represent(
            "red; blue",
            derive_contract("Return a comma-separated list with no whitespace, in the specified order."),
        )
        self.assertEqual(x["rendered_answer"], "red,blue")
        self.assertEqual(x["semantic_value"], ["red", "blue"])

    def test_boolean_and_date_types_are_preserved(self):
        from querykestrel.representation import derive_contract, represent

        self.assertEqual(
            represent("true", derive_contract("Return a boolean."))["answer_type"], "boolean"
        )
        self.assertEqual(
            represent("2025-03-04", derive_contract("Return the date."))["answer_type"], "date"
        )

    def test_requested_json_is_not_unwrapped(self):
        from querykestrel.representation import derive_contract, represent

        self.assertEqual(
            represent('{"x":2}', derive_contract("Return a JSON object."))["answer_type"], "structured"
        )
