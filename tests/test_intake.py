import unittest

from app.agents.intake import _extract_by_regex, _validate_patient


"""tôi 52 tuổi, thai 2 lần. 
BMI 40, chỉ số glucose 100, huyết áp 100."""

class IntakeTests(unittest.TestCase):
    def test_extracts_required_fields_from_accented_vietnamese(self):
        question = (
            "Tôi 52 tuổi, mang thai 4 lần, glucose 168, "
            "huyết áp 82, BMI 33.4."
        )
        patient, extracted = _extract_by_regex(question, {})

        self.assertEqual(
            patient,
            {
                "Age": 52,
                "Pregnancies": 4,
                "Glucose": 168,
                "BloodPressure": 82,
                "BMI": 33.4,
            },
        )
        self.assertEqual(extracted, patient)
        self.assertEqual(_validate_patient(patient), [])
