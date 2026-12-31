import unittest
import pandas as pd
from main import evaluate_models


class FraudTests(unittest.TestCase):
    def test_synthetic_workflow(self):
        data = pd.DataFrame({
            "Amount": list(range(40)),
            "V1": [i % 5 for i in range(40)],
            "Class": [0] * 30 + [1] * 10,
        })
        results = evaluate_models(data)
        self.assertEqual(set(results), {"Decision Tree", "Linear SVM"})
        for matrix, report in results.values():
            self.assertEqual(matrix.shape, (2, 2))
            self.assertEqual(matrix.sum(), 12)
            self.assertEqual(matrix[1].sum(), 3)
            self.assertIn("f1-score", report)


if __name__ == "__main__":
    unittest.main()
