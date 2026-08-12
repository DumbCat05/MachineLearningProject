import unittest

from apriori_project import apriori


class AprioriTests(unittest.TestCase):
    def setUp(self) -> None:
        self.baskets = [
            (1, 2, 3),
            (1, 2),
            (1, 3),
            (2, 3),
            (1, 2, 3),
        ]

    def test_finds_every_size_on_small_example(self) -> None:
        expected = {
            (1,): 4,
            (2,): 4,
            (3,): 4,
            (1, 2): 3,
            (1, 3): 3,
            (2, 3): 3,
            (1, 2, 3): 2,
        }
        self.assertEqual(apriori(self.baskets, 2), expected)

    def test_higher_support_removes_less_frequent_sets(self) -> None:
        support_three = apriori(self.baskets, 3)
        support_four = apriori(self.baskets, 4)
        self.assertTrue(set(support_four).issubset(support_three))
        self.assertEqual(set(support_four), {(1,), (2,), (3,)})

    def test_rejects_nonpositive_support(self) -> None:
        with self.assertRaises(ValueError):
            apriori(self.baskets, 0)


if __name__ == "__main__":
    unittest.main()
