"""Apriori frequent-itemset mining for the SuperCenter transaction data."""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from time import perf_counter


Itemset = tuple[int, ...]


def load_transactions(
    csv_path: str | Path,
    sample_size: int | None = 3000,
    random_seed: int = 42,
) -> list[Itemset]:
    """Read each CSV row as one transaction and optionally take a fixed sample."""
    transactions: list[Itemset] = []

    with Path(csv_path).open(newline="", encoding="utf-8-sig") as csv_file:
        for row in csv.reader(csv_file):
            basket = tuple(sorted({int(value) for value in row if value.strip()}))
            if basket:
                transactions.append(basket)

    if sample_size is not None and sample_size < len(transactions):
        picker = random.Random(random_seed)
        transactions = picker.sample(transactions, sample_size)

    return transactions


def _all_subsets_frequent(candidate: Itemset, previous_level: set[Itemset]) -> bool:
    """Apply the Apriori rule: every immediate subset must be frequent."""
    return all(
        candidate[:index] + candidate[index + 1 :] in previous_level
        for index in range(len(candidate))
    )


def apriori(
    transactions: list[Itemset], minimum_support: int
) -> dict[Itemset, int]:
    """Return every itemset whose absolute support reaches minimum_support.

    Transaction-ID sets are kept for frequent itemsets.  Intersecting two parent
    sets gives the support of their joined candidate without rescanning the CSV.
    """
    if minimum_support < 1:
        raise ValueError("minimum_support must be at least 1")

    item_locations: dict[int, set[int]] = defaultdict(set)
    for transaction_id, basket in enumerate(transactions):
        for item in basket:
            item_locations[item].add(transaction_id)

    current_level: dict[Itemset, set[int]] = {
        (item,): locations
        for item, locations in item_locations.items()
        if len(locations) >= minimum_support
    }
    frequent_supports = {
        itemset: len(locations) for itemset, locations in current_level.items()
    }

    # Counting pairs from baskets avoids making every possible pair from thousands
    # of frequent single items.
    eligible_items = {itemset[0] for itemset in current_level}
    pair_counts: Counter[Itemset] = Counter()
    for basket in transactions:
        kept_items = (item for item in basket if item in eligible_items)
        pair_counts.update(combinations(kept_items, 2))

    current_level = {
        pair: item_locations[pair[0]] & item_locations[pair[1]]
        for pair, count in pair_counts.items()
        if count >= minimum_support
    }
    frequent_supports.update(
        {itemset: len(locations) for itemset, locations in current_level.items()}
    )

    while current_level:
        previous_itemsets = set(current_level)
        prefix_groups: dict[Itemset, list[Itemset]] = defaultdict(list)
        for itemset in current_level:
            prefix_groups[itemset[:-1]].append(itemset)

        next_level: dict[Itemset, set[int]] = {}
        for group in prefix_groups.values():
            group.sort()
            for left_parent, right_parent in combinations(group, 2):
                candidate = left_parent + (right_parent[-1],)

                if not _all_subsets_frequent(candidate, previous_itemsets):
                    continue

                matching_transactions = (
                    current_level[left_parent] & current_level[right_parent]
                )
                if len(matching_transactions) >= minimum_support:
                    next_level[candidate] = matching_transactions

        frequent_supports.update(
            {itemset: len(locations) for itemset, locations in next_level.items()}
        )
        current_level = next_level

    return frequent_supports


def run_support_range(
    transactions: list[Itemset], start: int = 3, end: int = 10
) -> tuple[dict[int, dict[Itemset, int]], list[dict[str, float | int]]]:
    """Run Apriori for an inclusive range of absolute support values."""
    all_results: dict[int, dict[Itemset, int]] = {}
    summary_rows: list[dict[str, float | int]] = []

    for support in range(start, end + 1):
        started = perf_counter()
        result = apriori(transactions, support)
        elapsed = perf_counter() - started
        all_results[support] = result

        size_counts = Counter(len(itemset) for itemset in result)
        row: dict[str, float | int] = {
            "minimum_support": support,
            "total_itemsets": len(result),
            "largest_size": max(size_counts, default=0),
            "seconds": round(elapsed, 3),
        }
        for size in range(1, max(size_counts, default=0) + 1):
            row[f"size_{size}"] = size_counts[size]
        summary_rows.append(row)

    return all_results, summary_rows


def strongest_itemsets(
    result: dict[Itemset, int], limit: int = 10
) -> list[tuple[Itemset, int]]:
    """Select high-support examples, preferring larger sets when tied."""
    return sorted(
        result.items(), key=lambda pair: (-pair[1], -len(pair[0]), pair[0])
    )[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine frequent SuperCenter itemsets")
    parser.add_argument("csv_path", nargs="?", default="SuperCenterDataNew.csv")
    parser.add_argument("--sample-size", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    baskets = load_transactions(args.csv_path, args.sample_size, args.seed)
    results, summary = run_support_range(baskets)

    print(f"Transactions used: {len(baskets)}")
    print(f"Sampling seed: {args.seed}")
    print()
    for row in summary:
        support = int(row["minimum_support"])
        print(row)
        print("Examples:", strongest_itemsets(results[support], limit=5))


if __name__ == "__main__":
    main()
