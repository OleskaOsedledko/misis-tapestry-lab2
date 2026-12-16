"""Проверки модели и согласованности таблиц. Запуск python3 -B -m unittest -v."""
import csv
import math
import unittest
from collections import deque
from statistics import mean, stdev

import simulate as s


def bfs(links, failed, start, target, c):
    """Независимый эталон. Явно перебирает отправки, включая повторы."""
    q = deque([(start, None, 0)])
    seen = {start}
    answer = None
    packets = 0
    while q:
        u, parent, hops = q.popleft()
        if u == target:
            answer = hops
        if hops == c["ttl"]:
            continue
        for v in links[u]:
            if v == parent:
                continue
            if v in failed:
                packets += 1
            elif u in links[v]:
                packets += 1
                if v not in seen:
                    seen.add(v)
                    q.append((v, u, hops + 1))
    if answer is None:
        return False, 0, 0, packets
    ms = 2 * answer * c["edge_ms"]
    return ms <= c["timeout_ms"], answer, ms, packets + answer


def read(name):
    with (s.HERE / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.c = s.config()

    def test_variant_and_graph(self):
        c = self.c
        self.assertEqual((c["variant"], c["nodes"], c["failure_percent"], c["requests"]),
                         (54, 1050, 8, 17950))
        ids, graph = s.topology(c)
        self.assertEqual(len(set(ids)), 1050)
        self.assertEqual(sum(map(len, graph)) // 2, 4200)
        for u, near in enumerate(graph):
            self.assertNotIn(u, near)
            self.assertEqual(len(near), len(set(near)))
            self.assertTrue(all(u in graph[v] for v in near))

    def test_dynamics_and_requests(self):
        c = self.c
        for scenario in s.SCENARIOS:
            total = 0
            previous = set()
            for epoch, failed in enumerate(s.failures(c, scenario)):
                shock = ((scenario == 'churn' and epoch >= 10)
                         or (scenario == 'mass' and 30 <= epoch < 42))
                self.assertEqual(len(failed), 84 if shock else 0)
                if scenario == 'churn' and epoch > 10:
                    self.assertEqual(len(previous - failed), 21)
                    self.assertEqual(len(failed - previous), 21)
                previous = failed
                active = sorted(set(range(1050)) - failed)
                for u, v in s.workload(c, epoch, active):
                    self.assertNotIn(u, failed)
                    self.assertNotEqual(u, v)
                    self.assertTrue(0 <= v < 1050)
                    total += 1
            self.assertEqual(total, 17950)

    def test_suffix_and_nearest(self):
        self.assertEqual(s.slot(0x125A, 0x7C5A), 2 * 16 + 12)
        self.assertEqual(s.slot(0x0000, 0x1000), 3 * 16 + 1)
        ids = [0x0000, 0x0001, 0x0011, 0x0111, 0x1111]
        graph = [(1,), (0, 2), (1, 3), (2, 4), (3,)]
        dist = s.distances(graph)
        candidates = s.candidates(ids, dist)
        tables = [{k: vs[0] for k, vs in row.items()} for row in candidates]
        self.assertEqual(s.tapestry(0, 4, ids, tables, dist, set(), self.c),
                         (True, 4, 40, 8))
        self.assertFalse(s.tapestry(0, 4, ids, tables, dist, {2}, self.c)[0])
        self.assertFalse(s.tapestry(0, 4, ids, tables, dist, set(),
                                    dict(self.c, timeout_ms=39))[0])
        # Исчезновение промежуточного узла, перестроение и выбор следующего.
        active = [0, 1, 3, 4]
        s.refresh(dict(self.c, refresh_s=10), 0, active, {2}, graph,
                  candidates, tables, graph.copy())
        self.assertEqual(s.tapestry(0, 4, ids, tables, dist, {2}, self.c),
                         (True, 3, 40, 6))

    def test_flood_matches_bfs(self):
        links = [(1, 2), (0, 2, 3), (0, 1, 3), (1, 2, 4), (3, 5), (4,)]
        for failed in (set(), {0}, {1, 2}, {3, 4}):
            active = sorted(set(range(len(links))) - failed)
            for ttl in range(1, 6):
                c = dict(self.c, ttl=ttl)
                for graph in (links, [*links[:2], (1, 3), *links[3:]]):
                    flood = s.Flood(graph, failed, active, ttl)
                    for u in active:
                        for v in range(len(links)):
                            if u != v:
                                self.assertEqual(flood.lookup(u, v, c), bfs(graph, failed, u, v, c))

    def test_recovery_requires_confirmation(self):
        rows = [dict(start_s=i * 10, successes=x, requests=100, success_pct=x)
                for i, x in enumerate([100, 100, 100, 100, 100, 100, 91, 98, 97, 99, 99])]
        self.assertEqual(s.recovery(rows, 60, self.c), (100, 98, 40))
        self.assertEqual(s.recovery(rows[:-1], 60, self.c), (100, 98, None))
        self.assertEqual(s.recovery(rows, None, self.c), (None, None, None))

    def test_saved_tables(self):
        summary, timeline, hist = [read(name) for name in ('summary.csv', 'timeline.csv', 'hops.csv')]
        self.assertEqual(len(summary), 6)
        self.assertEqual(len(timeline), 360)
        for r in summary:
            def match(x):
                return all(x[k] == r[k] for k in ('scenario', 'algorithm'))
            rows = list(filter(match, timeline))
            values = [int(x['hops']) for x in filter(match, hist) for _ in range(int(x['count']))]
            self.assertEqual(len(values), int(r['successes']))
            self.assertAlmostEqual(mean(values), float(r['hops_mean']))
            self.assertAlmostEqual(stdev(values), float(r['hops_sd']))
            self.assertEqual(len(rows), 60)
            for k in ('requests', 'successes', 'control_messages', 'active_node_s', 'all_lookup_messages'):
                self.assertEqual(sum(int(x[k]) for x in rows), int(r[k]))
            for k in ('hops_mean', 'latency_ms_mean', 'messages_mean', 'state_mean',
                      'maintenance_per_node_s'):
                w = 'active_node_s' if k in ('state_mean', 'maintenance_per_node_s') else 'successes'
                weighted = sum(float(x[k]) * int(x[w]) for x in rows) / int(r[w])
                self.assertTrue(math.isclose(weighted, float(r[k]), abs_tol=1e-7))
            if r['algorithm'] == "Ping-pong":
                self.assertAlmostEqual(float(r['latency_ms_mean']), 10 * float(r['hops_mean']), places=6)
            else:
                self.assertAlmostEqual(float(r['messages_mean']), 2 * float(r['hops_mean']))
            if r["scenario"] == "stable":
                self.assertEqual(int(r["successes"]), 17950)
            if r["scenario"] == "mass":
                self.assertEqual(r["recovery_s"], "150" if r["algorithm"] == "Tapestry" else "130")
            else:
                self.assertEqual(r["recovery_s"], "")


if __name__ == "__main__":
    unittest.main()
