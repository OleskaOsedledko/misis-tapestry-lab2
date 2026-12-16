"""ЛР2. Поиск по идентификатору узла. Используется стандартная библиотека Python 3.11+."""
from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter, deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCENARIOS = ("stable", "churn", "mass")
ALGORITHMS = ("Tapestry", "Ping-pong")


def config():
    c = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    assert c["duration_s"] % c["interval_s"] == c["refresh_s"] % c["interval_s"] == 0
    assert 0 < c["nodes"] <= 16 ** c["hex_digits"]
    assert c["nodes"] * c["failure_percent"] % 100 == 0
    return c


def topology(c):
    rng = random.Random(c["seed"])
    n = c["nodes"]
    ids = rng.sample(range(16 ** c["hex_digits"]), n)
    graph = [set() for _ in range(n)]
    def connect(u, v):
        graph[u].add(v)
        graph[v].add(u)
    for u in range(n):
        for d in range(1, c["ring_radius"] + 1):
            connect(u, (u + d) % n)
    for u in range(n):
        for _ in range(c["extra_edges_per_node"]):
            v = rng.randrange(n)
            while v == u or v in graph[u]:
                v = rng.randrange(n)
            connect(u, v)
    return ids, [tuple(sorted(neighbors)) for neighbors in graph]


def distances(graph):
    """Физические расстояния по рёбрам, включая транзит через маршрутизаторы."""
    out = []
    for u in range(len(graph)):
        dist = [-1] * len(graph)
        dist[u] = 0
        q = deque([u])
        while q:
            v = q.popleft()
            for w in graph[v]:
                if dist[w] == -1:
                    dist[w] = dist[v] + 1
                    q.append(w)
        assert min(dist) == 0
        out.append(dist)
    return out


def slot(a, b):
    """Первая отличающаяся справа цифра идентификаторов и её значение у b."""
    diff = a ^ b
    level = ((diff & -diff).bit_length() - 1) // 4
    return (level << 4) + ((b >> (4 * level)) & 15)


def candidates(ids, dist):
    """Справочник симулятора, не состояние маршрутизатора."""
    out = []
    for u, a in enumerate(ids):
        cells = {}
        # При равенстве расстояний меньший номер узла получает приоритет.
        for v in sorted(range(len(ids)), key=dist[u].__getitem__):
            if v != u:
                cells.setdefault(slot(a, ids[v]), []).append(v)
        out.append(cells)
    return out


def failures(c, scenario):
    """Выгружаем неизменяемые снимки на границах интервалов."""
    rng = random.Random(c["seed"] + 1)
    n = c["nodes"]
    size = n * c["failure_percent"] // 100
    nodes = set(range(n))
    failed = set()
    for t in range(0, c["duration_s"], c["interval_s"]):
        if scenario == "mass":
            if t == c["mass_start_s"]:
                failed = set(rng.sample(range(n), size))
            if t == c["mass_end_s"]:
                failed.clear()
        if scenario == "churn" and t >= c["churn_start_s"]:
            if not failed:
                failed = set(rng.sample(range(n), size))
            else:
                k = c["churn_rotate"]
                join = set(rng.sample(sorted(failed), k))
                leave = set(rng.sample(sorted(nodes - failed), k))
                failed = (failed - join) | leave
        yield frozenset(failed)


def workload(c, epoch, active):
    """Одинаковый список пар для обоих методов. Выбор без запросов к самому себе."""
    rng = random.Random(c["seed"] + 1000 + epoch)
    n = c["nodes"]
    batches = c["duration_s"] // c["interval_s"]
    count = (epoch + 1) * c["requests"] // batches - epoch * c["requests"] // batches
    for _ in range(count):
        u = rng.choice(active)
        v = rng.randrange(n - 1)
        yield u, v + (v >= u)


def refresh(c, epoch, active, failed, graph, options, tables, links):
    """Обновление таблиц частями. Вне своего слота вернувшийся узел использует кеш."""
    tape_control = ping_control = 0
    groups = c["refresh_s"] // c["interval_s"]
    for u in active:
        if u % groups != epoch % groups:
            continue
        peers = tuple(v for v in graph[u] if v not in failed)
        links[u] = peers
        ping_control += len(graph[u]) + len(peers)
        table = {}
        for key, ordered in options[u].items():
            for v in ordered:
                tape_control += 1
                if v not in failed:
                    table[key] = v
                    tape_control += 1
                    break
        tables[u] = table
    return tape_control, ping_control


def tapestry(u, v, ids, tables, dist, failed, c):
    hops = sends = delay = 0
    while u != v:
        w = tables[u].get(slot(ids[u], ids[v]))
        if w is None:
            return False, hops, 0, sends
        sends += 1
        if w in failed:
            return False, hops, 0, sends
        delay += c["edge_ms"] * dist[u][w]
        hops += 1
        u = w
    return 2 * delay <= c["timeout_ms"], hops, 2 * delay, sends + hops


class Flood:
    """Широковещательная рассылка с подавлением повторов.

    reach[h][u] — множество узлов в радиусе h переходов по текущим спискам
    соседей. Битовые маски дают тот же результат, что BFS для каждого запроса.
    """
    def __init__(self, links, failed, active, ttl):
        n = len(links)
        self.ttl = ttl
        self.links = links
        self.masks = {}
        self.costs = {}
        # Первый приём исключает пересылку обратно родителю, если он ещё в списке.
        # При асимметрии кешей обе стороны являются активными, но одна могла
        # пропустить возврат другой. Для точного расхода оставляем взаимные связи.
        self.adj = [tuple(v for v in links[u] if v not in failed and u in links[v])
                    if u not in failed else () for u in range(n)]
        self.fanout = [sum(v in failed or u in links[v] for v in links[u])
                       if u not in failed else 0 for u in range(n)]
        seen = [0] * n
        for u in active:
            bit = 1 << u
            seen[u] = bit
            k = self.fanout[u] - 1
            self.masks[k] = self.masks.get(k, 0) | bit
        self.reach = [seen]
        for _ in range(ttl):
            new = seen.copy()
            for u in active:
                bits = seen[u]
                for v in self.adj[u]:
                    bits |= seen[v]
                new[u] = bits
            self.reach.append(new)
            seen = new

    def lookup(self, u, v, c):
        # Каждый узел на расстоянии < TTL пересылает один раз всем, кроме
        # родителя. У источника родителя нет. После ответа волна не отменяется.
        if u not in self.costs:
            senders = self.reach[self.ttl - 1][u]
            self.costs[u] = 1 + sum(k * (mask & senders).bit_count()
                                    for k, mask in self.masks.items())
        requests = self.costs[u]
        bit = 1 << v
        for h in range(1, self.ttl + 1):
            if self.reach[h][u] & bit:
                ms = h * 2 * c["edge_ms"]
                return ms <= c["timeout_ms"], h, ms, requests + h
        return False, 0, 0, requests


class Sample:
    """Суммы и суммы квадратов для восстановления выборочного отклонения."""
    def __init__(self):
        self.n = self.total = self.squares = 0

    def add(self, x, weight=1):
        self.n += weight
        self.total += weight * x
        self.squares += weight * x * x

    def combine(self, other):
        self.n += other.n
        self.total += other.total
        self.squares += other.squares

    @property
    def mean(self):
        return self.total / self.n if self.n else None

    @property
    def sd(self):
        if self.n < 2:
            return None
        return math.sqrt(max(0, self.squares - self.total ** 2 / self.n) / (self.n - 1))


class Stats:
    names = ("hops", "latency_ms", "state", "messages", "maintenance")

    def __init__(self):
        self.requests = self.control = self.exposure = self.sends = 0
        self.hist = Counter()
        self.samples = {k: Sample() for k in self.names}

    def observe(self, record):
        success, hops, latency, sends = record
        self.requests += 1
        self.sends += sends
        if success:
            self.hist[hops] += 1
            self.samples["hops"].add(hops)
            self.samples["latency_ms"].add(latency)
            self.samples["messages"].add(sends)

    def state(self, tables, active, control, seconds):
        self.control = control
        self.exposure = len(active) * seconds
        for u in active:
            self.samples["state"].add(len(tables[u]))
        self.samples["maintenance"].add(control / self.exposure)

    def combine(self, other):
        for k in ("requests", "control", "exposure", "sends"):
            setattr(self, k, getattr(self, k) + getattr(other, k))
        self.hist.update(other.hist)
        for k, sample in self.samples.items():
            sample.combine(other.samples[k])

    def values(self):
        ok = self.samples["hops"].n
        out = dict(requests=self.requests, successes=ok, success_pct=100 * ok / self.requests)
        for k in self.names[:-1]:
            out[k + "_mean"] = self.samples[k].mean
            out[k + "_sd"] = self.samples[k].sd
        out.update(maintenance_per_node_s=self.control / self.exposure,
                   maintenance_sd=self.samples["maintenance"].sd,
                   control_messages=self.control, active_node_s=self.exposure,
                   all_lookup_messages=self.sends,
                   all_messages_per_success=self.sends / ok if ok else None)
        return out


def recovery(rows, shock, c):
    """Восстановление фиксируется по первому из двух окон, прошедших порог."""
    if shock is None:
        return None, None, None
    before = [r for r in rows if shock - c["baseline_s"] <= r["start_s"] < shock]
    base = 100 * sum(r["successes"] for r in before) / sum(r["requests"] for r in before)
    threshold = base - c["recovery_margin_pp"]
    for first, second in zip(rows, rows[1:]):
        if first["start_s"] >= shock and min(first["success_pct"], second["success_pct"]) >= threshold:
            return base, threshold, first["start_s"] + c["interval_s"] - shock
    return base, threshold, None


def run(c):
    ids, graph = topology(c)
    dist = distances(graph)
    options = candidates(ids, dist)
    summary, timeline, hist = [], [], []
    for scenario in SCENARIOS:
        tables = [{key: vs[0] for key, vs in by_digit.items()} for by_digit in options]
        links = graph.copy()
        totals = [Stats(), Stats()]
        for i, failed in enumerate(failures(c, scenario)):
            active = [u for u in range(len(ids)) if u not in failed]
            controls = refresh(c, i, active, failed, graph, options, tables, links)
            flood = Flood(links, failed, active, c["ttl"])
            stats = [Stats(), Stats()]
            for u, v in workload(c, i, active):
                stats[0].observe(tapestry(u, v, ids, tables, dist, failed, c))
                stats[1].observe(flood.lookup(u, v, c))
            for j, algorithm in enumerate(ALGORITHMS):
                stats[j].state((tables, links)[j], active, controls[j], c["interval_s"])
                totals[j].combine(stats[j])
                timeline.append(dict(scenario=scenario, algorithm=algorithm,
                                     start_s=i * c["interval_s"], active=len(active), **stats[j].values()))
        for alg, total in zip(ALGORITHMS, totals):
            key = dict(scenario=scenario, algorithm=alg)
            rows = [r for r in timeline if r["scenario"] == scenario and r["algorithm"] == alg]
            base, threshold, seconds = recovery(rows, c.get(scenario + "_start_s"), c)
            summary.append(dict(**key, **total.values(), recovery_s=seconds,
                                baseline_pct=base, threshold_pct=threshold))
            for hops, count in sorted(total.hist.items()):
                hist.append(dict(**key, hops=hops, count=count, pct=100 * count / total.hist.total()))
    return summary, timeline, hist


def write_csv(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    data = run(config())
    for name, rows in zip(("summary.csv", "timeline.csv", "hops.csv"), data):
        write_csv(name, rows)
        print(name, len(rows))
