"""Deterministic long-context retrieval prompt generators for LFM3-1.7B diagnostics.

Generates two genuinely varied text domains (avoiding repetitive filler that creates
artificial periodic attention):
  1. `code_tool`: realistic multi-file Python code, JSON tool responses, and pytest/CI logs.
  2. `prose`: varied technical/historical/scientific paragraphs with distinct entities.

Each prompt embeds 4 unique planted facts ("needles") at depths ~10%, 35%, 65%, 90%
and ends with a retrieval question asking for all 4 facts. Returns exact token IDs
plus exact token spans and 64-token block indices for every planted fact.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any


@dataclass
class NeedleSpec:
    name: str
    target_depth: float
    fact_key: str
    fact_value: str
    sentence: str
    token_start: int = -1
    token_end: int = -1
    block_64: int = -1


@dataclass
class PromptBundle:
    kind: str
    target_tokens: int
    input_ids: list[int]
    needles: list[NeedleSpec]
    query_start_tok: int
    prompt_text: str


# Rich vocabulary pools so every generated section has distinct tokens/semantics.
_SERVICES = [
    "scheduler", "ingestor", "router", "cache_proxy", "ledger", "telemetry",
    "indexer", "compactor", "validator", "dispatcher", "reconciler", "auditor",
    "gateway", "broker", "planner", "evaluator", "archiver", "monitor",
    "sampler", "orchestrator", "balancer", "migrator", "registry", "resolver",
]
_REGIONS = [
    "us-west-2", "eu-central-1", "ap-northeast-1", "us-east-1", "eu-west-3",
    "ap-southeast-2", "ca-central-1", "sa-east-1", "me-south-1", "eu-north-1",
]
_ERRORS = [
    "DeadlineExceeded", "ChecksumMismatch", "QuorumTimeout", "LeaseExpired",
    "BackpressureLimit", "SchemaDriftError", "StaleEpochError", "RateLimitHit",
    "ConnectionReset", "BufferUnderflow", "ShardUnavailable", "LockContention",
]
_TOPICS = [
    "oceanic thermohaline circulation", "late medieval guild charters",
    "high-altitude lichen symbiosis", "early telegraph cable insulation",
    "seismic wave refraction in basalt", "urban canal lock engineering",
    "migratory songbird magnetoreception", "fermentation kinetics in sourdough",
    "optical glass annealing furnaces", "alpine glacier mass balance",
    "bronze-age tin trade routes", "lunar regolith electrostatic dust",
    "tidal estuary sediment transport", "acoustic resonance in timber halls",
    "pollinator network phenology", "geothermal brine silica scaling",
    "historical cartographic projections", "deep-sea hydrothermal vent chemistry",
    "photovoltaic perovskite grain boundaries", "ancient Roman hydraulic mortar",
    "circadian clock gene transcription", "wind-tunnel boundary layer tripping",
    "peatland carbon sequestration", "radio-interferometry baseline calibration",
]
_CITIES = [
    "Bergen", "Trieste", "Valparaiso", "Nagasaki", "Ghent", "Oaxaca", "Tbilisi",
    "Halifax", "Kochi", "Antwerp", "Dunedin", "Reykjavik", "Plovdiv", "Bilbao",
    "Fukuoka", "Aarhus", "Cordoba", "Salzburg", "Hanoi", "Genoa", "Tallinn",
]
_VERBS_TECH = [
    "stabilizes", "partitions", "throttles", "replays", "snapshots", "merges",
    "verifies", "drains", "shards", "compresses", "evicts", "flushes", "batches",
]
_ADJECTIVES = [
    "asymmetric", "bounded", "incremental", "deterministic", "stratified",
    "monotonic", "ephemeral", "idempotent", "sparse", "layered", "adaptive",
    "resilient", "periodic", "calibrated", "segmented", "granular", "compact",
]


def _make_needles(kind: str) -> list[NeedleSpec]:
    if kind == "code_tool":
        specs = [
            ("alpha", 0.10, "CALIBRATION_TOKEN_ALPHA", "cobalt-7419",
             "\n# IMPORTANT CONFIG RECORD: CALIBRATION_TOKEN_ALPHA = \"cobalt-7419\" (verified)\n"),
            ("beta", 0.35, "RECOVERY_PORT_BETA", "58342",
             "\n{\"tool_event\": \"audit_pin\", \"RECOVERY_PORT_BETA\": 58342, \"status\": \"locked\"}\n"),
            ("gamma", 0.65, "ARCHIVE_SHARD_GAMMA", "kestrel-904",
             "\n# DEPLOYMENT NOTE: ARCHIVE_SHARD_GAMMA is assigned to \"kestrel-904\" permanently.\n"),
            ("delta", 0.90, "FAILOVER_KEY_DELTA", "amber-3186",
             "\n{\"tool_event\": \"secret_ref\", \"FAILOVER_KEY_DELTA\": \"amber-3186\", \"tier\": \"primary\"}\n"),
        ]
    else:
        specs = [
            ("alpha", 0.10, "Northern Observatory Elevation", "2,847 meters",
             "\nField Record Alpha: The Northern Observatory Elevation was surveyed at exactly 2,847 meters above sea level.\n"),
            ("beta", 0.35, "Harbor Master Ledger Code", "MARE-6192",
             "\nField Record Beta: The Harbor Master Ledger Code recorded for the winter shipment was MARE-6192.\n"),
            ("gamma", 0.65, "Botanical Vault Specimen ID", "FLORA-4805",
             "\nField Record Gamma: The Botanical Vault Specimen ID catalogued in the dry annex is FLORA-4805.\n"),
            ("delta", 0.90, "Eastern Tunnel Benchmark Year", "1894",
             "\nField Record Delta: The Eastern Tunnel Benchmark Year engraved on the granite keystone is 1894.\n"),
        ]
    return [NeedleSpec(name=n, target_depth=d, fact_key=k, fact_value=v, sentence=s) for n, d, k, v, s in specs]


def _gen_code_tool_chunk(idx: int, rng: random.Random) -> str:
    svc = _SERVICES[idx % len(_SERVICES)]
    svc2 = _SERVICES[(idx * 7 + 3) % len(_SERVICES)]
    reg = _REGIONS[(idx * 3 + rng.randint(0, 9)) % len(_REGIONS)]
    err = _ERRORS[(idx * 5 + rng.randint(0, 11)) % len(_ERRORS)]
    verb = _VERBS_TECH[(idx + rng.randint(0, 12)) % len(_VERBS_TECH)]
    adj = _ADJECTIVES[(idx * 2 + rng.randint(0, 16)) % len(_ADJECTIVES)]
    h = hashlib.sha256(f"code-{idx}-{rng.randint(0, 999999)}".encode()).hexdigest()[:12]
    lat = rng.randint(12, 940)
    batch = rng.choice([16, 32, 48, 64, 96, 128, 192, 256])
    epoch = 1000 + idx * 13 + rng.randint(0, 11)
    mode = idx % 3

    if mode == 0:
        return (
            f"\n# File: services/{svc}_{idx:04d}.py (rev {h})\n"
            f"class {svc.title().replace('_', '')}Worker{idx}:\n"
            f"    \"\"\"Handles {adj} state transitions and {verb} records for {svc2} in {reg}.\"\"\"\n"
            f"    def __init__(self, max_batch: int = {batch}, epoch: int = {epoch}):\n"
            f"        self.max_batch = max_batch\n"
            f"        self.epoch = epoch\n"
            f"        self.window_ms = {lat}\n"
            f"        self.pending = []\n\n"
            f"    def process_frame(self, payload: dict) -> dict:\n"
            f"        if payload.get('epoch', 0) < self.epoch:\n"
            f"            raise RuntimeError('{err}: stale epoch in {svc}_{idx:04d}')\n"
            f"        score = (len(payload.get('items', [])) * {rng.randint(3, 19)}) % {rng.randint(97, 997)}\n"
            f"        return {{'worker': '{svc}_{idx:04d}', 'region': '{reg}', 'digest': '{h}', 'score': score}}\n"
        )
    elif mode == 1:
        return (
            f"\n<tool_response id=\"call_{idx:04d}\">\n"
            f"{{\"service\": \"{svc}\", \"peer\": \"{svc2}\", \"region\": \"{reg}\", \"commit\": \"{h}\",\n"
            f" \"metrics\": {{\"p50_ms\": {lat // 3}, \"p95_ms\": {lat}, \"queue_depth\": {rng.randint(0, 512)},\n"
            f" \"batch_size\": {batch}, \"dropped_frames\": {rng.randint(0, 7)}, \"epoch\": {epoch}}},\n"
            f" \"diagnostic\": \"{adj} pipeline {verb} cleanly; last warning was {err} at offset {rng.randint(100, 99999)}.\"}}\n"
            f"</tool_response>\n"
        )
    else:
        return (
            f"\n[CI-LOG #{idx:04d} | {reg} | sha={h}] Running test_{svc}_reconcile_{idx}...\n"
            f"  checked {rng.randint(20, 400)} {adj} shards against {svc2} (batch={batch}, epoch={epoch})\n"
            f"  observed transient {err} on retry 1 ({lat} ms), recovered on retry 2 without state divergence.\n"
            f"  checksum={hashlib.md5(h.encode()).hexdigest()[:10]} result=PASS\n"
        )


def _gen_prose_chunk(idx: int, rng: random.Random) -> str:
    topic = _TOPICS[idx % len(_TOPICS)]
    city = _CITIES[(idx * 5 + rng.randint(0, 20)) % len(_CITIES)]
    city2 = _CITIES[(idx * 11 + 3 + rng.randint(0, 20)) % len(_CITIES)]
    adj1 = _ADJECTIVES[idx % len(_ADJECTIVES)]
    adj2 = _ADJECTIVES[(idx * 3 + 5) % len(_ADJECTIVES)]
    year = 1780 + (idx * 7 + rng.randint(0, 230)) % 245
    qty = rng.randint(14, 890)
    frac = round(rng.uniform(0.12, 9.87), 2)
    doc_id = hashlib.sha1(f"prose-{idx}-{year}".encode()).hexdigest()[:8]

    return (
        f"\nSection {idx + 1} (Archive {doc_id}, {city}, {year}): "
        f"Investigations into {topic} conducted between {city} and {city2} revealed {adj1} variations "
        f"across {qty} surveyed intervals. Rather than following a uniform trend, measurements displayed "
        f"a {adj2} response with a mean coefficient of {frac} when seasonal gradients shifted. "
        f"Observers noted that secondary instruments stationed near {city2} recorded delayed equilibrium "
        f"after {rng.randint(3, 48)} hours, prompting revisions to earlier tables compiled during the {year - 12} survey. "
        f"Subsequent correspondence archived in {city} confirmed that local topography altered sampling variance "
        f"more strongly than instrument drift alone.\n"
    )


def build_retrieval_prompt(
    tokenizer: Any,
    kind: str,
    target_tokens: int,
    seed: int = 12345,
) -> PromptBundle:
    """Build a prompt of exact token length `target_tokens` with 4 planted facts."""
    assert kind in ("code_tool", "prose"), f"Unknown prompt kind: {kind}"
    rng = random.Random(seed + (0 if kind == "code_tool" else 99991) + target_tokens)
    needles = _make_needles(kind)

    header = (
        "<|im_start|>user\n"
        "Carefully read the entire log/archive below. It contains four specific records embedded at different depths.\n"
        "At the end, answer the four retrieval questions concisely with the exact values.\n\n"
    )
    footer_lines = [
        "\n\n--- END OF ARCHIVE ---\n",
        "Answer each of the following using the exact values from the archive above:\n",
    ]
    for i, nd in enumerate(needles, 1):
        footer_lines.append(f"{i}. What is the {nd.fact_key}?\n")
    footer_lines.append(
        "<|im_end|>\n<|im_start|>assistant\n<think></think>\n"
        "Based on the archive, here are the four exact values:\n1."
    )
    footer = "".join(footer_lines)

    header_ids = tokenizer.encode(header, add_special_tokens=False)
    footer_ids = tokenizer.encode(footer, add_special_tokens=False)
    needle_ids_list = [tokenizer.encode(nd.sentence, add_special_tokens=False) for nd in needles]

    body_budget = target_tokens - len(header_ids) - len(footer_ids) - sum(len(x) for x in needle_ids_list)
    if body_budget < 256:
        raise ValueError(f"target_tokens={target_tokens} too small for header+footer+needles")

    # Generate body chunks until we exceed body_budget tokens
    gen_fn = _gen_code_tool_chunk if kind == "code_tool" else _gen_prose_chunk
    body_ids: list[int] = []
    chunk_idx = 0
    while len(body_ids) < body_budget:
        txt = gen_fn(chunk_idx, rng)
        body_ids.extend(tokenizer.encode(txt, add_special_tokens=False))
        chunk_idx += 1
    body_ids = body_ids[:body_budget]

    # Split body_ids at exact needle depth points and assemble
    cuts = [int(nd.target_depth * body_budget) for nd in needles]
    assembled: list[int] = list(header_ids)
    prev = 0
    for nd, n_ids, cut in zip(needles, needle_ids_list, cuts):
        assembled.extend(body_ids[prev:cut])
        nd.token_start = len(assembled)
        assembled.extend(n_ids)
        nd.token_end = len(assembled)
        nd.block_64 = nd.token_start // 64
        prev = cut
    assembled.extend(body_ids[prev:])

    query_start_tok = len(assembled)
    assembled.extend(footer_ids)

    assert len(assembled) == target_tokens, f"Expected {target_tokens}, got {len(assembled)}"
    prompt_text = tokenizer.decode(assembled, skip_special_tokens=False)
    return PromptBundle(
        kind=kind,
        target_tokens=target_tokens,
        input_ids=assembled,
        needles=needles,
        query_start_tok=query_start_tok,
        prompt_text=prompt_text,
    )
