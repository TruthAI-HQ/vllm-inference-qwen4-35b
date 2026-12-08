# hetero-qwen27b: latency-aware prefill scheduling for the Qwen3.8-27B server (QWEN38_SCHED=1).
#
# Stock vLLM fills each step's 32768-token budget in `running` order, so one long prefill chunk (up to ~14 s at 256K on
# the PRO 6000) holds every decode behind it and keeps waiting requests (even fully prefix-cached ones) out until it is
# done. Rules here, after NInfer's "decode every round, bounded prefill per round" (but prefill still rides in the same
# forward as the decodes):
#   1. decodes first: `running` is reordered every step, decodes in admission order, then prefills by least remaining
#      prefill time (SRPT);
#   2. a step that carries decodes gets at most T_ADD seconds of prefill work, priced by cost() (position-dependent
#      attention term); a step without decodes gets at most T_SOLO seconds, so a request that arrives during a long
#      prefill waits at most about one T_SOLO step to be admitted (stock: up to a whole 32K chunk, ~14 s at 256K);
#   3. while a request waits with a free seat, running prefills leave RESERVE tokens and RESERVE_FRAC of T_ADD to it,
#      so it is admitted in the same step and SRPT takes over from the next one;
#   4. progress: the first running prefill and every admitted request get at least MIN_CHUNK tokens.
# Chunk sizes below the Mamba block (= the attention block size: 1600 tokens as vLLM picks it for this model, 1664 with
# BLOCK=1664 as scripts/duo.sh sets) are passed to the align-mode split as its chunk limit, which then
# advances sub-block and re-aligns at the next block boundary (stock behaviour for blocks wider than a chunk).
# Off (default) = stock scheduling.
import collections
import math
import os
import time

ON = os.environ.get("QWEN38_SCHED", "0") == "1"
T_ADD = float(os.environ.get("QWEN38_SCHED_TADD_MS", "40")) / 1e3
T_SOLO = float(os.environ.get("QWEN38_SCHED_TSOLO_MS", "500")) / 1e3 or math.inf  # 0 = full token budget
# cost(start, n) = n * (C_LIN + C_ATT * (start + n/2)) seconds. Defaults = the PRO 6000 fit of the home layout
# (32K 3.3 s, 128K 22.4 s, 256K 69.4 s); scripts/duo.sh passes per-card constants (CF0 / CF1) for each layout.
C_LIN = float(os.environ.get("QWEN38_SCHED_CLIN_US", "77.8")) / 1e6
C_ATT = float(os.environ.get("QWEN38_SCHED_CATT_NS", "1.425")) / 1e9
MIN_CHUNK = int(os.environ.get("QWEN38_SCHED_MIN_CHUNK", "64"))
# ENC (image input): the vision encoder runs inside the step whose chunk first reaches an image's placeholder
# tokens, and its time is not in cost() (a 16.7 MP image held every decode ~3 s on the PRO 6000). Per image of p patches
# (= 4 x its embedding tokens, spatial merge 2x2): enc = p * (E_LIN + E_ATT * p); the vision attention is per frame, so for
# video the quadratic term uses min(p, ENC_FRAME). Charged with the chunk, deducted from the step's time before the chunk
# is sized, and an image that no longer fits ends the chunk just before it (it is encoded in the next step). 0 = off.
E_LIN = float(os.environ.get("QWEN38_SCHED_ELIN_NS", "0")) / 1e9
E_ATT = float(os.environ.get("QWEN38_SCHED_EATT_PS", "0")) / 1e12
ENC_FRAME = int(os.environ.get("QWEN38_SCHED_ENC_FRAME", "16384"))
IMG_FIRST = os.environ.get("QWEN38_SCHED_IMG_FIRST", "1") == "1"   # 0 = images not ordered first; an image that does not
# fit at a chunk start then runs only as the step's first running prefill (1: whenever nothing was prefilled yet)
IMG_SOON = int(os.environ.get("QWEN38_SCHED_IMG_SOON", "8192"))
LOOKAHEAD = 0   # set by the scheduler: vLLM encodes images up to num_prefill_lookahead tokens past the chunk end
# RESERVE: tokens of the step budget kept for a waiting request. 0 (default) = a quarter of the budget: the
# fixed 8192 dated from max_num_batched_tokens 32768 and with MNBT 8192 left running prefills 0 tokens (and half the
# step's time unused) on every step that admitted a request.
RESERVE = int(os.environ.get("QWEN38_SCHED_RESERVE", "0"))
RESERVE_FRAC = float(os.environ.get("QWEN38_SCHED_RESERVE_FRAC", "0.5"))
# T_URGENT: while something waits on a step boundary -- a request waiting for admission with a free seat, or a
# P/D handover (WAITING_FOR_REMOTE_KVS) whose completion is only noticed between steps -- the step's prefill work is
# capped to T_URGENT seconds instead of T_ADD / T_SOLO, so the event is handled within ~T_URGENT; otherwise steps keep
# the long caps (per-step fixed cost ~25-30 ms on the PRO 6000 makes uniformly short steps cost ~10 % throughput).
T_URGENT = float(os.environ.get("QWEN38_SCHED_TURGENT_MS", "0")) / 1e3   # 0 = off
# ALIGN: a prefill chunk that the time cap cut short is rounded down to a multiple of ALIGN tokens. b12x paged
# extend cost per query token is a 1024-row sawtooth (jumps right after k*1024 rows, lowest just below; 32K/128K/230K
# context alike, measured with a b12x N sweep) and the b12x FP4 GEMM changes tactic above M=1024, so the
# ~1100-token chunks a 300 ms cap produced ran ~20 % slower per token. 832 = half a 1664-token Mamba block: no
# remainder chunks at block boundaries. 0 = off.
ALIGN = int(os.environ.get("QWEN38_SCHED_ALIGN", "0"))
# DEC_FLOOR: with decodes
# running, a step carries no prefill while the step rate of the last DEC_WINDOW seconds, times DEC_TAU tokens per step
# (spec-decode acceptance), is below DEC_FLOOR tok/s per decoding request. Prefill chunks keep their size (and ALIGN
# efficiency); short decode-only steps are inserted between them. 0 = off.
DEC_FLOOR = float(os.environ.get("QWEN38_SCHED_DEC_FLOOR_TPS", "0"))
DEC_TAU = float(os.environ.get("QWEN38_SCHED_DEC_TAU", "3.0"))
DEC_WINDOW = float(os.environ.get("QWEN38_SCHED_DEC_WINDOW_S", "2.0"))
# DEC_FLOOR_MIN_BL: the floor only acts while the prefill backlog is at least this many cost() seconds, i.e. in
# a real cold burst; a single cold session inside agent load (~55 s of backlog for 223K) must not be slowed (pfC run:
# agent turns -15 %). 0 = always.
DEC_FLOOR_MIN_BL = float(os.environ.get("QWEN38_SCHED_DEC_FLOOR_MIN_BL", "0"))
_step_starts: collections.deque = collections.deque()
# PF_CURVE: with decodes running, the share of
# recent step time spent in steps that carry prefill is capped by a saturating curve of the prefill backlog x (seconds
# of prefill work left in the running set, by cost()):  f(x) = S0 + (SINF - S0) * x^G / (x^G + K^G).  Shortest-work-first
# logic: a small backlog (a turn's few K new tokens) is cheap to finish, so it may take nearly all of the step time
# (S0 ~ 1); a large cold backlog would hold every decode for minutes, so its share falls towards SINF. A step over the
# cap carries no prefill. Values fitted in a scheduler simulation of agent and cold-burst traffic. 0 = off.
PF_CURVE = os.environ.get("QWEN38_SCHED_PF_CURVE", "0") == "1"
PF_S0 = float(os.environ.get("QWEN38_SCHED_PF_S0", "1.0"))
PF_SINF = float(os.environ.get("QWEN38_SCHED_PF_SINF", "0.7"))
PF_K = float(os.environ.get("QWEN38_SCHED_PF_K_S", "30"))
PF_G = float(os.environ.get("QWEN38_SCHED_PF_GAMMA", "2"))
PF_WINDOW = float(os.environ.get("QWEN38_SCHED_PF_WINDOW_S", "2.0"))   # share window (DEC_WINDOW is the floor's)
_steps: collections.deque = collections.deque()   # [start, duration (filled at the next step), carried prefill]
_last_plan = None
# STEP LOG (curve modelling): QWEN38_SCHED_LOG=<path prefix> appends one JSON line per step to <prefix>.<pid>.jsonl:
# t (step start), dt (start-to-start; with async scheduling ~ the step's duration), dec (decoding requests), dctx (sum of
# their contexts), pf ([start, n] prefill chunks), hold (decode-only step forced by DEC_FLOOR / PF_CURVE), bl (backlog s).
_LOG = os.environ.get("QWEN38_SCHED_LOG", "")
_log_f = None
_log_prev = None


def _log_step(rec):
    global _log_f, _log_prev
    if not _LOG:
        return
    if _log_f is None:
        import json as _json
        _log_f = (open(f"{_LOG}.{os.getpid()}.jsonl", "a", buffering=1), _json)   # line-buffered: survives a hard stop
    f, js = _log_f
    if _log_prev is not None:
        _log_prev["dt"] = round(rec["t"] - _log_prev["t"], 5)
        f.write(js.dumps(_log_prev) + "\n")
    _log_prev = rec


def prefill_share_cap(backlog_s: float) -> float:
    x = max(backlog_s, 0.0) ** PF_G
    return PF_S0 + (PF_SINF - PF_S0) * x / (x + PF_K ** PF_G)


# PF_ASYNC_FIX (12-01, default on; hot key PF_ASYNC_FIX, env QWEN38_SCHED_PF_ASYNC_FIX): with async scheduling,
# schedule(k) runs while step k-1 executes, so the start-to-start interval measured at schedule(k) is the execution time
# of step k-2, not k-1. The old code stored it with step k-1's carried-prefill flag, so a long prefill step's time was
# booked as decode time of the step after it and the enforced share was far below PF_S0/PF_SINF (12-01, Qwen3.5-9B on
# the PRO 4000: share cap 0.3 gave decode p10 0.38). Fixed: the interval goes to the step it measures (k-2 when async,
# k-1 when not), and the step still executing (k-1, async only) is counted with the recent average duration of steps
# of its kind, so a decision sees the prefill step launched just before it. ASYNC is set from scheduler_config.async_scheduling by the scheduler (env QWEN38_SCHED_ASYNC=0/1
# overrides; unknown = async, the vLLM 0.30 default here). 0 = old pairing (A/B only).
PF_ASYNC_FIX = os.environ.get("QWEN38_SCHED_PF_ASYNC_FIX", "1") == "1"
_pf_avg = {True: None, False: None}   # EWMA of measured step durations with / without prefill (in-flight estimate)
_ASYNC_ENV = os.environ.get("QWEN38_SCHED_ASYNC", "auto")
ASYNC = True if _ASYNC_ENV == "auto" else _ASYNC_ENV == "1"


def set_async(flag) -> None:
    """Called by the scheduler with scheduler_config.async_scheduling (env QWEN38_SCHED_ASYNC=0/1 wins)."""
    global ASYNC
    if _ASYNC_ENV == "auto" and flag is not None:
        ASYNC = bool(flag)
    _hlog.info("qwen38_sched: async_scheduling=%s -> PF share timing lag %d (PF_ASYNC_FIX=%d)", flag, int(ASYNC), int(PF_ASYNC_FIX))


def over_prefill_share(decoding: bool, backlog_s: float) -> bool:
    """Record this step; True when recent prefill time share exceeds the curve (only matters with decodes running)."""
    now = time.monotonic()
    inflight = None
    if _steps:
        last = _steps[-1]
        last[2] = bool(_last_plan is not None and _last_plan.carried_prefill)
        if PF_ASYNC_FIX and ASYNC:
            if len(_steps) >= 2:
                prev = _steps[-2]
                prev[1] = now - last[0]   # measures step k-2 (async): its own flag was stored one call ago
                _pf_avg[prev[2]] = prev[1] if _pf_avg[prev[2]] is None else 0.7 * _pf_avg[prev[2]] + 0.3 * prev[1]
            # step k-1 is still executing: count it with the recent duration of steps of its kind, otherwise every
            # prefill decision is taken before the previous prefill step is visible (runs of 2-7 back-to-back prefills)
            inflight = last
        else:
            last[1] = now - last[0]
    _steps.append([now, 0.0, False])
    while len(_steps) > 1 and now - _steps[0][0] > PF_WINDOW:
        _steps.popleft()
    if not (PF_CURVE and decoding) or len(_steps) < 3:
        return False
    done = list(_steps)[:-1]

    def dur(e):
        if e is inflight and e[1] == 0.0:
            return _pf_avg[e[2]] or 0.0
        return e[1]
    total = sum(dur(e) for e in done)
    pf = sum(dur(e) for e in done if e[2])
    return total > 0 and pf / total > prefill_share_cap(backlog_s)


def decode_starved(decoding: bool, backlog_s: float = 0.0) -> bool:
    """Record this step; True when the recent step rate cannot give decodes DEC_FLOOR tok/s."""
    now = time.monotonic()
    _step_starts.append(now)
    while _step_starts and now - _step_starts[0] > DEC_WINDOW:
        _step_starts.popleft()
    if not (DEC_FLOOR > 0 and decoding) or len(_step_starts) < 3 or backlog_s < DEC_FLOOR_MIN_BL:
        return False
    span = max(now - _step_starts[0], 0.25)
    return DEC_TAU * (len(_step_starts) - 1) / span < DEC_FLOOR


def cost(start: int, n: int) -> float:
    """Seconds to prefill positions [start, start + n)."""
    return n * (C_LIN + C_ATT * (start + n / 2))


def tokens_for(start: int, t: float) -> int:
    """Largest n with cost(start, n) <= t."""
    if t <= 0:
        return 0
    if math.isinf(t):
        return 1 << 30
    b = C_LIN + C_ATT * start
    if C_ATT <= 0:
        return int(t / b)
    return int((math.sqrt(b * b + 2 * C_ATT * t) - b) / C_ATT)


def _enc_item(f) -> float:
    try:
        p = 4 * f.mm_position.get_num_embeds()
    except Exception:
        p = 4 * f.mm_position.length
    q = min(p, ENC_FRAME) if f.modality == "video" else p
    return p * (E_LIN + E_ATT * q)


def enc_items(request, start: int, end: int) -> list:
    """(offset, encoder seconds) of the images whose placeholders start in [start, end): encoded in that chunk."""
    if not (E_LIN or E_ATT) or request is None or not getattr(request, "mm_features", None):
        return []
    return [(f.mm_position.offset, _enc_item(f)) for f in request.mm_features if start <= f.mm_position.offset < end]


def enc_left(request) -> float:
    return sum(c for _, c in enc_items(request, request.num_computed_tokens, 1 << 62))


def prefill_left(request) -> int:
    """Prompt (or recompute) tokens still to prefill; 0 for a decoding request."""
    if request.num_output_placeholders:
        return 0
    left = request.num_tokens - request.num_computed_tokens
    return left if left > 1 else 0


def image_soon(request) -> bool:
    """An image placeholder within the next IMG_SOON prompt tokens: its prefill goes before text-only prefills."""
    c = request.num_computed_tokens
    return bool(enc_items(request, c, c + IMG_SOON))


# BOUNDED WAIT (12-01, opt-in): pure SRPT starves long prompts under overload (a stream of short arrivals always has
# less remaining work). AGE_W: the SRPT key is remaining cost() seconds minus AGE_W x seconds since arrival (0 = pure
# SRPT); MAX_WAIT_S: a prefill whose request arrived more than MAX_WAIT_S ago goes before every other prefill (oldest
# first; 0 = off). Both env QWEN38_SCHED_AGE_W / QWEN38_SCHED_MAX_WAIT_S and hot keys AGE_W / MAX_WAIT_S.
AGE_W = float(os.environ.get("QWEN38_SCHED_AGE_W", "0"))
MAX_WAIT = float(os.environ.get("QWEN38_SCHED_MAX_WAIT_S", "0"))


# LONG LANE (12-07, owner: "平衡时间 1M不能太长"): DEC_FLOOR + SRPT starve a long prompt under chat load (566K prompt:
# TTFT 763 s at 96 streams). While a request with >= LONG_TOK prompt tokens is prefilling, steps in which the oldest
# such request goes first with the whole step budget (and DEC_FLOOR / PF_CURVE do not hold the step) are inserted
# whenever those "long turns" had less than LONG_SHARE of the wall time of the last LONG_WINDOW_S seconds. 0 = off.
LONG_TOK = int(float(os.environ.get("QWEN38_SCHED_LONG_TOK", "0")))
LONG_SHARE = float(os.environ.get("QWEN38_SCHED_LONG_SHARE", "0.3"))
LONG_WINDOW = float(os.environ.get("QWEN38_SCHED_LONG_WINDOW_S", "10"))
_long_hist: collections.deque = collections.deque()   # [step start (monotonic), was a long turn]
_long_turn = False


def _long_decide(running: list):
    """Per step: returns the long request to put first (or None) and records the step."""
    global _long_turn
    now = time.monotonic()
    while _long_hist and now - _long_hist[0][0] > LONG_WINDOW:
        _long_hist.popleft()
    longs = [r for r in running if LONG_TOK and prefill_left(r) and r.num_prompt_tokens >= LONG_TOK] if LONG_TOK else []
    turn = None
    if longs:
        h = list(_long_hist) + [[now, False]]
        span = h[-1][0] - h[0][0]
        share = sum(h[i + 1][0] - h[i][0] for i in range(len(h) - 1) if h[i][1]) / span if span > 0.5 else 0.0
        if share < LONG_SHARE:
            turn = min(longs, key=lambda r: r.arrival_time)
    _long_turn = turn is not None
    _long_hist.append([now, _long_turn])
    return turn


def order_running(running: list) -> None:
    """In place: decodes first (stable), then prefills with an image placeholder within the next IMG_SOON prompt tokens
    (text prefill makes way for images; IMG_FIRST=1), then the rest, each by least remaining prefill time (optionally
    aged: AGE_W, MAX_WAIT)."""
    now = time.time() if (AGE_W or MAX_WAIT) else 0.0

    def key(r):
        left = prefill_left(r)
        if not left:
            return (0, 0, 0, 0.0)
        waited = now - r.arrival_time if now else 0.0
        if MAX_WAIT and waited > MAX_WAIT:
            return (1, 0, 0, -waited)     # overdue: before every other prefill, oldest first
        return (1, 1, 0 if IMG_FIRST and image_soon(r) else 1, cost(r.num_computed_tokens, left) + enc_left(r) - AGE_W * waited)
    running.sort(key=key)
    lt = _long_decide(running)
    if lt is not None:   # long turn: the oldest long prefill goes before every other prefill (decodes stay first)
        running.remove(lt)
        i = next((k for k, r in enumerate(running) if prefill_left(r)), len(running))
        running.insert(i, lt)


class StepPlan:
    def __init__(self, running: list, waiting_ready: bool, token_budget: int, urgent: bool = False):
        self.decoding = any(not prefill_left(r) for r in running)
        self.time_left = T_ADD if self.decoding else T_SOLO
        backlog = sum(cost(r.num_computed_tokens, prefill_left(r)) + enc_left(r) for r in running if prefill_left(r))
        self.carried_prefill = False
        self.hold = decode_starved(self.decoding, backlog) | over_prefill_share(self.decoding, backlog)   # decode-only step
        if _long_turn:
            self.hold = False   # long turn: the floor / share curve yield this step to the long prompt
        global _last_plan
        _last_plan = self
        self.log = None
        if _LOG:
            dec = [r for r in running if not prefill_left(r)]
            self.log = {"t": round(time.monotonic(), 5), "dec": len(dec), "dctx": sum(r.num_computed_tokens for r in dec),
                        "pf": [], "hold": bool(self.hold), "bl": round(backlog, 3), "g": GEN}
            _log_step(self.log)
        if T_URGENT > 0 and urgent:
            self.time_left = min(self.time_left, T_URGENT)
        self.waiting_ready = waiting_ready
        reserve = RESERVE if RESERVE > 0 else token_budget // 4
        self.running_tokens = max(token_budget - reserve, 0) if waiting_ready else token_budget
        self.running_time = self.time_left * (1 - RESERVE_FRAC) if waiting_ready else self.time_left
        self.running_prefilled = False

    def cap(self, start: int, n: int, running: bool, request=None) -> int:
        """Clip a prefill chunk of n tokens that starts at position `start`."""
        if self.hold:
            return 0
        t = min(self.time_left, self.running_time) if running else self.time_left
        first = not self.running_prefilled if running else True
        img_first = not self.carried_prefill if IMG_FIRST else first   # nothing prefilled in this step yet
        if running:
            n = min(n, self.running_tokens)
        m = tokens_for(start, t)
        items = sorted(enc_items(request, start, start + min(n, max(m, MIN_CHUNK if first else 0)) + LOOKAHEAD))
        if items:
            # images in the chunk: their encoder time comes out of the step's time first, so decodes never wait longer
            # than for a text-only step. An image that does not fit ends the chunk just before its placeholder; one at
            # the chunk's first token runs only as the step's first prefill (it has to run sometime; image prefills are
            # ordered first, and a waiting request gets RESERVE_FRAC of the next step, so a shrunk image fits there).
            spent, last = 0.0, None
            for off, c in items:
                if cost(start, off - start) + spent + c > t:
                    if off - LOOKAHEAD > start:
                        m = off - start - LOOKAHEAD
                        break
                    if not img_first:
                        return 0
                spent += c
                last = off
            else:
                m = max(tokens_for(start, max(t - spent, 0.0)), last - start - LOOKAHEAD + 1)
                if img_first:
                    m = max(m, MIN_CHUNK)
                n = min(n, m)
                if ALIGN and m >= ALIGN and start + m - m % ALIGN + LOOKAHEAD > last:
                    m -= m % ALIGN
                return max(min(n, m), 0)
        elif first:
            m = max(m, MIN_CHUNK)
        if ALIGN and m < n and m >= ALIGN:
            m -= m % ALIGN
        return max(min(n, m), 0)

    def charge(self, start: int, n: int, running: bool, request=None) -> None:
        if n > 0:
            self.carried_prefill = True
            if self.log is not None:
                self.log["pf"].append([start, n])
        c = cost(start, n) + sum(e for _, e in enc_items(request, start, start + n + LOOKAHEAD))
        self.time_left -= c
        if running:
            self.running_prefilled = True
            self.running_tokens -= n
            self.running_time -= c


# HOT FILE (12-01, opt-in): QWEN38_SCHED_HOT=<path.json> makes the knobs above changeable on a live server. The file is
# stat-checked at most every QWEN38_SCHED_HOT_EVERY_S (1 s) from the scheduler loop; when (mtime, size, inode) changed
# it is parsed and validated as a whole. Keys (all optional; an absent key = the value from the environment at import):
#   SCHED (0/1 = ON), TADD_MS, TSOLO_MS (0 = full budget), CLIN_US, CATT_NS, MIN_CHUNK, ALIGN, RESERVE, RESERVE_FRAC,
#   TURGENT_MS, DEC_FLOOR_TPS, DEC_TAU, DEC_WINDOW_S, DEC_FLOOR_MIN_BL, PF_CURVE (0/1), PF_S0, PF_SINF, PF_K_S,
#   PF_GAMMA, PF_WINDOW_S, ELIN_NS, EATT_PS, ENC_FRAME, IMG_FIRST (0/1), IMG_SOON, AGE_W, MAX_WAIT_S, PF_ASYNC_FIX, plus two budget caps that also act
#   with SCHED=0 (stock ordering): BUDGET (per-step token budget, min with max_num_batched_tokens; 0 = off) and
#   MAXSEQS (admission cap on running requests, min with max_num_seqs; 0 = off).
# An unknown key, a wrong type or an out-of-range value rejects the whole file: the last good values stay and the error
# is logged. A missing file keeps the last good values. Each outcome is written to <path>.status (JSON: gen, ok,
# applied values or error) so a client can confirm what the server runs. Write the file atomically (tmp + rename).
# Unset QWEN38_SCHED_HOT = exactly the behaviour before this change (hot_poll() returns at once).
import json as _hjson
import logging as _hlogging

_hlog = _hlogging.getLogger(__name__)
_HOT = os.environ.get("QWEN38_SCHED_HOT", "")
_HOT_EVERY = float(os.environ.get("QWEN38_SCHED_HOT_EVERY_S", "1.0"))
BUDGET = 0
MAXSEQS = 0
# 12-07 KV admission guard (1M contexts): admit a waiting request only if the KV still needed by the running ones fits
# beside it -- reserved = sum over running of blocks(remaining prompt + KV_DEC_HEADROOM tokens) x attention groups.
# Prevents two long prompts from being admitted together and then preempting (= re-prefilling ~1M tokens). 0 = off.
KV_GUARD = int(os.environ.get("QWEN38_SCHED_KV_GUARD", "0"))
KV_DEC_HEADROOM = int(os.environ.get("QWEN38_SCHED_KV_DEC_HEADROOM", "2048"))
# ASYNC_SKIP (12-07c): with the CPU KV tier, a request whose prefix loads asynchronously and does not fit yet is skipped
# (not head-of-line) and its reservation is max(in-flight, guard) instead of the sum. 0 = stock behaviour.
ASYNC_SKIP = int(os.environ.get("QWEN38_SCHED_ASYNC_SKIP", "0"))
# OFFLOAD_STORE_MAX (12-07g): requests whose prompt is longer than this many tokens are not written to the CPU KV tier
# (one-shot 1M-class prompts evicted the reusable agent prefixes). 0 = store everything (stock).
OFFLOAD_STORE_MAX = int(os.environ.get("QWEN38_SCHED_OFFLOAD_STORE_MAX", "0"))
# OFFLOAD_STORE_MIN (12-07h, owner): prompts shorter than this many tokens are not written to the CPU KV tier
# (owner: "单次少于10k不写内存"). 0 = no lower limit.
OFFLOAD_STORE_MIN = int(os.environ.get("QWEN38_SCHED_OFFLOAD_STORE_MIN", "0"))
GEN = 0          # number of hot files applied (0 = environment values)
_t_step = 0.0    # start of the current schedule() call (step log of the stock path)
_B, _I, _F = "bool", "int", "float"
# file key -> (module global, kind, lo, hi, scale to the global's unit)
_HOT_KEYS = {
    "SCHED": ("ON", _B, 0, 1, 1), "TADD_MS": ("T_ADD", _F, 0, 1e5, 1e-3), "TSOLO_MS": ("T_SOLO", _F, 0, 1e6, 1e-3),
    "CLIN_US": ("C_LIN", _F, 0, 1e5, 1e-6), "CATT_NS": ("C_ATT", _F, 0, 1e4, 1e-9),
    "MIN_CHUNK": ("MIN_CHUNK", _I, 0, 1 << 20, 1), "ALIGN": ("ALIGN", _I, 0, 1 << 16, 1),
    "RESERVE": ("RESERVE", _I, 0, 1 << 22, 1), "RESERVE_FRAC": ("RESERVE_FRAC", _F, 0, 1, 1),
    "TURGENT_MS": ("T_URGENT", _F, 0, 1e5, 1e-3), "DEC_FLOOR_TPS": ("DEC_FLOOR", _F, 0, 1e5, 1),
    "DEC_TAU": ("DEC_TAU", _F, 0.01, 64, 1), "DEC_WINDOW_S": ("DEC_WINDOW", _F, 0.05, 600, 1),
    "DEC_FLOOR_MIN_BL": ("DEC_FLOOR_MIN_BL", _F, 0, 1e6, 1), "PF_CURVE": ("PF_CURVE", _B, 0, 1, 1),
    "PF_S0": ("PF_S0", _F, 0, 1, 1), "PF_SINF": ("PF_SINF", _F, 0, 1, 1), "PF_K_S": ("PF_K", _F, 1e-6, 1e6, 1),
    "PF_GAMMA": ("PF_G", _F, 0.01, 64, 1), "PF_WINDOW_S": ("PF_WINDOW", _F, 0.05, 600, 1),
    "ELIN_NS": ("E_LIN", _F, 0, 1e6, 1e-9), "EATT_PS": ("E_ATT", _F, 0, 1e9, 1e-12),
    "ENC_FRAME": ("ENC_FRAME", _I, 1, 1 << 30, 1), "IMG_FIRST": ("IMG_FIRST", _B, 0, 1, 1),
    "IMG_SOON": ("IMG_SOON", _I, 0, 1 << 30, 1),
    "BUDGET": ("BUDGET", _I, 0, 1 << 24, 1), "MAXSEQS": ("MAXSEQS", _I, 0, 1 << 16, 1),
    "AGE_W": ("AGE_W", _F, 0, 1e3, 1), "MAX_WAIT_S": ("MAX_WAIT", _F, 0, 1e6, 1),
    "LONG_TOK": ("LONG_TOK", _I, 0, 1 << 30, 1), "LONG_SHARE": ("LONG_SHARE", _F, 0, 1, 1),
    "LONG_WINDOW_S": ("LONG_WINDOW", _F, 0.5, 600, 1),
    "PF_ASYNC_FIX": ("PF_ASYNC_FIX", _B, 0, 1, 1),
    "KV_GUARD": ("KV_GUARD", _B, 0, 1, 1), "KV_DEC_HEADROOM": ("KV_DEC_HEADROOM", _I, 0, 1 << 22, 1),
    "ASYNC_SKIP": ("ASYNC_SKIP", _B, 0, 1, 1),
    "OFFLOAD_STORE_MAX": ("OFFLOAD_STORE_MAX", _I, 0, 1 << 30, 1),
    "OFFLOAD_STORE_MIN": ("OFFLOAD_STORE_MIN", _I, 0, 1 << 30, 1),
}
_hot_defaults = {g: globals()[g] for g, *_ in _HOT_KEYS.values()}
_hot_next = 0.0
_hot_key = None
_hot_missing_logged = False


def _hot_parse(text: str) -> dict:
    """File text -> {global: value}; raises ValueError on anything invalid."""
    d = _hjson.loads(text)
    if not isinstance(d, dict):
        raise ValueError("top level must be a JSON object")
    unknown = sorted(set(d) - set(_HOT_KEYS))
    if unknown:
        raise ValueError(f"unknown keys {unknown}")
    vals = dict(_hot_defaults)
    for k, v in d.items():
        g, kind, lo, hi, scale = _HOT_KEYS[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"{k}: number expected, got {v!r}")
        if kind != _F and v != int(v):
            raise ValueError(f"{k}: integer expected, got {v!r}")
        if not lo <= v <= hi:
            raise ValueError(f"{k}={v} outside [{lo}, {hi}]")
        if kind == _B:
            vals[g] = bool(v)
        elif kind == _I:
            vals[g] = int(v)
        elif g == "T_SOLO":
            vals[g] = v * scale or math.inf
        else:
            vals[g] = float(v) * scale
    return vals


def _hot_status(rec: dict) -> None:
    try:
        tmp = f"{_HOT}.status.tmp"
        with open(tmp, "w") as f:
            f.write(_hjson.dumps(rec) + "\n")
        os.replace(tmp, f"{_HOT}.status")
    except OSError as e:
        _hlog.error("qwen38_sched hot: cannot write status file: %s", e)


def hot_poll() -> None:
    """Called at the start of every schedule(); re-reads the hot file when it changed (at most every _HOT_EVERY s)."""
    global _hot_next, _hot_key, _hot_missing_logged, GEN, _t_step
    now = time.monotonic()
    _t_step = now
    if not _HOT or now < _hot_next:
        return
    _hot_next = now + _HOT_EVERY
    try:
        st = os.stat(_HOT)
    except OSError:
        if not _hot_missing_logged:
            _hlog.warning("qwen38_sched hot: %s missing, keeping current values (gen %d)", _HOT, GEN)
            _hot_missing_logged = True
        return
    _hot_missing_logged = False
    key = (st.st_mtime_ns, st.st_size, st.st_ino)
    if key == _hot_key:
        return
    _hot_key = key
    try:
        with open(_HOT) as f:
            vals = _hot_parse(f.read())
    except Exception as e:   # noqa: BLE001 -- any bad file keeps the last good values
        _hlog.error("qwen38_sched hot: rejected %s (%s); keeping gen %d", _HOT, e, GEN)
        _hot_status({"gen": GEN, "ok": False, "error": str(e), "t": time.time()})
        return
    changed = {g: v for g, v in vals.items() if globals()[g] != v}
    globals().update(vals)
    GEN += 1
    _hlog.info("qwen38_sched hot: gen %d applied, changed %s", GEN, changed)
    _hot_status({"gen": GEN, "ok": True, "t": time.time(), "values": _hot_values()})


def _hot_values() -> dict:
    """Current values in the file's units (TSOLO_MS 0 = full budget)."""
    out = {}
    for k, (g, kind, _, _, scale) in _HOT_KEYS.items():
        v = globals()[g]
        out[k] = int(v) if kind != _F else (0.0 if math.isinf(v) else round(v / scale, 6))
    return out


def log_plain(requests) -> None:
    """Step log of the stock path (SCHED off), same record format as StepPlan's: requests = [(request, n_scheduled)]
    before num_computed_tokens is advanced."""
    if not _LOG:
        return
    dec, dctx, pf = 0, 0, []
    for r, n in requests:
        if prefill_left(r):
            pf.append([r.num_computed_tokens, n])
        else:
            dec += 1
            dctx += r.num_computed_tokens
    _log_step({"t": round(_t_step, 5), "dec": dec, "dctx": dctx, "pf": pf, "hold": False, "bl": 0.0, "g": GEN,
               "stock": True})


if _HOT:
    hot_poll()
