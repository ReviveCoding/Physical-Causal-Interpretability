"""Reproduce round-six field inputs from the source inventories and local measurements."""

import argparse
import collections
import hashlib
import itertools
import json
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd


def sha(data):
    return hashlib.sha256(data).hexdigest()


def savej(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def read_prior(prior_root, round_five):
    ids, starts = set(), collections.defaultdict(list)
    groups = [prior_root / f"r{i}" for i in range(1, 5)]
    missing = [str(p) for p in [*groups, round_five] if not p.is_dir()]
    if missing:
        raise FileNotFoundError(", ".join(missing))
    for path in itertools.chain(
        *(p.rglob("*.npz") for p in groups), round_five.glob("acn_*.npz")
    ):
        site = next(
            (s for s in ("caltech", "jpl", "office_01") if s in path.name), None
        )
        if site is None:
            continue
        with np.load(path, allow_pickle=False) as archive:
            if "meta_sid" in archive:
                ids.update(archive["meta_sid"].tolist())
                if {"meta_dev", "meta_start"} <= set(archive.files):
                    for device, start in zip(
                        archive["meta_dev"], archive["meta_start"]
                    ):
                        starts[(site, str(device))].append(start)
            elif "session" in archive:
                ids.update(archive["session"].tolist())
    return ids, {key: np.sort(times) for key, times in starts.items()}


def is_prior(ids, starts, site, device, sid, start):
    if sid in ids:
        return True
    times = starts.get((site, device))
    if times is None:
        return False
    i = int(np.searchsorted(times, start))
    return bool(np.any(np.abs(times[max(0, i - 1) : i + 1] - start) <= 30))


def stamp(name):
    v = re.search(r"-(20\d\d-\d\d-\d\d)T(\d\d)-(\d\d)-(\d\d)", name)
    if v is None:
        return None
    st = pd.Timestamp(v[1] + " " + ":".join(v.groups()[1:]), tz="UTC").timestamp()
    return name.rsplit("/", 1)[-1].split("-20")[0], round(st / 30)


def parse_acn(rec, raw):
    p = raw / "field_raw" / rec["blob"][:2] / rec["blob"]
    try:
        df = pd.read_csv(p, compression="gzip", usecols=[0, 1, 2])
        if not {"Actual Pilot (A)", "Charging Current (A)"} <= set(df):
            return "missing_columns", None
        dt = pd.to_datetime(df.iloc[:, 0], utc=True, format="mixed", errors="coerce")
        valid = dt.notna().to_numpy()
        ts = dt.dt.as_unit("ns").astype("int64").to_numpy()[valid] / 1e9
        cur = pd.to_numeric(df["Charging Current (A)"], errors="coerce").to_numpy()[
            valid
        ]
        pil = pd.to_numeric(df["Actual Pilot (A)"], errors="coerce").to_numpy()[valid]
        if len(ts) < 3:
            return "short", None
        idx = np.argsort(ts, kind="stable")
        ts, cur, pil = ts[idx], cur[idx], pil[idx]
        idx = np.r_[np.diff(ts) > 0, True]
        ts, cur, pil = ts[idx], cur[idx], pil[idx]
        if ts[-1] - ts[0] < 2700:
            return "less_than_45min", None
        if ts[-1] - ts[0] > 6 * 86400:
            return "clock_outlier", None
        pvalid = np.isfinite(pil) & (pil >= 0) & (pil <= 100)
        if not pvalid.any():
            return "no_issued_pilot", None
        cvalid = np.isfinite(cur) & (cur >= 0) & (cur <= 120)
        if not cvalid.any():
            return "no_meter", None
        # Piecewise-constant readings give credit only for observed time; stop credit at 24 s.
        end = np.minimum(np.r_[ts[1:], ts[-1]], ts + 24)
        total_len = end - ts

        def integration(values, ok):
            val = np.where(ok, values, 0)
            area = np.r_[0, np.cumsum(val * total_len)]

            def at(q):
                i = (np.searchsorted(ts, q, side="right") - 1).clip(0, len(ts) - 1)
                return area[i] + val[i] * np.maximum(0, np.minimum(q, end[i]) - ts[i])

            return lambda bins: np.diff(at(bins))

        amp = integration(cur, cvalid)
        cc = integration(np.ones(len(ts)), cvalid)
        pp = integration(pil, pvalid)
        pc = integration(np.ones(len(ts)), pvalid)
        valid_t = ts[pvalid]
        valid_p = pil[pvalid]
        dates = []
        xx = []
        yy = []
        masks = []
        nmissing = 0
        nxt = ts[0] + 2400
        gapsum = 0
        possible = 0
        while nxt <= ts[-1] - 300:
            j = np.searchsorted(valid_t, nxt)
            if j >= len(valid_t) or valid_t[j] + 300 > ts[-1]:
                break
            t = valid_t[j]
            nxt = t + 2700
            edges = t + np.arange(-8, 2) * 300
            nc = cc(edges)
            npil = pc(edges)
            possible += 1
            if nc[-1] < 240 or (npil[:8] < 240).any():
                continue
            active = nc[:8] >= 240
            hist = amp(edges)[:8] / np.maximum(nc[:8], 1)
            histpil = pp(edges)[:8] / np.maximum(npil[:8], 1)
            xx.append(np.r_[histpil, valid_p[j], np.where(active, hist, np.nan)])
            yy.append(amp(edges)[-1] / nc[-1])
            masks.append(active)
            dates.append(t)
        if not xx:
            return "no_eligible_window", None
        # Same site/station and connection time within 30s identifies redownloaded sessions.
        station = rec["path"].rsplit("/", 1)[0]
        t0 = ts[0]
        key = hashlib.sha256((station + "|" + str(round(t0 / 30))).encode()).hexdigest()
        ident = hashlib.sha256((rec["site"] + "|" + rec["blob"]).encode()).hexdigest()
        return "ok", (
            ident,
            key,
            t0,
            np.array(xx, np.float32),
            np.array(yy, np.float32),
            np.array(masks),
            np.array(dates),
        )
    except Exception as e:
        return "error_" + type(e).__name__, None


def iter_uk_windows(ts, cur, pil, clock):
    if len(ts) < 37 or ts[-1] - ts[0] > 6 * 86400:
        return
    offset = 30 if clock in ("scheduled30", "delay120") else 0
    delayed = 120 if clock == "delay120" else 0
    scheduled = ((ts[0] + 2400 + delayed - offset + 2699) // 2700) * 2700 + offset
    wanted = ts[0] + 2400 if clock == "arrival" else scheduled
    cv = np.isfinite(cur) & (cur >= 0) & (cur <= 120)
    pv = np.isfinite(pil) & (pil >= 0) & (pil <= 100)
    ct = ts[cv]
    cy = cur[cv]
    pt = ts[pv]
    py = pil[pv]
    if not len(ct) or not len(pt):
        return
    while wanted <= ts[-1] - 300:
        ix = np.searchsorted(ts, wanted)
        t = ts[ix] if clock == "arrival" else wanted
        wanted = t + 2700
        if t + 300 > ts[-1]:
            break
        h = t - delayed
        left, right = np.searchsorted(ts, [h - 2400, h + 300], side="right")
        if right <= left:
            continue
        minute = (ts[left:right] - (h - 2400) - 1) // 60
        keep = np.r_[np.diff(minute) != 0, True]
        bins = minute[keep] // 5
        c = cur[left:right][keep]
        p = pil[left:right][keep]
        vc = cv[left:right][keep]
        vp = pv[left:right][keep]
        n = np.bincount(bins[vc], minlength=9)
        pn = np.bincount(bins[vp], minlength=9)
        j = np.searchsorted(pt, h, side="right") - 1
        if (
            (not delayed and n[-1] < 4)
            or (pn[:8] < 4).any()
            or j < 0
            or (clock == "arrival" and not pv[ix])
        ):
            continue
        cc = np.bincount(bins[vc], weights=c[vc], minlength=9) / np.maximum(n, 1)
        pp = np.bincount(bins[vp], weights=p[vp], minlength=9) / np.maximum(pn, 1)
        target = cc[-1]
        if delayed:
            l0, l1 = np.searchsorted(ts, [t, t + 300], side="right")
            mins = (ts[l0:l1] - t - 1) // 60
            if not len(mins):
                continue
            last = np.r_[np.diff(mins) != 0, True]
            yv = cur[l0:l1][last]
            yv = yv[np.isfinite(yv) & (yv >= 0) & (yv <= 120)]
            if len(yv) < 4:
                continue
            target = float(yv.mean())
        cut = h - np.array([0, 60, 120, 180])
        ixc = np.searchsorted(ct, cut, side="right") - 1
        ages = np.where(ixc >= 0, np.minimum(cut - ct[ixc.clip(0)], 3600), 3600)
        vals = np.where(ixc >= 0, cy[ixc.clip(0)], 0)
        assert np.all(ct[ixc[ixc >= 0]] <= cut[ixc >= 0])
        step = np.diff(vals[::-1])
        decline = np.cumprod((step[::-1] < -0.1).astype(int)).sum()
        trend = np.r_[
            vals[2:],
            vals[0] - vals[2],
            vals[0] - vals[3],
            step.min(),
            step.max(),
            decline,
            ages[1:],
            min(t - pt[j], 3600),
        ]
        yield (
            t,
            np.r_[pp[:8], py[j], np.where(n[:8] >= 4, cc[:8], np.nan)],
            target,
            n[:8] >= 4,
            np.r_[ages[0] + delayed, vals[:2]],
            trend,
        )


def replay_acn(prior_root, round_five, source_git, raw, output):
    output.mkdir(parents=True, exist_ok=False)
    raw.mkdir(parents=True, exist_ok=True)
    content = raw / "field_raw"
    content.mkdir(exist_ok=True)
    prior = []
    for pattern in ("field_inventory.json", "us_candidates.json", "us_sources.json"):
        path = next(prior_root.rglob(pattern))
        prior.extend(json.loads(path.read_text()))
    ph = {r["blob"] for r in prior}
    paths = {r["path"] for r in prior}
    k0 = {(r["site"], *a) for r in prior if (a := stamp(r["path"]))}
    ls = (
        subprocess.check_output(
            ["git", "-C", str(source_git), "ls-tree", "-r", "HEAD", "time series data"]
        )
        .decode()
        .splitlines()
    )
    candidates = []
    seen = set()
    for l in ls:
        meta, name = l.split("\t", 1)
        h = meta.split()[-1]
        if not name.endswith(".csv.gz") or name in paths or h in ph or h in seen:
            continue
        a = stamp(name)
        site = name.split("/")[1]
        if not a or any((site, a[0], a[1] + dy) in k0 for dy in (-1, 0, 1)):
            continue
        candidates.append(dict(path=name, blob=h, site=site))
        seen.add(h)
    savej(
        output / "acn_inventory.json",
        {
            "repo_commit": subprocess.check_output(
                ["git", "-C", str(source_git), "rev-parse", "HEAD"]
            )
            .decode()
            .strip(),
            "prior_source_blobs": len(ph),
            "unused_candidates": dict(
                collections.Counter(r["site"] for r in candidates)
            ),
        },
    )
    objects = [
        r["blob"]
        for r in candidates
        if not (content / r["blob"][:2] / r["blob"]).is_file()
    ]
    for s in range(0, len(objects), 700):
        hs = objects[s : s + 700]
        proc = subprocess.Popen(
            ["git", "-C", str(source_git), "cat-file", "--batch"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        for h in hs:
            proc.stdin.write((h + "\n").encode())
            proc.stdin.flush()
            head = proc.stdout.readline().split()
            assert head[0].decode() == h and head[1] == b"blob"
            b = proc.stdout.read(int(head[2]))
            assert proc.stdout.read(1) == b"\n"
            assert (
                hashlib.sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest()
                == h
            )
            path = content / h[:2] / h
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b)
        proc.stdin.close()
        proc.wait()
        print("download", s + len(hs), len(objects), flush=True)
    previous_ids, previous_times = read_prior(prior_root, round_five)
    results = collections.defaultdict(list)
    screen = collections.Counter()
    keys = set()
    with ProcessPoolExecutor(max_workers=3) as pool:
        parsed = pool.map(parse_acn, candidates, itertools.repeat(raw), chunksize=24)
        for rec, (reason, row) in zip(candidates, parsed):
            if row is None:
                screen[reason] += 1
                continue
            sid, key, start, x, y, mask, cut = row
            site = rec["site"]
            station = rec["path"].rsplit("/", 1)[-1].split("-20")[0]
            device = sha((site + "|" + station).encode())
            if is_prior(previous_ids, previous_times, site, device, sid, start):
                screen["prior_actual_id_or_device_time"] += 1
                continue
            if key in keys:
                screen["within_near_duplicate"] += 1
                continue
            keys.add(key)
            results[site].append((start, sid, device, x, y, mask, cut))
    report = {
        "screen": dict(screen),
        "checked_prior_session_ids": len(previous_ids),
        "checked_prior_device_time_keys": len(previous_times),
        "sites": {},
    }
    for site, rows in results.items():
        rows.sort(key=lambda v: (v[0], v[1]))
        n = len(rows)
        rows = rows[-int(np.ceil(n * 0.2)) :]
        path = output / ("acn_" + site + ".npz")
        np.savez_compressed(
            path,
            meta_start=[r[0] for r in rows],
            meta_sid=[r[1] for r in rows],
            meta_dev=[r[2] for r in rows],
            sid=np.repeat(np.arange(len(rows)), [len(r[4]) for r in rows]),
            X=np.vstack([r[3] for r in rows]),
            Y=np.concatenate([r[4] for r in rows]),
            mask=np.vstack([r[5] for r in rows]),
            time=np.concatenate([r[6] for r in rows]),
        )
        report["sites"][site] = {
            "eligible": n,
            "holdout": len(rows),
            "devices": len({r[2] for r in rows}),
            "file_sha256": sha(path.read_bytes()),
        }
    savej(output / "acn_acquisition.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    acn = commands.add_parser("acn")
    for option in ("prior-root", "round-five", "source-git", "raw", "output"):
        acn.add_argument("--" + option, required=True, type=Path)
    uk = commands.add_parser("uk")
    uk.add_argument("session", type=Path, help="NPZ containing ts, cur and pil")
    uk.add_argument(
        "--clock",
        choices=["arrival", "scheduled", "scheduled30", "delay120"],
        required=True,
    )
    uk.add_argument("--first", action="store_true")
    uk.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "acn":
        replay_acn(
            args.prior_root, args.round_five, args.source_git, args.raw, args.output
        )
    else:
        with np.load(args.session, allow_pickle=False) as data:
            windows = iter_uk_windows(data["ts"], data["cur"], data["pil"], args.clock)
            selected = list(itertools.islice(windows, 1) if args.first else windows)
        rows = {
            name: [row[i] for row in selected]
            for i, name in enumerate(["time", "X", "Y", "mask", "latest", "trend"])
        }
        with args.output.open("xb") as stream:
            np.savez_compressed(stream, **rows)


if __name__ == "__main__":
    main()
